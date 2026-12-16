"""Greedy Test80 and same-state one-action counterfactuals for A/B/C/D."""
import hashlib
import json
import torch
from experiments.concurrent_fleet_v3 import run as data
from experiments.concurrent_fleet_bias_guided.support import load
from experiments.concurrent_fleet_guided.prompts import observed_state
from experiments.concurrent_fleet_pair_kim.run import OnlineEnv
from experiments.concurrent_fleet_pair_kim.fleet_context import FleetContextKimPolicy
from experiments.concurrent_fleet_pair.io import write
from experiments.concurrent_fleet_v9_guided.online import OpenRouterClient
from experiments.concurrent_fleet_v9_guided.prompts import parse_test_response
from experiments.fleet_pomo_kl.tracking import DecisionTrace, parquet
from run_cr import make_request, read

METRICS = ('reward','vehicles','travel_time','total_late','unserved')


class Missing(Exception):
    pass


@torch.inference_mode()
def evaluate(root, inputs, condition, scenario, forks, paid):
    data.SOURCE = root/'dataset'
    rows = read(data.SOURCE/'split.json')['test']
    if scenario and scenario not in {r['name'] for r in rows}:
        raise ValueError(f'Unknown Test scenario {scenario}')
    arm = 'pure' if condition in 'AB' else 'raw'
    guided = condition in 'BD'
    cfg = read(inputs/'config.json')
    groups = read(inputs/'groups.json')
    checkpoint = torch.load(root/arm/'checkpoint.pt', map_location='cpu', weights_only=False)
    assert checkpoint['state']['epoch'] == 250
    actor = FleetContextKimPolicy(**cfg['model']).cuda().eval()
    actor.load_state_dict(checkpoint['model'])
    actor.new_head_beta = 5 if guided else 0
    audit = root/'decision_audit'
    client = OpenRouterClient(root/'calls', allow_paid=paid)
    results = []
    for row in rows:
        name = row['name']
        if scenario and scenario != name:
            continue
        inst,reports = load(row)
        def scores(stage, clock, fleet=None):
            req = make_request(inputs,name,reports,stage,clock,fleet)
            ids = json.loads(req['messages'][1]['content'])['selectable_customers']
            if ids and not paid:
                digest = hashlib.sha256(json.dumps(req,sort_keys=True,allow_nan=False).encode()).hexdigest()
                if not (root/'calls'/digest/'response.json').exists():
                    raise Missing(digest)
            return parse_test_response(client(req) if ids else {'confidence':{}},groups,ids)
        def refresh(env, disclosure):
            if guided:
                fleet = observed_state(env)
                env.update_event_confidence(scores('refresh',fleet['clock_min'],fleet),
                                            revealed_at_min=disclosure,effective_time_min=float(env.time[0]))
        def simulate(branch, prefix=()):
            initial = scores('initial',0.) if guided else {g:dict.fromkeys(nodes,0.) for g,nodes in enumerate(groups)}
            env = OnlineEnv(inst,1,cfg['environment'],'cuda',groups=groups,scores=initial,beta=5 if guided else 0,
                            reports=reports,on_disclosure=refresh)
            enc = actor.encode_events(inst,reports)
            trace = DecisionTrace(audit,condition,46,250,name,1,branch=branch,groups=groups)
            trace.attach(env,reports)
            for step in range(600):
                if bool(env.done.all()):
                    break
                frame = env.frame()
                with torch.autocast('cuda'):
                    probs = actor.probabilities(frame,*enc,env)
                action = probs.argmax(1)
                if step < len(prefix):
                    action.fill_(prefix[step])
                trace.decision(env,frame,probs,action,step+1,guided)
                env.step(action,validate=True)
            if not env.done.all():
                raise RuntimeError('Unfinished route')
            trace.finish(env)
            return trace, {k:float(env.metrics()[k][0]) for k in METRICS}
        try:
            trace, metrics = simulate('main')
        except Missing as error:
            results.append(dict(name=name,status='missing_cache',request=str(error)))
            continue
        results.append(dict(name=name,status='complete',**metrics))
        if forks:
            decisions = trace.rows['decisions']
            actions = [d['selected_slot'] for d in decisions]
            outcomes = []
            for index,d in enumerate(decisions):
                if d['raw_slot']==d['guided_slot']:
                    continue
                record = dict(scenario_id=name,rollout_id=0,decision_id=index+1,condition=condition)
                try:
                    alt, mm = simulate(f'raw_at_{index+1}',actions[:index]+[d['raw_slot']])
                    keys = ('raw_top1','guided_top1','clock')
                    assert all(all(a[k]==b[k] for k in keys) for a,b in
                               zip(alt.rows['decisions'][:index+1],decisions[:index+1]))
                    record.update(status='complete',**{'raw_minus_guided_'+k:mm[k]-metrics[k] for k in METRICS})
                except Missing as error:
                    record.update(status='missing_cache',request_hash=str(error))
                outcomes.append(record)
            if outcomes:
                keys = dict.fromkeys(k for r in outcomes for k in r)
                parquet(trace.root/'interventions.parquet',[keys|r for r in outcomes])
    write(audit/condition/(f'{scenario}.json' if scenario else 'test80.json'),results)
    print(f'{condition}: {sum(r["status"]=="complete" for r in results)}/{len(results)} complete')
