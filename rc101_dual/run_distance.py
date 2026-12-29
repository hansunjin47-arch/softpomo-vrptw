"""RC101 daily shared CV=.2. Run from any directory."""
import argparse
import re
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'code'
sys.path.insert(0, str(CODE))
import torch
from experiments.fleet_pomo_kl import train as tr
from experiments.fleet_pomo_kl.tracking import DecisionTrace
from experiments.concurrent_fleet_pair.env import scenario_draw
from experiments.concurrent_fleet_pair_kim.run import OnlineEnv
from experiments.concurrent_fleet_guided.prompts import observed_state
from experiments.ontology_rag.prompts import request
from online_test import OpenRouterClient, evaluate_instance

OUTPUT = ROOT / 'distance_only'
from dual_scores import dual_prompt,parse
SHARED=ROOT/'shared'
VARIANT='soft'
ALPHA=0.
def choose(label,variant,alpha):
    global SHARED,VARIANT,ALPHA
    SPECS[label]=(5,.1)
    VARIANT,ALPHA=variant,alpha
    SHARED=ROOT/('dual' if variant=='split' else 'shared')
def gate(label):
    return 'new' if label.startswith('B') else 'always'
SPECS = {"B25": (2.5, .1), "B10": (10, .1), "Pure5": (5, 0.), "Pure25": (2.5, 0.), "Pure10": (10, 0.), "Raw5": (5, .1), "Raw5_noKL": (5, 0.), "Raw25": (2.5, .1), "Raw10": (10, .1)}
TRACE = ['RC101_BASE_TRAIN007','RC101_RAIN_IID001','RC101_ACC_IID001']
DATA = ROOT / 'dataset'
tr.data_module.SOURCE = DATA
split = tr.read(DATA/'split.json')
inputs = tr.read(ROOT/'test_inputs.json')
initial = {}
from experiments.concurrent_fleet_v9_guided.prompts import parse_test_response
groups0 = tr.read(ROOT/'groups.json')


def digest(req):
    return hashlib.sha256(json.dumps(req,sort_keys=True,allow_nan=False).encode()).hexdigest()


def distance_only(req):
    user = req["messages"][1]
    context = json.loads(user["content"])
    if context.pop("base_travel_time_uncertainty") != inputs["distribution"]:
        raise ValueError("Unexpected travel description")
    cols = context["fixed_instance"]["customer_columns"]
    assert {"x", "y"} <= set(cols)
    context["distance"] = "Use Euclidean distance between the supplied (x, y) coordinates as nominal travel time in minutes."
    user["content"] = json.dumps(context, separators=(",", ":"), allow_nan=False)
    if re.search(r"log.normal|lognormal|uncertainty|daily.v1|one hidden draw|stochastic_factor|coefficient of variation|daily traffic|travel_time_cv", json.dumps(req["messages"]), re.I):
        raise ValueError("Unexpected distribution information")
    return dual_prompt(req) if VARIANT=='split' else req


def builder(late):
    def build(inst, params, groups, reports, *, env=None, **kwargs):
        fleet = observed_state(env) if env is not None else None
        library = dict(fixed_instance=inputs['fixed_instance'], groups=groups)
        req = request('matched_raw',library,inputs['template'],inst['name'],reports,
                      stage='refresh' if fleet is not None else 'initial',
                      clock=fleet['clock_min'] if fleet is not None else 0.,fleet=fleet)
        ctx = json.loads(req['messages'][1]['content'])
        ctx['objective_weights']['late_min'] = late
        ctx['base_travel_time_uncertainty'] = inputs['distribution']
        req['messages'][1]['content'] = json.dumps(ctx,separators=(',',':'),allow_nan=False)
        return distance_only(req)
    return build


def check():
    rows = split['train'] + split['test']
    assert len(split['train']) == len(split['test']) == 80
    assert len({r['name'] for r in rows}) == 160
    assert set(TRACE) <= {r['name'] for r in split['train']}
    for row in rows:
        tr.load(row)
        scenario_draw(row['name'])
    from stochastic_arc_times import ArcRealization,scenario_seed
    import numpy as np
    for part in ('train','test'):
        for row in split[part]:
            draw=scenario_draw(row['name'])
            expected=ArcRealization.generate(101,scenario_seed(2026121601,part,row['name']),.2)
            np.testing.assert_array_equal(draw.factors,expected.factors)
    assert len({digest(req) for _,req in requests()})==59
    assert len({digest(builder(5)(inst,{},groups0,reports)) for inst,reports in map(tr.load,split['test'])})==23
    for late in (2.5, 5, 10):
        prompts = [req for _,req in requests(late)]
        prompts.extend(builder(late)(inst,{},groups0,reports) for inst,reports in map(tr.load,split['test']))
        assert len(prompts) == 139
        for req in prompts:
            ctx = json.loads(req['messages'][1]['content'])
            assert 'distance' in ctx and 'base_travel_time_uncertainty' not in ctx
            assert ctx['objective_weights']['late_min'] == late
    print('Daily factors and Raw requests validated. CUDA:',torch.cuda.is_available())


def requests(late=5):
    lib=dict(fixed_instance=inputs['fixed_instance'],groups=groups0)
    for row in [None]+[r for r in split['train'] if r['kind']!='BASE']:
        name=row['name'] if row else 'BASE'
        reports=tr.load(row)[1] if row else []
        acc=row and row['kind']=='ACCIDENT'
        req=request('matched_raw',lib,inputs['template'],name,reports,
                    stage='offline_disclosure' if acc else 'initial',
                    clock=reports[0]['revealed_at_min'] if acc else 0.)
        ctx=json.loads(req['messages'][1]['content'])
        ctx['objective_weights']['late_min']=late
        ctx['base_travel_time_uncertainty']=inputs['distribution']
        req['messages'][1]['content']=json.dumps(ctx,separators=(',',':'),allow_nan=False)
        yield name,distance_only(req)


def cache(late, paid):
    client=OpenRouterClient(SHARED/'calls',allow_paid=paid)
    folder=SHARED/f'cache_{late}'
    scores={}
    for name,req in requests(late):
        ids=json.loads(req['messages'][1]['content'])['selectable_customers']
        g=parse(client(req),groups0,ids)
        scores[name]=dict(confidence=[dict(cluster=k+1,customer=n,score=v) for k,s in g.items() for n,v in s.items()])
        if VARIANT=='split':
            scores[name]['priority']=[dict(cluster=k+1,customer=n,score=v) for k,s in g.priority.items() for n,v in s.items()]
    for row in split['train']:
        n=row['name']
        acc=row['kind']=='ACCIDENT'
        tr.write(folder/'train_cache'/(n+'.json'),dict(initial=scores[n] if row['kind']=='RAIN' else scores['BASE'],
            post_disclosure=scores[n] if acc else None,revealed_at_min=tr.load(row)[1][0]['revealed_at_min'] if acc else 0.))
    tr.write(folder/'groups.json',groups0)
    tr.write(folder/'split.json',split)
    tr.setup(5,portable=True,confidence_cache=folder,dataset=DATA)


def train(label, draws=0):
    late,kl = SPECS[label]
    folder = OUTPUT/'runs'/label
    args = ['--variant',VARIANT,'--cross-group-alpha',str(ALPHA),'--gate',gate(label),'--late',str(late),
            '--cases','80','--epochs','250','--batch','16','--rollouts','100',
            '--match-train20-budget','--kl-anneal-epochs','1000','--kl-coef',str(kl),
            '--train-dataset',str(DATA),
            '--out',str(folder),'--snapshot-every','25','--trace-rows','0']
    args += ['--pure','--trace-groups',str(ROOT/'groups.json')] if label.startswith('Pure') else ['--confidence-cache',str(SHARED/f'cache_{late}')]
    if draws:
        args.extend(['--draws-per-scenario', str(draws)])
    for name in TRACE:
        args.extend(['--trace-scenario',name])
    env = dict(os.environ,OMP_NUM_THREADS='4')
    for key in ('PYTHONPATH','OPENAI_API_KEY','OPENROUTER_API_KEY'):
        env.pop(key,None)
    subprocess.run([sys.executable,'-u','-m','experiments.fleet_pomo_kl.train',*args],
                   cwd=CODE,env=env,check=True)


class Missing(Exception):
    pass


def test(label,paid,draws=0):
    late,kl = SPECS[label]
    folder = OUTPUT/'runs'/label
    state = torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
    p = state['protocol']
    if p.get('draws_per_scenario',0) != draws:
        raise ValueError('Wrong training draw pool')
    if (p['scope'],p['objective'],p['kl_coef'],state['state']['epoch']) != (
            'daily-v1',[100,1,late],kl,250):
        raise ValueError('Checkpoint mismatch')
    cfg = tr.read(CODE/'experiment_inputs/fleet_context/config_l5.json')
    cfg['environment']['late_penalty'] = late
    model = tr.FleetContextKimPolicy(**cfg['model']).cuda().eval()
    from dual_scores import weights
    assert p['routing_weights']==[2.5*v for v in weights()]
    assert p['gate']==gate(label)
    model.gate=gate(label)
    assert p['variant']==VARIANT and p.get('cross_group_alpha',0.)==ALPHA
    model.cross_group_alpha = ALPHA
    model.load_state_dict(state['model'])
    groups = tr.read(SHARED/f'cache_{late}'/'groups.json')
    client = OpenRouterClient(SHARED/'calls',allow_paid=paid)
    def lookup(req):
        key = digest(req)
        if VARIANT=='soft' and key not in initial:
            base=ROOT.parent/'rc101_daily_followup_20261224/distance_only/train_pool_10/runs/B5/test80/instances'
            if not initial:
                for f in base.glob('*/calls.json'):
                    for call in tr.read(f):
                        if call['response'].get('confidence'):initial[digest(call['request'])]=call['response']
                for path in (ROOT.parent/'rc101_daily_epoch_s46/distance_only/calls').glob('*/response.json'):
                    if path.parent.name==key:initial[key]=tr.read(path)
            prior=ROOT.parent/'rc101_daily_epoch_s46/distance_only/calls'/key/'response.json'
            if prior.is_file():initial[key]=tr.read(prior)
        if key in initial:
            return initial[key]
        path = SHARED/'calls'/key
        if not (path/'response.json').exists() and (not paid or (path/'attempted').exists()):
            raise Missing(key)
        return client(req)
    out = folder/'test80'
    rows,missing = [],{}
    for row in split['test']:
        name = row['name']
        dest = out/'instances'/name
        if not (dest/'result.json').exists():
            inst,reports = tr.load(row)
            try:
                evaluate_instance(model,inst,cfg['environment'],groups,reports,template=inputs['template'],
                                  client=lookup,out=dest,beta=5.,request_builder=builder(late),env_class=OnlineEnv)
            except Missing as exc:
                missing[name] = str(exc)
                continue
        rows.append(dict(name=name,**tr.read(dest/'result.json')['metrics']))
    tr.write(out/'evaluation_status.json',dict(evaluated=len(rows),missing=missing))
    print(label,'Test',len(rows),'/80, missing',len(missing))
    if len(rows)==80:
        tr.write(out/'results.json',rows)
        print({k:sum(row[k] for row in rows)/80 for k in rows[0] if k!='name'})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label',choices=['check',*SPECS])
    parser.add_argument('--test-only',action='store_true')
    parser.add_argument('--allow-paid',action='store_true',help='Allow new OpenRouter requests for Test only')
    parser.add_argument('--allow-train-paid',action='store_true',help='Allow up to 59 paid training requests')
    parser.add_argument('--draws-per-scenario',type=int,choices=(0,5,10,25,50,125,250),default=0,
                        help='0 retains original fixed days. Positive K cycles through K draws per training case.')
    args = parser.parse_args()
    if args.draws_per_scenario:
        OUTPUT = OUTPUT / f'train_pool_{args.draws_per_scenario}'

    if not (ROOT/'travel/manifest.json').exists():
        from prepare import prepare
        prepare()
    check()
    if args.label!='check':
        if not torch.cuda.is_available():
            raise SystemExit('CUDA required')
        label = args.label
        if not args.test_only and not (OUTPUT/'runs'/label/'complete.json').exists():
            if not label.startswith('Pure'):
                raise SystemExit('Use followup_worker.py for verified cached training')
            train(label, args.draws_per_scenario)
        if not label.startswith('Pure'):
            test(label,args.allow_paid,args.draws_per_scenario)
