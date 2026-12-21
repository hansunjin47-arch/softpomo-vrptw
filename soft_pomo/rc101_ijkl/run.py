"""RC101 IID CV=.2 additional experiments. Run from any directory."""
import argparse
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

SPECS = {'I': (10, .1), 'J': (10, 0.), 'K': (5, .1), 'L': (2.5, .1)}
TRACE = ['RC101_BASE_TRAIN007','RC101_RAIN_IID001','RC101_ACC_IID001']
DATA = ROOT / 'dataset'
tr.data_module.SOURCE = DATA
split = tr.read(DATA/'split.json')
inputs = tr.read(ROOT/'test_inputs.json')
initial = tr.read(ROOT/'initial_responses.json')


def digest(req):
    return hashlib.sha256(json.dumps(req,sort_keys=True,allow_nan=False).encode()).hexdigest()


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
        return req
    return build


def check():
    rows = split['train'] + split['test']
    assert len(split['train']) == len(split['test']) == 80
    assert len({r['name'] for r in rows}) == 160
    assert set(TRACE) <= {r['name'] for r in split['train']}
    for row in rows:
        tr.load(row)
        scenario_draw(row['name'])
    for late in (10,5,2.5):
        art,_,_,cfg,_ = tr.setup(5,portable=True,confidence_cache=ROOT/f'cache_{late}',dataset=DATA)
        groups = tr.read(art/'groups.json')
        for row in split['test']:
            inst,reports = tr.load(row)
            req = builder(late)(inst,cfg['environment'],groups,reports)
            if digest(req) not in initial:
                raise ValueError((late,row['name'],digest(req)))
        print('late',late,'Train80 cache and Test80 initial requests OK')
    print('160 matrices OK. PyTorch',torch.__version__,'CUDA available:',torch.cuda.is_available())


def train(label):
    late,kl = SPECS[label]
    folder = ROOT/'runs'/label
    args = ['--gate','new','--new-rule','continuous','--late',str(late),
            '--cases','80','--epochs','250','--batch','16','--rollouts','100',
            '--match-train20-budget','--kl-anneal-epochs','1000','--kl-coef',str(kl),
            '--train-dataset',str(DATA),'--confidence-cache',str(ROOT/f'cache_{late}'),
            '--out',str(folder),'--snapshot-every','25','--trace-rows','0']
    for name in TRACE:
        args.extend(['--trace-scenario',name])
    env = dict(os.environ,OMP_NUM_THREADS='4')
    for key in ('PYTHONPATH','OPENAI_API_KEY','OPENROUTER_API_KEY'):
        env.pop(key,None)
    subprocess.run([sys.executable,'-u','-m','experiments.fleet_pomo_kl.train',*args],
                   cwd=CODE,env=env,check=True)


class Missing(Exception):
    pass


def test(label,paid):
    late,kl = SPECS[label]
    folder = ROOT/'runs'/label
    state = torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
    p = state['protocol']
    if (p['gate'],p['new_rule'],p['objective'],p['kl_coef'],state['state']['epoch']) != (
            'new','continuous',[100,1,late],kl,250):
        raise ValueError('Checkpoint mismatch')
    cfg = tr.read(CODE/'experiment_inputs/fleet_context/config_l5.json')
    cfg['environment']['late_penalty'] = late
    model = tr.FleetContextKimPolicy(**cfg['model']).cuda().eval()
    model.gate,model.new_rule,model.cross_group_alpha = 'new','continuous',0.
    model.load_state_dict(state['model'])
    groups = tr.read(ROOT/f'cache_{late}'/'groups.json')
    client = OpenRouterClient(ROOT/'calls',allow_paid=paid)
    def lookup(req):
        key = digest(req)
        if key in initial:
            return initial[key]
        path = ROOT/'calls'/key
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
    parser.add_argument('label',choices=['check','all',*SPECS])
    parser.add_argument('--test-only',action='store_true')
    parser.add_argument('--allow-paid',action='store_true',help='Allow new OpenRouter requests for Test only')
    args = parser.parse_args()
    check()
    if args.label!='check':
        if not torch.cuda.is_available():
            raise SystemExit('CUDA required')
        for label in (SPECS if args.label=='all' else [args.label]):
            if not args.test_only and not (ROOT/'runs'/label/'complete.json').exists():
                train(label)
            test(label,args.allow_paid)
