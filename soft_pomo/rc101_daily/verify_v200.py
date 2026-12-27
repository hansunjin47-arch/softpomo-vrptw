"""CPU-only preflight and preparation. API use requires --prepare-paid."""
import sys, json, hashlib
from pathlib import Path
from filelock import FileLock
import run_distance as r
from experiments.concurrent_fleet_pair.env import TensorFleetEnv
from stochastic_arc_times import training_draw
import torch

def preflight(previous=None):
    r.configure(200,10)
    r.check()
    cfg=r.tr.read(r.CODE/'experiment_inputs/fleet_context/config_l5.json')
    assert r.tr.environment(cfg,100,5)==cfg['environment']
    if previous:
        for path in list(r.DATA.rglob('*'))+[r.CODE/'stochastic_arc_times.py',r.ROOT/'travel/manifest.json',r.ROOT/'groups.json',r.ROOT/'test_inputs.json']:
            if path.is_file(): assert path.read_bytes()==(previous/path.relative_to(r.ROOT)).read_bytes(),path
        for row in r.split['test']:
            f=r.ROOT/'travel/test'/(row['name']+'.npz')
            assert f.read_bytes()==(previous/f.relative_to(r.ROOT)).read_bytes()
    seeds=set()
    for row in r.split['train']:
        for k in range(1,11):
            draw=training_draw(row['name'],k,10)
            assert draw.seed==training_draw(row['name'],k+240,10).seed
            seeds.add(draw.seed)
    assert len(seeds)==800
    inst,_=r.tr.load(r.split['test'][0])
    for late in (5,10):
        r.configure(100,10)
        orig=list(r.requests(late))
        r.configure(200,10)
        for (n,a),(m,b) in zip(orig,r.requests(late),strict=True):
            assert n==m and r.digest(a)!=r.digest(b)
            ctx=json.loads(a['messages'][1]['content'])
            ctx['objective_weights']['vehicle']=200
            a['messages'][1]['content']=json.dumps(ctx,separators=(',',':'),allow_nan=False)
            assert a==b
        for vehicle in (100,200):
            params=r.tr.environment(cfg,vehicle,late)
            e=TensorFleetEnv(inst,2,params,'cpu')
            e.k[:]=torch.tensor([15,16])
            e.customer[:,1:]=2
            e.customer[1,1]=0
            e.travel.fill_(1741.5)
            e.late.fill_(31.25)
            m=e.metrics()
            expected=(vehicle*e.k+1741.5+late*31.25)/1696.95+5*m['unserved']
            torch.testing.assert_close(-m['reward'],expected,atol=2e-6,rtol=1e-6)
            torch.testing.assert_close(m['cost_vehicle'],vehicle*e.k/1696.95)
    print('RC101 V100/V200, L5/L10, 800 draws, 80 tests and prompt deltas verified',flush=True)

def prepare():
    r.SHARED.mkdir(parents=True,exist_ok=True)
    for late in (5,10):
        with FileLock(str(r.SHARED/f'cache_{late}.lock'),timeout=7200):
            if not (r.SHARED/f'cache_{late}/verified.json').exists():
                print('Preparing',late,flush=True)
                r.cache(late,True)
            print('Verified',late,r.verify_cache(late,create=True),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--prepare-paid',action='store_true')
    args=parser.parse_args()
    preflight(args.previous)
    if args.prepare_paid: prepare()
