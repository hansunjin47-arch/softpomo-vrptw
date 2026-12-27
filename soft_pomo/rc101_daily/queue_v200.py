"""RC101 V200 PC2 queue. No new training requests in this runner."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, os, sys, subprocess, time, math, traceback
from filelock import FileLock
from pc2_followup import PAIRS as OLD_PAIRS, TEST, ROOT

PAIRS=(('Pure5','B5'),('Raw5','B10'))
LABELS=sum(PAIRS,())
BASE=ROOT/'distance_only/vehicle_200'
QUEUE=BASE/'queue'
RUNS=BASE/'train_pool_10/runs'
def read(path):
    return json.loads(path.read_bytes())

def valid_test(folder):
    if not (folder/'test80/results.json').exists() or not (folder/'complete.json').exists():
        return False
    rows=read(folder/'test80/results.json')
    return (read(folder/'complete.json')['epochs']==250 and len(rows)==len(TEST)==80
            and {r['name'] for r in rows}==TEST and all(math.isfinite(r['reward']) for r in rows))

def waiting(previous):
    remaining=[]
    for label,k in sum(OLD_PAIRS,[]):
        folder=previous/'distance_only'/('' if k==1 else f'train_pool_{k}')/'runs'/label
        if not valid_test(folder): remaining.append(f'{label}_K{k}')
    for late in (5,10):
        if not (BASE/f'cache_{late}/verified.json').exists(): remaining.append(f'cache_{late}')
    return remaining

def command(label):
    assert label in LABELS
    return [sys.executable,'-u',str(ROOT/'run_distance.py'),label,'--vehicle-cost','200',
            '--draws-per-scenario','10']+([] if label=='Pure5' else ['--allow-paid'])

def validate(label):
    folder=RUNS/label
    assert valid_test(folder)
    p=read(folder/'complete.json')['protocol']
    late=10 if label=='B10' else 5
    assert p['objective']==[200,1,late] and p['vehicle_cost']==200 and p['reward_denominator']==1696.95
    assert p.get('gate','always')==('new' if label.startswith('B') else 'always')
    assert p['kl_coef']==(0 if label=='Pure5' else 0.1)
    assert (p['seed'],p['batch'],p['rollouts'],p['draws_per_scenario'],p['cases'],p['epochs'])==(46,16,100,10,80,250)
    assert p['travel_time_cv']==.2 and p['scope']=='daily-v1' and p['match_train20_budget']
    if label!='Pure5':
        assert p['confidence_cache']==read(BASE/f'cache_{late}/verified.json')['confidence_cache']
    assert all((folder/f'checkpoints/epoch_{i:04}.pt').is_file() for i in range(0,251,25))
    assert read(folder/'config.json')['protocol']==p
    for scenario in read(folder/'test80/results.json'):
        cost=(200*scenario['vehicles']+scenario['travel_time']+late*scenario['total_late'])/1696.95+5*scenario['unserved']
        assert math.isclose(-scenario['reward'],cost,rel_tol=2e-6,abs_tol=2e-6)
        if label!='Pure5':
            calls=read(folder/'test80/instances'/scenario['name']/'calls.json')
            for call in calls:
                weights=json.loads(call['request']['messages'][1]['content'])['objective_weights']
                assert weights['vehicle']==200 and weights['late_min']==late
    for table in ('decisions','candidates','routes','rollouts'):
        paths=list((folder/'tracking_test').rglob(table+'.parquet'))
        assert len(paths)==80 and {f.parents[1].name for f in paths}==TEST
    assert len(list((folder/'epochs').glob('*.json')))==250

def worker(label):
    folder=RUNS/label
    for attempt in range(5):
        if valid_test(folder): break
        log=QUEUE/f'{label}_{time.time_ns()}.log'
        with log.open('xb') as stream:
            task=subprocess.Popen(command(label),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            print(time.ctime(),label,'started',task.pid,log.name,flush=True)
            rc=task.wait()
        if rc==0: break
        msg=log.read_text(errors='replace')
        if attempt==4 or not any(t in msg for t in ('CUDA error','CUDA out of memory','device-side assert')):
            raise RuntimeError(str(log))
        time.sleep(300*(attempt+1))
        import torch
        if (folder/'checkpoint.pt').exists():
            saved=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
            assert all(torch.isfinite(x).all() for x in saved['model'].values())
            del saved
    validate(label)
    (QUEUE/f'{label}.done').write_text('250 epochs and Test80 verified')
    print(time.ctime(),label,'verified',flush=True)

def main(previous):
    assert os.environ.get('OPENROUTER_API_KEY')
    assert (previous/'dataset/split.json').read_bytes()==(ROOT/'dataset/split.json').read_bytes()
    print('V200 K10 pairs',PAIRS,flush=True)
    with FileLock(str(QUEUE/'training.lock'),timeout=0):
        last=None
        while True:
            wait=waiting(previous)
            if last!=wait: print(time.ctime(),'Waiting for',wait,flush=True)
            if not wait: break
            last=wait
            time.sleep(300)
        from verify_v200 import preflight,r
        preflight(previous)
        for late in (5,10): print('cache',late,r.verify_cache(late),flush=True)
        subprocess.run([sys.executable,'verify_epoch.py'],cwd=ROOT,check=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for pair in PAIRS:
                list(pool.map(worker,pair))
        print('All four V200 Test80 runs verified',flush=True)

if __name__=='__main__':
    QUEUE.mkdir(parents=True,exist_ok=True)
    main(Path(sys.argv[1]).resolve())
