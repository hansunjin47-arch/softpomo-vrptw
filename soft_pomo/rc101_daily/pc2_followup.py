"""PC2 follow-up. Dry run by default. No training API calls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, json, math, os, subprocess, sys, time

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'distance_only'
PAIRS = [
    [('B5',1), ('B5',10)],
    [('Pure5',250), ('Raw5',250)],
    [('B5',250), ('Raw5_noKL',1)],
    [('B5_noKL',1), ('B5_noKL',10)],
]
PRIOR = [('Pure5',10), ('Raw5',10), ('Raw5',1), ('Raw5_noKL',10)]
TEST = {x['name'] for x in json.loads((ROOT/'dataset/split.json').read_bytes())['test']}

def folder(label,k):
    return (BASE if k==1 else BASE/f'train_pool_{k}')/'runs'/label

def complete(job):
    try:
        path=folder(*job)
        rows=json.loads((path/'test80/results.json').read_bytes())
        return (json.loads((path/'complete.json').read_bytes())['epochs']==250 and
                len(rows)==len(TEST)==80 and {x['name'] for x in rows}==TEST and
                all(math.isfinite(x['reward']) for x in rows))
    except (OSError,KeyError,TypeError,ValueError):
        return False

def command(job,paid):
    label,k=job
    cmd=[sys.executable,'-u',str(ROOT/'run_distance.py'),label]
    if k!=1:cmd.extend(['--draws-per-scenario',str(k)])
    if paid and label!='Pure5':cmd.append('--allow-paid')
    return cmd

def worker(job,paid):
    if complete(job):return True
    out=folder(*job)
    out.mkdir(parents=True,exist_ok=True)
    print('Start',job,out,flush=True)
    with (out/'pc2_followup.log').open('a') as log:
        rc=subprocess.run(command(job,paid),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
    print('End',job,'exit',rc,'Test80',complete(job),flush=True)
    return rc==0 and complete(job)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--start',action='store_true',help='Start after the prior four distance-only tests')
    p.add_argument('--allow-paid',action='store_true',help='Permit new test calls only with explicit authorization')
    args=p.parse_args()
    assert len(set(sum(PAIRS,[])))==8 and not set(PRIOR).intersection(sum(PAIRS,[]))
    for pair in PAIRS:
        for job in pair:print('done' if complete(job) else 'pending',*job)
    if not args.start:return
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'pc2_followup.lock').open('a+b') as guard:
        guard.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=None
        while True:
            wait=[j for j in PRIOR if not complete(j)]
            if not wait:break
            if wait!=last:print('Awaiting Test80',wait,flush=True)
            last=wait
            time.sleep(60)
        import run_distance as r
        if not all((BASE/'calls'/r.digest(q)/'response.json').exists() for _,q in r.requests(5)):
            raise SystemExit('Missing distance-only training responses. No paid training allowed.')
        with ThreadPoolExecutor(2) as pool:
            for pair in PAIRS:
                jobs=[pool.submit(worker,j,args.allow_paid) for j in pair]
                if not all([f.result() for f in jobs]):
                    raise SystemExit('Pair incomplete. Inspect pc2_followup.log and evaluation_status.json before resuming.')
if __name__=='__main__':main()
