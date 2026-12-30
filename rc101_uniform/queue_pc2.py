"""Windows launcher for RC101 daily U05-U08. Default is a free preflight."""
from pathlib import Path
import os,sys,json,time,subprocess,msvcrt,argparse
from settings import jobs,late,gate
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'distance_only/train_pool_10/runs'
pairs=[['Raw_U05','B_U06'],['Event_U07','Event_U08']]
def read(path):return json.loads(path.read_bytes())
def lock(path,wait=False):
    f=path.open('a+b')
    while True:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            return f
        except OSError:
            if not wait:raise
            time.sleep(30)
def verify(n):
    f=BASE/n
    p=read(f/'complete.json')['protocol']
    assert p==read(f/'experiment.json')
    assert p['variant']==jobs[n][0] and p['gate']==gate(n) and p['late']==late[n]
    assert (p['seed'],p['epochs'],p['draws_per_scenario'],p['batch'],p['rollouts'],p['kl_coef'],p['objective'])==(46,250,10,16,100,.1,[100,1,5])
    rows=read(f/'test80/results.json')
    assert len(rows)==80 and {x['name'] for x in rows}=={x['name'] for x in read(ROOT/'dataset/split.json')['test']}
    assert all(abs(x['reward']+(100*x['vehicles']+x['travel_time']+5*x['total_late'])/1696.95+5*x['unserved'])<1e-5 for x in rows)
    print(n,'Test80', {k:sum(x[k] for x in rows)/80 for k in ('reward','vehicles','travel_time','total_late','unserved')},flush=True)
def preflight():
    import run_distance as r
    r.check()
    r.tr.setup(5,portable=True,confidence_cache=r.SHARED/'cache_5',dataset=r.DATA)
    initial={r.digest(r.builder(5)(inst,{},r.groups0,reports)) for inst,reports in map(r.tr.load,r.split['test'])}
    assert len(initial)==23 and initial<=set(r.initial)
    print('Test initial cache 23/23. Queue:',pairs,flush=True)
def worker(stage,n):
    import run_distance as r
    r.choose(n,*jobs[n])
    r.OUTPUT=r.OUTPUT/'train_pool_10'
    if stage=='train':r.train(n,10)
    else:
        r.test(n,True,10)
        verify(n)
def start(stage,name):
    f=BASE/name
    f.mkdir(parents=True,exist_ok=True)
    print(time.ctime(),stage,name,flush=True)
    with (f/'worker.log').open('a') as log:
        return subprocess.Popen([sys.executable,'-B','-u',__file__,'--worker',stage,name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',action='store_true')
    parser.add_argument('--worker',nargs=2,help=argparse.SUPPRESS)
    parser.add_argument('--after-dual',type=Path,help='Location of an existing rc101_dual queue on this PC')
    args=parser.parse_args()
    if args.worker:
        stage,n=args.worker
        assert n in sum(pairs,[]) and stage in ('train','test')
        return worker(stage,n)
    preflight()
    if not args.start:return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    if not os.environ.get('OPENROUTER_API_KEY'):raise RuntimeError('Set OPENROUTER_API_KEY in this session before launch')
    guard=lock(ROOT/'queue.lock')
    dual=args.after_dual or ROOT.parent/'rc101_dual'
    if args.after_dual and not (dual/'queue.lock').is_file():raise ValueError('Expected an existing dual queue.lock')
    if dual.is_dir():
        print('Waiting for dual queue lock:',dual,flush=True)
        prior=lock(dual/'queue.lock',True)
    failed=[]
    for pair in pairs:
        procs={n:start('train',n) for n in pair if not (BASE/n/'complete.json').exists()}
        for n,p in procs.items():
            if p.wait():failed.append(n)
        for n in pair:
            if n in failed:continue
            if not (BASE/n/'test80/results.json').exists() and start('test',n).wait():failed.append(n)
            else:verify(n)
    if failed:raise RuntimeError('Review worker.log for '+str(failed))
    print('All four Test80 verified')
if __name__=='__main__':main()

