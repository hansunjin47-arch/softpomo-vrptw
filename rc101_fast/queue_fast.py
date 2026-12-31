"""Run only the chosen PC's pairs. Default is an offline preflight."""
import argparse,os,sys,subprocess,json,time,msvcrt
from pathlib import Path
from settings import jobs,late,pairs,gate
root=Path(__file__).resolve().parent
runs=root/'distance_only/runs'
def read(p):return json.loads(p.read_bytes())
def lock(p,wait=False):
    f=p.open('a+b')
    while True:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            return f
        except OSError:
            if not wait:raise
            time.sleep(30)

def verify(name):
    folder=runs/name
    p=read(folder/'complete.json')['protocol']
    assert p==read(folder/'experiment.json')
    assert (p['variant'],p['gate'],p['travel_time_cv'],p.get('draws_per_scenario',0))==(jobs[name][0],gate(name),cv,k)
    assert (p['seed'],p['epochs'],p['batch'],p['rollouts'],p['kl_coef'],p['objective'])==(46,250,16,100,.1,[100,1,late[name]])
    rows=read(folder/'test80/results.json')
    assert len(rows)==80 and {x['name'] for x in rows}=={x['name'] for x in read(root/'dataset/split.json')['test']}
    assert all(abs(x['reward']+(100*x['vehicles']+x['travel_time']+late[name]*x['total_late'])/1696.95+5*x['unserved'])<1e-5 for x in rows)
    print(name,'Test80', {key:sum(x[key] for x in rows)/80 for key in ('reward','vehicles','travel_time','total_late','unserved')},flush=True)

def run_one(n):
    import run_distance as r
    r.choose(n,*jobs[n])
    f=runs/n
    if not (f/'complete.json').exists():r.train(n,k)
    if not n.startswith('Pure') and not (f/'test80/results.json').exists():
        guard=lock(root/'test.lock',True)
        r.test(n,True,k)
    verify(n)

def start(n):
    f=runs/n
    f.mkdir(parents=True,exist_ok=True)
    with (f/'worker.log').open('a') as log:
        return subprocess.Popen([sys.executable,'-B','-u',__file__,'--pc',str(pc),'--worker',n],cwd=root,stdout=log,stderr=subprocess.STDOUT)

def main():
    queue=pairs[pc]
    if args.worker:
        assert args.worker in sum(queue,[])
        return run_one(args.worker)
    import run_distance as r
    r.check()
    for l in sorted(set(late[n] for n in sum(queue,[]))):
        r.tr.setup(5,portable=True,confidence_cache=r.SHARED/f'cache_{l}',dataset=r.DATA)
        keys={r.digest(r.builder(l)(inst,{},r.groups0,reports)) for inst,reports in map(r.tr.load,r.split['test'])}
        assert len(keys)==23 and keys<=r.initial.keys()
    print('Verified',cv,k,queue,flush=True)
    if not args.start:return
    if not r.torch.cuda.is_available() or not os.environ.get('OPENROUTER_API_KEY'):raise RuntimeError('CUDA and OPENROUTER_API_KEY required')
    guard=lock(root/'queue.lock')
    failed=[]
    def mark(state):
        path=root/f'status_pc{pc}.json'
        path.with_suffix('.tmp').write_text(json.dumps(dict(state=state,time=time.ctime(),pid=os.getpid(),pairs=queue,failed=failed),indent=2))
        path.with_suffix('.tmp').replace(path)
        print(time.ctime(),state,flush=True)
    previous=args.after or root.parent/('rc101_daily_uniform4' if pc==1 else 'rc101_uniform')
    if args.after and not (previous/'queue.lock').exists():raise ValueError('Missing predecessor queue.lock')
    if previous.is_dir():
        mark('waiting for '+str(previous))
        prior=lock(previous/'queue.lock',True)
    for i,pair in enumerate(queue,1):
        mark('pair '+str(i))
        workers={n:start(n) for n in pair}
        for n,p in workers.items():
            if p.wait():failed.append(n)
            else:verify(n)
    mark('finished with failures' if failed else 'complete')
    if failed:raise RuntimeError(failed)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pc',type=int,choices=[1,2],required=True)
    parser.add_argument('--after',type=Path)
    parser.add_argument('--start',action='store_true')
    parser.add_argument('--worker',help=argparse.SUPPRESS)
    args=parser.parse_args()
    pc=args.pc
    cv,k=(0,0) if pc==1 else (.2,10)
    os.environ['RC101_FAST_CV']=str(cv)
    main()

