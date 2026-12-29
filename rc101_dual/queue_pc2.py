from pathlib import Path
import os,sys,subprocess,msvcrt,json,math
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from dual_scores import MODES
pairs=[list(MODES)[:2],list(MODES)[2:]]
def run(name):
 return ROOT/'distance_only/train_pool_10/runs'/name
def validate(name):
 f=run(name)
 p=json.loads((f/'complete.json').read_bytes())['protocol']
 assert p['routing_weights']==[2.5*x for x in MODES[name]]
 assert p['objective']==[100,1,5] and p['seed']==46 and p['epochs']==250 and p['draws_per_scenario']==10 and p['gate']=='new' and p['kl_coef']==.1
 rows=json.loads((f/'test80/results.json').read_bytes())
 assert len(rows)==80 and {x['name'] for x in rows}=={x['name'] for x in json.loads((ROOT/'dataset/split.json').read_bytes())['test']}
 assert all(abs(x['reward']+(100*x['vehicles']+x['travel_time']+5*x['total_late'])/1696.95+5*x['unserved'])<1e-5 for x in rows)
 print(name,'Test80 reward',sum(x['reward'] for x in rows)/80,flush=True)
def main():
 if sys.argv[1:]==['--start']:
  guard=(ROOT/'queue.lock').open('a+b')
  guard.seek(0)
  msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
  if not os.environ.get('OPENROUTER_API_KEY'):raise RuntimeError('Set OPENROUTER_API_KEY in session')
  def start(stage,name):
   f=run(name)
   f.mkdir(parents=True,exist_ok=True)
   print(stage,name,flush=True)
   with (f/'worker.log').open('a') as log:
    return subprocess.Popen([sys.executable,'-B','-u',__file__,stage,name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  if start('cache',pairs[0][0]).wait():raise RuntimeError('See first worker.log')
  failed=[]
  for pair in pairs:
   procs={n:start('train',n) for n in pair if not (run(n)/'complete.json').exists()}
   for n,p in procs.items():
    if p.wait():failed.append(n)
   for n in pair:
    if n in failed:continue
    if start('test',n).wait():failed.append(n)
    else:validate(n)
  if failed:raise RuntimeError(failed)
  return
 import run_distance as r
 if len(sys.argv)==1:
  r.choose('B_PriorityGroup','split',0.)
  r.check()
  print(pairs)
  return
 stage,name=sys.argv[1:]
 assert name in MODES
 os.environ['DUAL_MODE']=name
 r.choose(name,'split',0.)
 r.OUTPUT=r.OUTPUT/'train_pool_10'
 if stage=='cache':
  r.check()
  assert r.torch.cuda.is_available()
  r.cache(5,True)
 elif stage=='train':r.train(name,10)
 elif stage=='test':r.test(name,True,10)
 else:raise ValueError(stage)
if __name__=='__main__':main()
