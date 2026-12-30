import settings as q
import run_distance as r
from dual_scores import Dual
import torch, tempfile,json,sys
from pathlib import Path
from experiments.concurrent_fleet_pair.env import TensorFleetEnv
from experiments.fleet_alt_rl.state import observe,action_bias
from unittest.mock import patch
torch.set_num_threads(1)
tmp=tempfile.TemporaryDirectory()
r.OUTPUT=Path(tmp.name)
r.check()
for name,(variant,alpha) in q.jobs.items():
 r.choose(name,variant,alpha)
 with patch.object(r.subprocess,'run') as run:
  r.train(name,10)
 args=run.call_args.args[0][4:]
 assert args[args.index('--variant')+1]==variant and ('--pure' in args)==(variant=='uniform')
 if variant=='split':
  r.SHARED=Path(tmp.name)/'mock'
  def fake(self,req):
   ids=json.loads(req['messages'][1]['content'])['selectable_customers']
   return {'group':{str(i):i/101 for i in ids},'priority':{str(i):1-i/101 for i in ids}}
  with patch.object(r.OpenRouterClient,'__call__',fake):r.cache(5,False)
  args[args.index('--confidence-cache')+1]=str(r.SHARED/'cache_5')
  assert set(next(r.requests())[1]['response_format']['json_schema']['schema']['required'])=={'priority','group'}
 with patch.object(sys,'argv',['train',*args]),patch.object(r.tr,'episode',side_effect=StopIteration):
  try:r.tr.main()
  except StopIteration:pass
 p=r.tr.read(r.OUTPUT/'runs'/name/'experiment.json')
 assert p['variant']==variant and p.get('cross_group_alpha',0.)==alpha
 _,_,_,cfg,Env=r.tr.setup(5,portable=True,confidence_cache=r.SHARED/'cache_5',dataset=r.DATA)
 pure=variant=='uniform'
 assert p['objective']==[100,1,q.late[name]] and p['kl_coef']==.1
 assert p['gate']==q.gate(name)
 cfg['environment']['late_penalty']=q.late[name]
 if pure:Env=TensorFleetEnv
 net=(r.tr.FleetContextPolicy if pure else r.tr.FleetContextKimPolicy)(**cfg['model'])
 net.variant=variant; net.gate=r.gate(name);net.cross_group_alpha=alpha
 for kind in ['BASE','RAIN','ACCIDENT']:
  row=next(row for row in r.split['train'] if row['kind']==kind)
  item=r.tr.load(row)
  env=Env(item[0],2,cfg['environment'],device='cpu')
  tr=r.DecisionTrace(Path(tmp.name)/name,name,46,1,row['name'],2,[0],groups=r.groups0)
  net.train()
  original=r.tr.prior_kl
  def check_entropy(probs,e,alpha,uniform):
   assert uniform
   actual,live=original(probs,e,alpha,uniform)
   mask=e.frame()['mask']
   expected_live=(mask.sum(1)>1)&~e.done
   assert torch.equal(live,expected_live)
   ref=mask.sum(1).clamp_min(1).float().log()+torch.special.xlogy(probs.float(),probs.float()).sum(1)
   torch.testing.assert_close(actual,ref.masked_fill(~live,0.),atol=1e-5,rtol=1e-5)
   return actual,live
  with patch.object(r.tr,'prior_kl',side_effect=check_entropy):
   stats,(pg,kl)=r.tr.episode(net,env,item,1,2,amp=False,guided=not pure,trace=tr,coef=.1)
  assert kl>0
  (pg+.1*kl).backward()
  assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
  net.zero_grad()
  print(name,kind,'ok',round(kl.item(),2),flush=True)
  if not pure:
   def dummy(req):
    ids=json.loads(req['messages'][1]['content'])['selectable_customers']
    if variant=='split':return fake(None,req)
    return {'confidence':{str(i):.7 for i in ids}}
   r.evaluate_instance(net.eval(),item[0],cfg['environment'],r.groups0,item[1],template=r.inputs['template'],client=dummy,out=Path(tmp.name)/name/'test80'/'instances'/row['name'],beta=5.,request_builder=r.builder(5),env_class=r.OnlineEnv,amp=False)
  else:
   bare=r.tr.FleetContextPolicy(**cfg['model']).eval();bare.variant='test';bare.load_state_dict(net.state_dict())
   trace=r.DecisionTrace(Path(tmp.name)/'test_tracking',name,46,250,row['name'],1,groups=r.groups0)
   with torch.no_grad():r.tr.episode(bare,TensorFleetEnv(item[0],1,cfg['environment'],device='cpu'),item,1,1,False,train=False,guided=False,trace=trace)
print('PASS')


