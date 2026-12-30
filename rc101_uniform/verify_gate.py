"""No API or training. Check guidance and entropy on identical states."""
import torch
import run_distance as r
from experiments.concurrent_fleet_pair.policy import mix_new_customers
torch.set_num_threads(1)
torch.manual_seed(46)
_,_,_,cfg,Env=r.tr.setup(5,portable=True,confidence_cache=r.SHARED/'cache_5',dataset=r.DATA)
net=r.tr.FleetContextKimPolicy(**cfg['model']).train()
net.new_customer_epsilon=.05
net.cross_group_alpha=0.
for kind in ('BASE','RAIN','ACCIDENT'):
    row=next(row for row in r.split['train'] if row['kind']==kind)
    item=r.tr.load(row)
    env=Env(item[0],2,cfg['environment'],device='cpu')
    starts,enc=net.encode_events(*item,batch_size=1)
    seen=set()
    with torch.no_grad():
        for step in range(600):
            if bool(env.done.all()):break
            frame=env.frame()
            net.variant='raw_uniform'
            net.gate='event'
            event=net.probabilities(frame,starts,enc,env)
            raw=env.entropy_probs
            off=env.time<net.first_report
            live=~env.done
            reference=r.tr.FleetContextPolicy.probabilities(net,frame,starts,enc,env)
            torch.testing.assert_close(raw,reference)
            net.variant='guided_uniform'
            twin=net.probabilities(frame,starts,enc,env)
            torch.testing.assert_close(twin,event)
            net.gate='always'
            always=net.probabilities(frame,starts,enc,env)
            if (off&live).any():
                seen.add('before')
                torch.testing.assert_close(event[off&live],raw[off&live])
            if (~off&live).any():
                seen.add('after')
                torch.testing.assert_close(event[~off&live],always[~off&live])
            if (event-raw).abs().max()>1e-5:seen.add('changed')
            env.step(event.argmax(1),validate=True)
    assert bool(env.done.all())
    assert ('before' in seen)==(kind!='RAIN')
    assert ('after' in seen)==(kind!='BASE')
    assert ('changed' in seen)==(kind!='BASE')
    print(kind,seen)

