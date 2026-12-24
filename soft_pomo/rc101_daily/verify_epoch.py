import run_distance as r
import numpy as np
import torch, tempfile
from stochastic_arc_times import training_draw
from experiments.concurrent_fleet_pair.env import TensorFleetEnv as Pure
from pathlib import Path
torch.set_num_threads(1)
r.check()
rows=r.split['train']
seen=set()
values=[]
for epoch in range(1,251):
    for row in rows:
        d=training_draw(row['name'],epoch,250)
        seen.add(d.seed)
        values.append(d.factors[0,1])
assert len(seen)==len(set(values))==20000
assert not seen.intersection(r.scenario_draw(row['name']).seed for row in r.split['test'])
print('draws,mean,cv',len(seen), np.mean(values),np.std(values)/np.mean(values))
for k in (5,10,25,50,125,250):
    for row in rows:
        assert training_draw(row['name'],1,k).seed == training_draw(row['name'],1+k,k).seed
        assert training_draw(row['name'],1,k).seed == training_draw(row['name'],1,250).seed
# Adapter fixture only. Synthetic scores never enter the experiment cache.
with tempfile.TemporaryDirectory() as temp:
    folder=Path(temp)
    scores=dict(confidence=[dict(cluster=k,customer=n,score=0.5)
                            for k,g in enumerate(r.groups0,1) for n in g])
    r.tr.write(folder/'groups.json',r.groups0)
    r.tr.write(folder/'split.json',r.split)
    for row in rows:
        acc=row['kind']=='ACCIDENT'
        r.tr.write(folder/'train_cache'/(row['name']+'.json'),
                   dict(initial=scores,post_disclosure=scores if acc else None,
                        revealed_at_min=r.tr.load(row)[1][0]['revealed_at_min'] if acc else 0.))
    _,_,_,cfg,Guided=r.tr.setup(5,portable=True,confidence_cache=folder,dataset=r.DATA)
for name in r.TRACE:
    inst,public=r.tr.load(next(row for row in rows if row['name']==name))
    for epoch in [1,2,250]:
        envs=[cls(inst,2,cfg['environment'],device='cpu',travel_realization=training_draw(name,epoch,10)) for cls in [Pure,Guided]]
        assert torch.equal(envs[0]._arc_factors,envs[1]._arc_factors)
        assert torch.equal(envs[0].base,envs[1].base)
        assert envs[0].stochastic_seed==envs[1].stochastic_seed
        assert envs[0].stochastic_seed!=r.scenario_draw(name).seed
print('paired env checks OK')

# Compare first-step guidance and the KL mask on the same observable state.
for name in r.TRACE:
    row=next(row for row in rows if row['name']==name)
    inst,public=r.tr.load(row)
    model=r.tr.FleetContextKimPolicy(**cfg['model']).cpu().eval()
    model.cross_group_alpha=0.
    with torch.no_grad():
        values=[]
        for label in ('B5','Raw5'):
            model.gate=r.gate(label)
            env=Guided(inst,1,cfg['environment'],device='cpu',travel_realization=training_draw(name,1,10))
            st,enc=model.encode_events(inst,public,batch_size=1)
            probs=model.probabilities(env.frame(),st,enc,env)
            kl,active=r.tr.prior_kl(probs,env)
            assert bool(env.allow_guidance.item())==(label=='Raw5' or row['kind']=='RAIN')
            if not env.allow_guidance.item():assert kl.item()==0 and not active.item()
            values.append(probs.clone())
        assert torch.equal(*values)==(row['kind']=='RAIN')
print('B/Raw dispatch and KL checks OK')
