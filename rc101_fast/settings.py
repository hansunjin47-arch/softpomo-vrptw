"""Two disjoint queues. CV0 uses the nominal matrix, retaining weather events."""
from itertools import chain

pairs={1:[],2:[]}
late={}
jobs={}
def gate(name):
    return {'Pure':'always','Raw':'always','B':'new','Event':'event'}[name.split('_')[0]]

for weight in (5,2.5,10):
    suffix=str(weight).replace('.','p')
    for pc in (1,2):
        if pc==2 and weight==5:
            continue
        conditions=([('Pure','Raw'),('B','Event')] if pc==1 else
                    [('Raw','B'),('Raw','B'),('Event','Event')])
        for i,models in enumerate(conditions):
            pair=[]
            for j,model in enumerate(models):
                before=pc==2 and (i==1 or (i==2 and j==1))
                variant='uniform' if model=='Pure' else 'raw_uniform' if before else 'guided_uniform'
                name=f"{model}_CV{0 if pc==1 else '02'}_L{suffix}_{variant}"
                assert name not in jobs
                late[name]=weight
                jobs[name]=(variant,0.)
                pair.append(name)
            pairs[pc].append(pair)
assert len(jobs)==24

