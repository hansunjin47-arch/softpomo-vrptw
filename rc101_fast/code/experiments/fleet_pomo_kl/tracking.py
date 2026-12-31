"""Episode-scoped decision audit. Only selected rollout rows leave the device."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None


def parquet(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    if pa is None:
        import gzip, json
        with gzip.open(tmp, 'wt', encoding='utf8') as stream:
            for row in rows:
                stream.write(json.dumps(row,allow_nan=False)+'\n')
        tmp.replace(path.with_suffix('.jsonl.gz'))
        return
    table = pa.Table.from_pylist(rows)
    # Persist stable primitive types even in shards with all-null ETA/loss fields.
    floats = {'eta_nominal','slack_nominal','confidence','priority','advantage','pg_contribution','kl_sum','kl_coef','weighted_kl'}
    schema = pa.schema([(f.name, pa.float64() if f.name in floats else f.type) for f in table.schema])
    pq.write_table(table.cast(schema), tmp, compression='zstd')
    tmp.replace(path)


class DecisionTrace:
    def __init__(self, root, model, seed, epoch, scenario, rollouts, selected=(0,), branch='main', groups=None):
        self.root = Path(root)/model/f'epoch_{epoch:04}'/scenario/branch
        self.context = dict(model=model,seed=seed,epoch=epoch,scenario_id=scenario,branch=branch)
        self.rollouts = rollouts
        self.selected = tuple(selected)
        self.groups = groups
        self.rows = defaultdict(list)
        self.visits = defaultdict(int)
        self.commit = {}

    def key(self, row):
        return dict(self.context,batch_copy_id=row//self.rollouts,rollout_id=row%self.rollouts)

    def attach(self, env, public):
        if not self.selected or min(self.selected)<0 or max(self.selected)>=env.count:
            raise ValueError('Invalid tracked rollout row')
        self.indices = torch.tensor(self.selected,device=env.device)
        self.public = public
        self.distance,self.demand,self.opens,self.closes = [v.detach().cpu().numpy() for v in
                    (env.base,env.demand,env.open,env.close)]
        self.capacity = float(env.inst['vehicle_capacity'])
        self.membership = np.full(env.n+1,-1)
        for i,g in enumerate(self.groups or []):
            self.membership[g]=i
        if hasattr(env,'guidance'):
            self.membership=env.guidance.membership.cpu().numpy()
        self.anchors={}
        env.decision_trace=self

    def logits(self, x):
        self.raw=x.detach().index_select(0,self.indices)

    @torch.no_grad()
    def decision(self, env, frame, probs, action, step, guided, alpha=0., beta=5.):
        take=lambda x:x.index_select(0,self.indices).detach().cpu().numpy()
        logits=self.raw.float().cpu().numpy()
        raw_probs=self.raw_probs.cpu().numpy()
        guided_probs=self.guided_probs.cpu().numpy()
        mask,p,act,done,dispatch,clock,k,vehicles,nodes,loads,prebook=map(take,(
            frame['mask'],probs,action,env.done,env.dispatch_open,env.time,env.k,frame['vehicles'],
            frame['node'],frame['load'],frame['prebook']))
        physical,target,status=map(take,(env.node,env.target,env.status))
        g=getattr(env,'guidance',None)
        if g is not None:
            scores=[g.initial.sum(0).cpu().numpy()]+[ss.sum(0).cpu().numpy() for _,_,ss in g.updates]
            active=[take(target & (env.time>=tick)) for tick,target,_ in g.updates]
            heads=take(g.new_head_slots)
        priorities=None
        if g is not None and g.priority is not None:
            priorities=[g.priority.cpu().numpy()]+[z.cpu().numpy() for _,_,z in g.priority_updates]
        applied=self.bias.cpu().numpy() if guided else None
        for j,r in enumerate(self.selected):
            if done[j]:continue
            key=dict(self.key(r),decision_id=step)
            now=float(clock[j]); is_dispatch=bool(dispatch[j])
            public=[e for e in self.public if e['revealed_at_min']<=now]
            affected={n for e in public for n in e['affected_nodes']}
            slots=np.flatnonzero(mask[j])
            new=slots<env.n
            pair=np.maximum(slots-env.n,0)
            q=pair//(env.n+1)
            dest=np.where(new,slots+1,pair%(env.n+1))
            vs=np.where(new,k[j],vehicles[j,q])
            origin=np.where(new,0,nodes[j,q])
            group=np.array([self.anchors.get((r,int(v)),-1) for v in vs])
            version=max([0]+[i+1 for i,ok in enumerate(active) if ok[j]]) if g is not None else 0
            conf=scores[version][dest] if g is not None else np.zeros(len(dest))
            bias=np.zeros(len(dest))
            if guided:bias=applied[j,slots].astype(float)
            raw=logits[j,slots].astype(float)
            guided_logits=raw+bias
            raw_p,guided_p=raw_probs[j,slots],guided_probs[j,slots]
            chosen=int(act[j]); ix=int(np.searchsorted(slots,chosen))
            actual_v=int(vs[ix]); actual_n=int(dest[ix])
            def candidate(idx):
                return ('NEW' if new[idx] else 'EXISTING')+f'/{vs[idx]+1}/{dest[idx]}'
            pre=int(raw_p.argmax()); post=int(guided_p.argmax())
            self.rows['decisions'].append(dict(key,phase='dispatch' if is_dispatch else 'routing',clock=now,
                vehicle=int(actual_v+1),last_node=int(physical[j,actual_v]),target_node=int(target[j,actual_v]),
                vehicle_status=int(status[j,actual_v]),stop_index=self.visits[r,actual_v]+1,origin=int(origin[ix]),
                residual_capacity=float((1 if new[ix] else loads[j,q[ix]])*self.capacity),anchor=int(group[ix]),
                event='|'.join(e['event_type'] for e in public) or 'NONE_PUBLIC',confidence_version=version,
                feasible_count=len(slots),raw_top1=candidate(pre),guided_top1=candidate(post),
                selected=candidate(ix),selected_slot=chosen,raw_slot=int(slots[pre]),guided_slot=int(slots[post]),
                guided_rank_before=1+int(sum(raw>raw[post])),log_probability=float(np.log(p[j,chosen]))))
            for h,slot in enumerate(slots):
                n=int(dest[h]); o=int(origin[h]); dist=float(self.distance[o,n])
                eta=None if not new[h] and prebook[j,q[h]] else now+dist
                self.rows['candidates'].append(dict(key,slot=int(slot),action=candidate(h),vehicle=int(vs[h])+1,
                    customer=n,customer_group=int(self.membership[n]),origin=o,anchor=int(group[h]),
                    demand=float(self.demand[n])*self.capacity,tw_open=float(self.opens[n]),tw_close=float(self.closes[n]),
                    distance=dist,eta_nominal=eta,slack_nominal=None if eta is None else float(self.closes[n])-eta,
                    affected_public=n in affected,confidence=float(conf[h]) if guided else None,priority=float(priorities[version][n]) if priorities is not None else None,bias=float(bias[h]),
                    raw_logit=float(raw[h]),guided_logit=float(guided_logits[h]),raw_probability=float(raw_p[h]),
                    guided_probability=float(guided_p[h]),sampling_probability=float(p[j,slot])))
            self.visits[r,actual_v]+=1
            self.commit[r,actual_v,actual_n]=(step,self.visits[r,actual_v])
            if new[ix]:self.anchors[r,actual_v]=int(self.membership[actual_n])

    def departure(self, env, rows, vehicles, dest, event_multipliers):
        keep=torch.isin(rows,self.indices)
        ri,vi,n=rows[keep],vehicles[keep],dest[keep]
        origin = env.node[ri,vi]
        nominal = env.base[origin,n]
        factor = torch.ones_like(nominal) if env._arc_factors is None else env._arc_factors[origin,n]
        records=torch.stack([ri,vi,n,origin,env.departure[ri,vi],env.arrival[ri,vi],
                             env.arc[ri,vi],nominal,factor,event_multipliers[keep]],1).detach().cpu().tolist()
        for r,v,n,o,start,arrival,travel,nominal,factor,event_multiplier in records:
            r,v,n=int(r),int(v),int(n)
            step,index=self.commit[r,v,n]
            self.rows['routes'].append(dict(self.key(r),decision_id=step,vehicle=v+1,stop_index=index,
                origin=int(o),customer=n,departure=start,arrival=arrival,service_start=max(arrival,float(self.opens[n])),
                base_travel_time=nominal,stochastic_factor=factor,realized_travel_time=travel,
                event_multiplier=event_multiplier,stochastic_seed=env.stochastic_seed,
                travel_time_cv=env.travel_time_cv,travel_time=travel,lateness=max(0.,arrival-float(self.closes[n]))))

    def finish(self, env, advantage=None, log_prob=None, kl=None, coef=0.):
        metrics=env.metrics()
        for r in self.selected:
            def value(x):return float(x.detach().reshape(-1)[r]) if x is not None else None
            adv=value(advantage); k=value(kl)
            self.rows['rollouts'].append(dict(self.key(r),**{name:value(metrics[name]) for name in
                ('reward','vehicles','travel_time','total_late','unserved')},advantage=adv,
                pg_contribution=None if adv is None else -adv*value(log_prob),kl_sum=k,
                kl_coef=float(coef) if k is not None else None,weighted_kl=None if k is None else coef*k))
        for name,rows in self.rows.items():parquet(self.root/(name+'.parquet'),rows)
        del env.decision_trace
