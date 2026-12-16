"""Compare completed RC101 IID l5 branches. Positive cost deltas mean guidance cost more."""
from pathlib import Path
import argparse
import pandas as pd


def summarize(root):
    import json
    settings=root.parent/"experiment.json"
    late=json.loads(settings.read_bytes())["objective"][2] if settings.exists() else 5
    changes, customers, vehicles, phases = [], [], [], []
    for folder in sorted(root.glob('D/epoch_*/*/main')):
        d = pd.read_parquet(folder/'decisions.parquet')
        name = folder.parent.name
        event = name.split('_')[1]
        main = pd.read_parquet(folder/'routes.parquet')
        path = folder/'interventions.parquet'
        outcomes = pd.read_parquet(path).set_index('decision_id') if path.exists() else None
        for phase, group in d.groupby('phase'):
            phases.append(dict(event=event, phase=phase, scenario=name,
                               choices=int((group.feasible_count>1).sum())))
        for row in d[d.raw_slot!=d.guided_slot].itertuples():
            step = row.decision_id
            key = dict(event=event,scenario=name,phase=row.phase,decision_id=step)
            out = outcomes.loc[step] if outcomes is not None and step in outcomes.index else None
            status = 'unattempted' if out is None else out.status
            record = dict(key,status=status)
            changes.append(record)
            if status!='complete': continue
            for metric in ('vehicles','travel_time','total_late','unserved'):
                record[metric] = -out['raw_minus_guided_'+metric]
            record.update(cost_vehicle=100*record['vehicles'],cost_travel=record['travel_time'],
                          cost_late=late*record['total_late'],normalized_cost=out.raw_minus_guided_reward)
            alt = pd.read_parquet(folder.parent/f'raw_at_{step}'/'routes.parquet')
            for v in sorted(set(main.vehicle)|set(alt.vehicle)):
                def suffix(frame):
                    stops=frame[(frame.vehicle==v)&(frame.decision_id>=step)].sort_values('stop_index')
                    return stops.customer.tolist()
                guided, raw = suffix(main),suffix(alt)
                if guided!=raw: vehicles.append(dict(key,vehicle=v,guided_suffix=guided,raw_suffix=raw))
            cols=['customer','vehicle','stop_index','lateness']
            m=main.loc[main.customer>0,cols].merge(alt.loc[alt.customer>0,cols],on='customer',
                    how='outer',suffixes=('_guided','_raw'),validate='one_to_one')
            m['late_delta']=m.lateness_guided.fillna(0)-m.lateness_raw.fillna(0)
            record['customer_late_delta']=m.late_delta.sum()
            record['depot_late_delta']=main.loc[main.customer==0,'lateness'].sum()-alt.loc[alt.customer==0,'lateness'].sum()
            if abs(record['customer_late_delta']+record['depot_late_delta']-record['total_late'])>.01: raise ValueError((name,step,'lateness mismatch'))
            m['chosen_candidate']=m.customer.isin([int(a.split('/')[-1]) for a in (row.raw_top1,row.guided_top1)])
            customers.extend(m.assign(**key).to_dict('records'))
    if not phases: raise ValueError('No completed official D traces')
    dest=root/'branch_analysis'
    dest.mkdir(exist_ok=True)
    df=pd.DataFrame(changes)
    for name,rows in [('branches',changes),('customers',customers),('vehicle_routes',vehicles)]:
        pd.DataFrame(rows).to_parquet(dest/(name+'.parquet'),index=False)
    summary=[]
    for (event,phase),p in pd.DataFrame(phases).groupby(['event','phase']):
        g=df[(df.event==event)&(df.phase==phase)] if len(df) else df
        c=g[g.status=='complete'] if len(g) else g
        cost=c.get('normalized_cost',pd.Series(dtype=float))
        summary.append(dict(event=event,phase=phase,scenarios=p.scenario.nunique(),choices=p.choices.sum(),
            flips=len(g),change_rate=len(g)/p.choices.sum() if p.choices.sum() else None,
            completed=len(c),coverage=len(c)/len(g) if len(g) else None,
            missing_cache=int((g.status=='missing_cache').sum()) if len(g) else 0,unattempted=len(g)-len(c)-(int((g.status=='missing_cache').sum()) if len(g) else 0),
            beneficial_rate=(cost < -1e-5).mean(),mean_cost_improvement=-cost.mean(),
            worst_cost_increase=cost.max(),**{'mean_delta_'+k:c[k].mean() if len(c) else None for k in ('vehicles','travel_time','total_late','unserved')}))
    pd.DataFrame(summary).to_parquet(dest/'by_event_phase.parquet',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    summarize(p.parse_args().root)
