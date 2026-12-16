"""Replay family-specific Train80 LKH plans under the matched IID CV intervention."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

from stochastic_arc_times import ArcRealization, scenario_seed
from vrptw_env import load_solomon, _solution_stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'clustering_routing'))
import R_lkh as lkh

HERE = Path(__file__).resolve().parent
OUT = HERE/'runs/lkh_cv02'
RUNS = HERE/'runs'


def read(p):
    return json.loads(p.read_bytes())


def plan_matrix(data, rows, xy):
    base = np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
    mats = []
    for r in rows:
        path = data/(r['name']+'.txt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        inst = load_solomon(str(path))
        factor = np.ones_like(base)
        for ev in inst['preset_events']:
            hit=np.isin(np.arange(len(xy)),ev['nodes'])
            factor=np.maximum(factor,np.where(hit[:,None]|hit[None,:],ev['multiplier'],1.))
        mats.append(base*factor)
    return np.rint(np.mean(mats,axis=0)).astype(int).tolist()


def run(family):
    run_dir=RUNS/family
    if not (run_dir/'travel/manifest.json').exists():
        from run_cr import prepare
        prepare(run_dir,family)
    data=run_dir/'dataset/data'
    split=read(run_dir/'dataset/split.json')
    assert len(split['train'])==len(split['test'])==80
    raw=lkh.load_solomon(str(ROOT.parent/'data/Solomon'/(family+'.txt')))
    matrix=plan_matrix(data,split['train'],np.array(raw['coords'],float))
    out=OUT/family
    out.mkdir(exist_ok=True,parents=True)
    plan=dict(train=split['train'],matrix=matrix,time_limit=180,max_trials=10000,runs=1)
    if (HERE/'lkh_plans'/family/'solver.json').exists():
        assert read(HERE/'lkh_plans'/family/'planning.json')==plan
        solver=read(HERE/'lkh_plans'/family/'solver.json')
    else:
        (out/'planning.json').write_text(json.dumps(plan))
        solver=lkh._solve_once(raw,matrix,180,None,None,1,10000)
        (out/'solver.json').write_text(json.dumps(solver))
    print(family,solver['status'],flush=True)
    routes=[[0,*[n for n in r if n],0] for r in solver['routes'] if any(r)]
    assert sorted(n for r in routes for n in r if n)==list(range(1,101))
    assert len(routes)<=raw['vehicle_limit'] and all(sum(raw['demands'][n] for n in r)<=raw['vehicle_capacity'] for r in routes)
    denom={'r101':1650.80,'c101':828.94,'rc101':1696.95}[family]
    manifest={r['name']:r for r in read(run_dir/'travel/manifest.json')['scenarios']}
    results=[]
    for r in split['test']:
        name=r['name']
        path=data/(name+'.txt')
        meta=manifest[name]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['scenario_sha256']==r['sha256']
        inst=load_solomon(str(path))
        draw=ArcRealization.load(run_dir/'travel'/meta['matrix'])
        assert draw.cv==.2 and draw.seed==scenario_seed(2026121601,'test',name)
        for cv,noise in [(0,None),(.2,draw)]:
            stats=_solution_stats(inst,routes,travel_realization=noise)
            assert stats['n_served']==100
            tt,late=stats['total_travel_time'],stats['total_late']
            results.append(dict(name=name,kind=r['kind'],cv=cv,vehicles=len(routes),travel_time=tt,total_late=late,
                                depot_late=sum(v['ret_late'] for v in stats['per_vehicle']),unserved=0,
                                cost=(100*len(routes)+tt+5*late)/denom))
    df=pd.DataFrame(results)
    df.to_json(out/'results.json',orient='records',indent=2,double_precision=14)
    rows=[]
    for k in ['all','BASE','RAIN','ACCIDENT']:
        g=df if k=='all' else df[df.kind==k]
        for metric in ['vehicles','travel_time','total_late','depot_late','cost','unserved']:
            pair=g.pivot(index='name',columns='cv',values=metric)
            vals=[pair[0],pair[.2],pair[.2]-pair[0]]
            row=dict(family=family,kind=k,n=len(pair),metric=metric)
            for col,v in zip(['baseline','stochastic','delta'],vals):
                row[col]=v.mean()
                row[col+'_ci']=t.ppf(.975,len(pair)-1)*v.sem()
            rows.append(row)
    return rows


if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        df=pd.DataFrame([r for family_rows in pool.map(run,['c101','r101','rc101']) for r in family_rows])
    df.to_json(OUT/'summary.json',orient='records',indent=2)
    print(df[(df.kind=='all')|(df.metric=='total_late')].round(4).to_string(index=False))
