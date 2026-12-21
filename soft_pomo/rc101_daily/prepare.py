"""Generate private matrices and replay the unchanged RC101 Train80 LKH-3 plan."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from stochastic_arc_times import ArcRealization,scenario_seed
from vrptw_env import load_solomon,_solution_stats

def prepare():
    routes=[[0,*[n for n in route if n],0] for route in json.loads((ROOT/'routes.json').read_bytes()) if any(route)]
    assert sorted(n for route in routes for n in route if n)==list(range(1,101))
    data=ROOT/'dataset'
    split=json.loads((data/'split.json').read_bytes())
    travel=ROOT/'travel'
    rows,results=[],[]
    for part in ('train','test'):
        (travel/part).mkdir(exist_ok=True,parents=True)
        for row in split[part]:
            name=row['name']
            path=data/'data'/(name+'.txt')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
            inst=load_solomon(str(path))
            xy=np.vstack([inst[k].numpy()*inst['max_coord'] for k in ('depot_xy','node_xy')])
            base=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
            seed=scenario_seed(2026121601,part,name)
            draw=ArcRealization.generate(len(base),seed,.2)
            rel=part+'/'+name+'.npz'
            draw.save(travel/rel,base)
            draw=ArcRealization.load(travel/rel)
            f=draw.factors[0,1]
            assert (draw.factors[~np.eye(len(base),dtype=bool)]==f).all()
            assert (draw.factors.diagonal()==1).all()
            rows.append(dict(name=name,split=part,seed=seed,factor=float(f),matrix=rel,scenario_sha256=row['sha256']))
            if part=='test':
                stats=_solution_stats(inst,routes,travel_realization=draw)
                assert stats['n_served']==100
                tt,late=map(float,(stats['total_travel_time'],stats['total_late']))
                results.append(dict(name=name,kind=row['kind'],vehicles=len(routes),travel_time=tt,total_late=late,
                                    unserved=0,cost=(100*len(routes)+tt+5*late)/1696.95))
        a=np.array([r['factor'] for r in rows if r['split']==part])
        print(part,len(a),'mean, CV, min, max',a.mean(),a.std()/a.mean(),a.min(),a.max())
    assert len({r['seed'] for r in rows})==len({r['name'] for r in rows})==160
    (travel/'manifest.json').write_text(json.dumps(dict(scope='daily-v1',cv=.2,scenarios=rows),indent=2))
    (travel/'lkh3.json').write_text(json.dumps(results,indent=2))
    print('LKH-3', {k:np.mean([r[k] for r in results]).item() for k in ('cost','vehicles','travel_time','total_late')})
if __name__=='__main__':
    prepare()
