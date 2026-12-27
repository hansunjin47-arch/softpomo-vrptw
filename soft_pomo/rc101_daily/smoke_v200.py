"""Run full CPU episodes with synthetic responses outside all experiment caches."""
import json, tempfile
from pathlib import Path
import torch
import pyarrow.parquet as pq
import run_distance as r
from experiments.concurrent_fleet_pair.env import TensorFleetEnv
from stochastic_arc_times import training_draw

def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(46)
    r.configure(200,10)
    cfg=r.tr.read(r.CODE/'experiment_inputs/fleet_context/config_l5.json')
    for label,kind in [('Pure5','BASE'),('B5','RAIN'),('Raw5','ACCIDENT'),('B10','ACCIDENT')]:
        late=r.SPECS[label][0]
        params=r.tr.environment(cfg,200,late)
        inst,reports=r.tr.load(next(row for row in r.split['test'] if row['kind']==kind))
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path=Path(tmp)
            trace=r.DecisionTrace(path,label,46,250,inst['name'],1,groups=r.groups0)
            stages=[]
            def mock(q):
                ctx=json.loads(q['messages'][1]['content'])
                assert ctx['objective_weights']==dict(vehicle=200,travel_min=1,late_min=late,unserved_customer=8484.75)
                assert 'base_travel_time_uncertainty' not in ctx
                if ctx['stage']=='refresh':
                    assert 'vehicles' in ctx and ctx['clock_min']>=reports[0]['revealed_at_min']
                stages.append(ctx['stage'])
                return {'confidence':{str(n):.5 for n in ctx['selectable_customers']}}
            if label=='Pure5':
                net=r.tr.FleetContextPolicy(**cfg['model']).eval()
                m,_=r.tr.episode(net,TensorFleetEnv(inst,1,params,device='cpu'),(inst,reports),1,1,False,False,False,trace=trace)
            else:
                net=r.tr.FleetContextKimPolicy(**cfg['model']).eval()
                net.cross_group_alpha=0.
                net.gate=r.gate(label)
                m=r.evaluate_instance(net,inst,params,r.groups0,reports,template=r.inputs['template'],
                    client=mock,out=path,beta=5.,request_builder=r.builder(late),env_class=r.OnlineEnv,trace=trace)['metrics']
            assert abs(-m['reward']-(200*m['vehicles']+m['travel_time']+late*m['total_late'])/1696.95-5*m['unserved'])<1e-4
            def table(t):return pq.read_table(trace.root/(t+'.parquet'))
            c=table('candidates')
            assert {'confidence','bias','raw_logit','guided_logit','raw_probability','guided_probability'}<=set(c.column_names)
            assert 'lateness' in table('routes').column_names
            assert abs(table('rollouts')['cost_vehicle'][0].as_py()-200*m['vehicles']/1696.95)<1e-5
            if kind=='ACCIDENT': assert 'refresh' in stages
            print(label,kind,stages,table('decisions').num_rows,'decisions OK')
if __name__=='__main__': smoke()
