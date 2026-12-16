"""Compare actor snapshots on the same observable states from fixed Train80 greedy routes."""
import argparse
from pathlib import Path
import torch
from run_cr import HERE, read
from experiments.concurrent_fleet_pair import env as pair_env
from experiments.fleet_pomo_kl import train as tr
from experiments.fleet_pomo_kl.tracking import parquet

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('family', choices=['c101','r101'])
    parser.add_argument('--scenario',action='append',required=True)
    parser.add_argument('--checkpoint',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    root=HERE/'runs'/a.family
    pair_env.TRAVEL=root/'travel'
    _,source,_,cfg,Env=tr.setup(5,portable=True,confidence_cache=root/'cache',dataset=root/'dataset',config_override=HERE/'inputs'/a.family/'config.json')
    tr.data_module.SOURCE=source
    def actor(path):
        model=tr.FleetContextKimPolicy(**cfg['model']).cuda().eval()
        ck=torch.load(path,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model'])
        return model,ck.get('epoch',ck.get('state',{}).get('epoch'))
    teacher,_=actor(root/'raw/checkpoint.pt')
    panel=[(str(p),*actor(p)) for p in a.checkpoint]
    samples=[]
    rows={r['name']:r for r in read(source/'split.json')['train']}
    for name in a.scenario:
        inst,events=tr.load(rows[name])
        env=Env(inst,1,cfg['environment'],device='cuda')
        enc=teacher.encode_events(inst,events)
        policies=[(p,model,epoch,model.encode_events(inst,events)) for p,model,epoch in panel]
        for step in range(1,601):
            if env.done.all():break
            f=env.frame()
            with torch.autocast('cuda'):
                action=teacher.probabilities(f,*enc,env).argmax(1)
                teacher.new_head_beta=env.guidance.beta=0.
                teacher_raw=teacher.probabilities(f,*enc,env).argmax(1)
                teacher.new_head_beta=env.guidance.beta=5.
                for path,model,epoch,e in policies:
                    model.new_head_beta=env.guidance.beta=0.
                    raw_probs=model.probabilities(f,*e,env)
                    raw=raw_probs.argmax(1).item()
                    # The same two reference actions are compared across all checkpoints.
                    gap=(raw_probs[0,action.item()].log()-raw_probs[0,teacher_raw.item()].log()).item()
                    model.new_head_beta=env.guidance.beta=5.
                    guided=model.probabilities(f,*e,env).argmax(1).item()
                    samples.append(dict(checkpoint=path,epoch=epoch,scenario_id=name,decision_id=step,
                        phase='dispatch' if env.dispatch_open.item() else 'routing',clock=env.time.item(),
                        raw_slot=raw,guided_slot=guided,reference_raw_slot=teacher_raw.item(),
                        reference_raw_logit_gap=gap,reference_slot=action.item(),feasible=int(f['mask'].sum())))
            env.step(action,validate=True)
        if not env.done.all():raise RuntimeError('incomplete reference trajectory')
    parquet(a.out,samples)
if __name__=='__main__':main()
