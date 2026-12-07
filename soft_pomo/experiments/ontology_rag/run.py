"""Prepare matched Train20 confidence caches or evaluate frozen POMO actors on Test80."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from experiments.concurrent_fleet_v3 import run as data
from experiments.concurrent_fleet_pair.io import write
from experiments.concurrent_fleet_pair_kim.run import OnlineEnv
from experiments.concurrent_fleet_pair_kim.fleet_context import FleetContextKimPolicy
from experiments.concurrent_fleet_guided.prompts import observed_state
from experiments.concurrent_fleet_v9_guided.online import evaluate_instance, OpenRouterClient
from experiments.concurrent_fleet_v9_guided.prompts import parse_test_response
from experiments.concurrent_fleet_bias_guided.support import load, read
from .prompts import ARMS, LIBRARY, request

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT/'experiment_inputs/new_head/rc101'


def inputs():
    split = read(INPUT/'dataset/split.json')
    library = read(LIBRARY)
    names = [r['name'] for r in split['train']]
    assert len(set(names)) == len(library['cases']) == 20
    assert set(names) == {c['name'] for c in library['cases']}
    assert not set(names).intersection(r['name'] for r in split['test'])
    assert library['groups'] == read(ROOT/'experiment_inputs/fleet_context/b_guided_l5/groups.json')
    return split, library, read(INPUT/'request_template.json')


def prepare(args, split, library, template, dest, client):
    groups = library['groups']
    def score(name, stage, event, clock):
        req = request(args.arm,library,template,name,event,stage=stage,clock=clock)
        write(dest/'requests'/f'{name}_{stage}.json',req)
        if args.operation=='preview':
            return
        ids = json.loads(req['messages'][1]['content'])['selectable_customers']
        parsed = parse_test_response(client(req),groups,ids)
        return dict(confidence=[dict(cluster=k+1,customer=i,score=v)
                                for k,scores in parsed.items() for i,v in scores.items()])
    base = score('BASE','initial',[],0.)
    for row in split['train']:
        name=row['name']
        event=read(INPUT/'dataset/data'/(name+'.observations.json'))
        clock=event['revealed_at_min']
        acc=event['event_type']=='ACCIDENT'
        scores=score(name,'offline_disclosure' if acc else 'initial',[event],clock)
        if args.operation=='train-cache':
            write(dest/'train_cache'/(name+'.json'),dict(initial=base if acc else scores,
                  post_disclosure=scores if acc else None,revealed_at_min=clock))
    if args.operation=='train-cache':
        write(dest/'groups.json',groups)
        write(dest/'split.json',split)
        write(dest/'base_confidence.json',base)


def evaluate(args, split, library, template, dest, client):
    data.SOURCE=INPUT/'dataset'
    cfg=read(ROOT/'experiment_inputs/fleet_context/config_l5.json')
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    protocol=ckpt['protocol']
    assert protocol['objective']==[100,1,5] and protocol['beta']==5 and ckpt['state']['epoch']==(20000 // protocol['cases'] if protocol.get('match_train20_budget') else 1000)
    model=FleetContextKimPolicy(**cfg['model']).cuda().eval()
    model.load_state_dict(ckpt['model'])
    fingerprint=hashlib.sha256(args.checkpoint.read_bytes())
    for path in (LIBRARY, Path(__file__), Path(__file__).with_name("prompts.py"),
                 Path(__file__).with_name("retrieval.py"), INPUT/'request_template.json', INPUT/'dataset/split.json'):
        fingerprint.update(path.read_bytes())
    out=dest/'test80'/fingerprint.hexdigest()[:12]
    def builder(inst,params,groups,reports,*,env=None,**kwargs):
        fleet=observed_state(env) if env is not None else None
        return request(args.arm,library,template,inst['name'],reports,
                       stage='initial' if fleet is None else 'refresh',
                       clock=0. if fleet is None else fleet['clock_min'],fleet=fleet)
    rows=[]
    for row in split['test']:
        name=row['name']
        folder=out/'instances'/name
        if not (folder/'result.json').exists():
            inst,reports=load(row)
            evaluate_instance(model,inst,cfg['environment'],library['groups'],reports,
                              template=template,client=client,out=folder,beta=5.,
                              request_builder=builder,env_class=OnlineEnv)
        rows.append(dict(name=name,**read(folder/'result.json')['metrics']))
    assert len({r['name'] for r in rows})==80
    write(out/'results.json',rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('preview','train-cache','test'))
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--out',type=Path,default=Path('result/ontology_rag_rl_history'))
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--allow-paid',action='store_true')
    args=parser.parse_args()
    if args.operation=='test' and not args.checkpoint:
        parser.error('test requires --checkpoint')
    split,library,template=inputs()
    dest=args.out/args.arm
    client=OpenRouterClient(dest/'calls',allow_paid=args.allow_paid)
    if args.operation=='test':
        evaluate(args,split,library,template,dest,client)
    else:
        prepare(args,split,library,template,dest,client)
    print(args.operation,args.arm,dest)


if __name__=='__main__':
    main()
