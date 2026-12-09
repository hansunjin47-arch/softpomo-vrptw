"""RC101 Train40 + Library40, matched-budget training and causal Test80."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import torch
from experiments.ontology_rag import run
from .retrieval import history, preview

PACKAGE = Path(__file__).resolve().parent
OUT = run.ROOT / 'result/subgraph_rag_train40_lib40_s46'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('check', 'train', 'test'))
    parser.add_argument('--allow-paid', action='store_true')
    args = parser.parse_args()
    inputs = OUT / 'input'
    with ZipFile(PACKAGE/'inputs40.zip') as bundle:
        bundle.extractall(inputs)
    dataset = inputs/'dataset'
    split = run.read(dataset/'split.json')
    original, _, template = run.inputs()
    library = run.read(inputs/'library40.json')
    cases = {c['name']: c for c in library['cases']}
    assert len(cases)==len(library['cases'])==len(split['train'])==40
    assert cases.keys()=={r['name'] for r in split['train']}
    assert split['test']==original['test'] and len({r['name'] for r in split['train']+split['test']})==120
    assert Counter(r['kind'] for r in split['train'])=={'RAIN':20,'ACCIDENT':20}
    for row in split['train']+split['test']:
        name=row['name']
        assert hashlib.sha256((dataset/'data'/(name+'.txt')).read_bytes()).hexdigest()==row['sha256']
        if name in cases:
            case=cases[name]
            assert case['event']==run.read(dataset/'data'/(name+'.observations.json'))
            assert case['provenance']['checkpoint_sha256']==library['checkpoint_sha256']
            assert set(case['solutions'])=={'Pure RL'}
    graph=history(library)
    def request(arm,lib,tmpl,target,events,*,stage,clock,fleet=None):
        if len(events)>1 or (stage=='refresh')!=(fleet is not None):
            raise ValueError('Unexpected event or snapshot')
        report,*_=preview(lib,graph,{'name':target},events[0] if events else None,tmpl,stage,clock,fleet)
        req=report['prompt']
        context=json.loads(req['messages'][1]['content'])
        assert all(e['scenario']!=target for e in context['retrieved_experiences'])
        return req
    run.request=request
    cache=OUT/'cache'
    client=run.OpenRouterClient(cache/'calls',allow_paid=args.allow_paid)
    settings=SimpleNamespace(arm='rag',operation='preview',checkpoint=OUT/'train/checkpoint.pt')
    if args.operation=='test':
        if not (OUT/'train/complete.json').is_file():
            parser.error('Train40 must complete before Test80')
        run.evaluate(settings,original,library,template,cache,client)
        return
    run.INPUT=inputs
    run.prepare(settings,split,library,template,cache,None)
    paths=sorted((cache/'requests').glob('*.json'))
    assert len(paths)==41
    hashes={hashlib.sha256(json.dumps(run.read(p),sort_keys=True,allow_nan=False).encode()).hexdigest() for p in paths}
    missing=sum(not (cache/'calls'/h/'response.json').is_file() for h in hashes)
    print(f'Train40, Library40, Test80; {len(hashes)} distinct training requests, {missing} cache misses; 500 epochs, 20000 updates.',flush=True)
    if args.operation=='check':
        return
    if not torch.cuda.is_available():
        parser.error('CUDA-enabled PyTorch required')
    if missing and not args.allow_paid:
        parser.error('Use --allow-paid for missing training confidence')
    settings.operation='train-cache'
    run.prepare(settings,split,library,template,cache,client)
    subprocess.run([sys.executable,'-u','-m','experiments.fleet_pomo_kl.train',
        '--train-dataset',str(dataset),'--cases','40','--epochs','500','--match-train20-budget',
        '--confidence-cache',str(cache),'--out',str(OUT/'train'),'--kl-coef','0.1',
        '--kl-anneal-epochs','1000','--batch','16','--rollouts','100'],cwd=run.ROOT,check=True)

if __name__=='__main__':
    main()
