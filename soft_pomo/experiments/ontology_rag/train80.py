"""Train the budget-matched RC101 Train80 RAG model and evaluate legacy Test80."""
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
from . import run


def key(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Offline data, budget and cache check')
    parser.add_argument('--allow-paid', action='store_true', help='Enable GPT-5.4 for exact cache misses')
    args = parser.parse_args()
    dest = run.ROOT / 'result/ontology_rag_train80_lib20_s46'
    inputs = dest / 'input'
    with ZipFile(Path(__file__).with_name('train80_inputs.zip')) as bundle:
        bundle.extractall(inputs)
    original, library, template = run.inputs()
    split = run.read(inputs / 'dataset/split.json')
    assert split['test'] == original['test'] and all(row in split['train'] for row in original['train'])
    assert Counter(r['kind'] for r in split['train']) == {'RAIN': 40, 'ACCIDENT': 40}
    assert len({r['name'] for r in split['train'] + split['test']}) == 160
    for row in split['train'] + split['test']:
        file = inputs / 'dataset/data' / (row['name'] + '.txt')
        assert hashlib.sha256(file.read_bytes()).hexdigest() == row['sha256']
    cache = dest / 'cache'
    client = run.OpenRouterClient(cache / 'calls', allow_paid=args.allow_paid)

    def score(payload):
        saved = inputs / 'responses' / (key(payload) + '.json')
        return run.read(saved) if saved.exists() else client(payload)

    original_input = run.INPUT
    run.INPUT = inputs
    settings = SimpleNamespace(arm='rag', operation='preview')
    run.prepare(settings, split, library, template, cache, None)
    requests = {key(run.read(path)) for path in (cache / 'requests').glob('*.json')}
    missing = sum(not (inputs/'responses'/(k+'.json')).exists() and
                  not (cache/'calls'/k/'response.json').exists() for k in requests)
    print(f'Train80, Library20, Test80. {len(requests)} unique training requests, {missing} missing. '
          '250 epochs, 20000 update attempts, 32000000 rollouts.', flush=True)
    if args.check:
        return
    if not torch.cuda.is_available():
        parser.error('CUDA-enabled PyTorch and an NVIDIA GPU are required')
    if missing and not args.allow_paid:
        parser.error('Missing training responses. Enable --allow-paid to generate them.')
    settings.operation = 'train-cache'
    run.prepare(settings, split, library, template, cache, score)
    run.INPUT = original_input
    output = dest / 'train'
    subprocess.run([sys.executable, '-u', '-m', 'experiments.fleet_pomo_kl.train',
                    '--train-dataset', str(inputs/'dataset'), '--cases', '80', '--epochs', '250',
                    '--match-train20-budget', '--confidence-cache', str(cache), '--out', str(output),
                    '--kl-coef', '0.1', '--kl-anneal-epochs', '1000', '--batch', '16',
                    '--rollouts', '100'], cwd=run.ROOT, check=True)
    settings.checkpoint = output / 'checkpoint.pt'
    run.evaluate(settings, original, library, template, cache, score)


if __name__ == '__main__':
    main()
