"""Reproduce the RC101 mixed-weather dataset used in the Train80 experiments."""
import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from enrich_rc101_observations import enrich
from generate_rc101_event_pilot import main as generate_events, sha


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    # Reproduce the bytes of the original Windows experiment on all platforms.
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    path.write_bytes(text.replace('\n', '\r\n').encode('utf-8'))


def generate(out, benchmark, train_size, test_size, train_seed, test_seed, event_seed):
    kinds = ['BASE', 'RAIN', 'ACCIDENT']
    seeds = {'train': train_seed, 'test': test_seed}
    draws = {split: np.random.default_rng(seeds[split]).choice(kinds, size).tolist()
             for split, size in [('train', train_size), ('test', test_size)]}
    counts = Counter(draws['train'] + draws['test'])
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        raw, enriched = tmp/'events', tmp/'enriched'
        generate_events(benchmark=benchmark, output=raw, seed=event_seed, case_prefix='IID',
                        diagnostics=False, kind_counts={k: counts[k] for k in kinds[1:]})
        cases = read(raw/'manifest.json')['cases']
        pools = {k: iter([c for c in cases if c['kind'] == k]) for k in kinds[1:]}
        rows = {}
        for split, types in draws.items():
            rows[split] = []
            for i, kind in enumerate(types, 1):
                if kind == 'BASE':
                    name = f'{benchmark.upper()}_BASE_{split.upper()}{i:03}'
                    digest = sha(raw/(benchmark.upper()+'_BASE.txt'))
                else:
                    case = next(pools[kind])
                    name, digest = case['name'], case['file_sha256']
                rows[split].append(dict(name=name, kind=kind, sha256=digest))

        write(tmp/'split.json', {s:[r for r in rr if r['kind']!='BASE'] for s,rr in rows.items()})
        # Routes only validate that enrichment preserves replay dynamics.
        write(raw/'base_reference.json', dict(routes=read(Path(__file__).with_name('iid_weather_replay_routes.json'))))
        enrich(raw, tmp/'split.json', enriched)
        output = tmp/'dataset'
        data = output/'data'
        data.mkdir(parents=True)
        base = (raw/(benchmark.upper()+'_BASE.txt')).read_text(encoding='utf-8').replace('\n','\r\n').encode('utf-8')
        for split_rows in rows.values():
            for row in split_rows:
                path = data/(row['name']+'.txt')
                if row['kind'] == 'BASE':
                    path.write_bytes(base)
                    observations = []
                else:
                    shutil.copyfile(enriched/path.name, path)
                    observations = read((enriched/path.name).with_suffix('.observations.json'))
                write(path.with_suffix('.observations.json'), observations)
                row['sha256'] = sha(path)
        split = dict(**rows, type_seeds=seeds, event_seed=event_seed,
                     counts={s:dict(Counter(v)) for s,v in draws.items()})
        write(output/'split.json', split)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(output, out)
        print(f'{out}: {split["counts"]}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--benchmark', choices=['rc101','c101','r101'], default='rc101')
    p.add_argument('--train-size', type=int, default=80)
    p.add_argument('--test-size', type=int, default=80)
    p.add_argument('--train-seed', type=int, default=20261214)
    p.add_argument('--test-seed', type=int, default=20261215)
    p.add_argument('--event-seed', type=int, default=20261216)
    args = p.parse_args()
    if min(args.train_size, args.test_size) < 1 or args.train_seed == args.test_seed:
        p.error('Use positive split sizes and distinct train and test type seeds.')
    generate(**vars(args))
