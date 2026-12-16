"""C101/R101 runners for the matched RC101 CV=0.2 protocol."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from stochastic_arc_times import ArcRealization, scenario_seed
from vrptw_env import load_solomon
from experiments.concurrent_fleet_pair.io import write
from experiments.concurrent_fleet_v9_guided.prompts import parse_test_response
from experiments.concurrent_fleet_v9_guided.online import OpenRouterClient
from experiments.ontology_rag.prompts import request

HERE = Path(__file__).resolve().parent
MASTER = 2026121601
PUBLIC = dict(distribution='lognormal', mean=1., cv=.2, unit='multiplicative factor on nominal travel time',
              scope='one independent draw per directed arc per scenario, fixed during the scenario; event multiplier applies separately')


def read(path):
    return json.loads(path.read_bytes())


def prepare(root, family):
    dataset = root/'dataset'
    if not (dataset/'split.json').is_file():
        subprocess.run([sys.executable, str(HERE.parent/'analysis/generate_iid_weather.py'),
                        '--benchmark', family, '--out', str(dataset)], check=True)
    split = read(dataset/'split.json')
    travel = root/'travel'
    travel.mkdir(parents=True, exist_ok=True)
    rows = []
    for part in ('train', 'test'):
        for row in split[part]:
            name = row['name']
            inst = load_solomon(str(dataset/'data'/(name+'.txt')))
            xy = np.vstack([inst[k].numpy()*inst['max_coord'] for k in ('depot_xy','node_xy')])
            base = np.linalg.norm(xy[:, None]-xy[None, :], axis=-1)
            seed = scenario_seed(MASTER, part, name)
            relative = Path('private')/part/(name+'.npz')
            path = travel/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            draw = ArcRealization.generate(len(base), seed, .2)
            draw.save(path, base)
            rows.append(dict(name=name, split=part, kind=row['kind'], seed=seed, matrix=relative.as_posix(),
                             scenario_sha256=row['sha256']))
    assert len({r['seed'] for r in rows}) == len(rows) == 160
    np.save(travel/'base_travel_time.npy', base)
    write(travel/'manifest.json', dict(cv=.2, mean=1., master_seed=MASTER, scenarios=rows))
    print(f'{family}: prepared {len(rows)} scenarios, CV 0.2', flush=True)


def make_request(inputs, name, reports, stage, clock, fleet=None):
    groups = read(inputs/'groups.json')
    req = request('matched_raw', dict(fixed_instance=read(inputs/'fixed.json'), groups=groups),
                  read(inputs/'template.json'), name, reports, stage=stage, clock=clock, fleet=fleet)
    ctx = json.loads(req['messages'][1]['content'])
    denom = {'c101':828.94, 'r101':1650.80}[inputs.name]
    ctx['objective_weights']['unserved_customer'] = denom*read(inputs/'config.json')['environment']['unserved_penalty']/100
    ctx['base_travel_time_uncertainty'] = PUBLIC
    req['messages'][1]['content'] = json.dumps(ctx, separators=(',', ':'), allow_nan=False)
    return req


def cache(root, inputs, paid):
    split = read(root/'dataset/split.json')
    groups = read(inputs/'groups.json')
    client = OpenRouterClient(root/'calls', allow_paid=paid)
    def score(name, reports, acc=False):
        clock = reports[0]['revealed_at_min'] if acc else 0.
        req = make_request(inputs, name, reports, 'offline_disclosure' if acc else 'initial', clock)
        ids = json.loads(req['messages'][1]['content'])['selectable_customers']
        parsed = parse_test_response(client(req), groups, ids)
        return dict(confidence=[dict(cluster=k+1,customer=i,score=v) for k,g in parsed.items() for i,v in g.items()])
    base = score('BASE', [])
    dest = root/'cache'
    for row in split['train']:
        name, kind = row['name'], row['kind']
        initial, post, clock = base, None, 0.
        if kind != 'BASE':
            event = read(root/'dataset/data'/(name+'.observations.json'))
            if kind == 'RAIN':
                initial = score(name, [event])
            else:
                post, clock = score(name, [event], True), event['revealed_at_min']
        write(dest/'train_cache'/(name+'.json'), dict(initial=initial, post_disclosure=post, revealed_at_min=clock))
    for k,v in [('base_confidence',base),('groups',groups),('split',split)]:
        write(dest/(k+'.json'), v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('family', choices=['c101','r101'])
    p.add_argument('mode', choices=['prepare','cache','pure','raw','test'])
    p.add_argument('--allow-paid', action='store_true')
    p.add_argument('--condition', choices=list('ABCD'), default='D')
    p.add_argument('--forks', action='store_true')
    p.add_argument('--scenario')
    args = p.parse_args()
    inputs = HERE/'inputs'/args.family
    root = HERE/'runs'/args.family
    if args.mode == 'prepare':
        return prepare(root, args.family)
    if args.mode == 'cache':
        return cache(root, inputs, args.allow_paid)
    from experiments.concurrent_fleet_pair import env
    from experiments.fleet_pomo_kl import train
    env.TRAVEL = root/'travel'
    dataset = root/'dataset'
    if args.mode == 'test':
        from decision_test import evaluate
        return evaluate(root, inputs, args.condition, args.scenario, args.forks, args.allow_paid)
    cmd = ['train', '--family-config', str(inputs/'config.json'), '--train-dataset', str(dataset),
           '--out', str(root/args.mode), '--late','5','--cases','80','--epochs','250','--batch','16',
           '--rollouts','100','--match-train20-budget','--kl-anneal-epochs','1000','--snapshot-every','25','--trace-rows','0']
    for kind in ('BASE','RAIN','ACCIDENT'):
        row = next(r for r in read(dataset/'split.json')['train'] if r['kind']==kind)
        cmd.extend(['--trace-scenario', row['name']])
    cmd.extend(['--pure','--kl-coef','0','--trace-groups',str(inputs/'groups.json')] if args.mode=='pure'
               else ['--kl-coef','0.1','--confidence-cache',str(root/'cache')])
    sys.argv = cmd
    train.main()


if __name__ == '__main__':
    main()
