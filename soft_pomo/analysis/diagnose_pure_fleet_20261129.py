"""Diagnose the local Pure RL fleet-context run (no LLM): greedy Train20 + Test80.

For every instance runs three greedy variants with the trained policy:
  full     : true events, public (causally revealed) event info   <- the real evaluation
  blind    : true events, public info removed  (does the policy use event inputs?)
  nominal  : no true events, no public info     (event-free reference route)
and records routes, per-customer arrival/lateness, and per-decision max probability.

Usage (from soft_pomo):
  python -m analysis.diagnose_pure_fleet_20261129 result/pure_l5_b16_s46_20261128 result/pure_l5_b16_s46_20261128/diagnosis
"""
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import torch

from analysis.train_kim_fleet_context_20261124 import setup
from experiments.concurrent_fleet_v3 import run as data_module
from experiments.concurrent_fleet_bias_guided.support import load, read
from experiments.concurrent_fleet_pair.env import TensorFleetEnv
from experiments.concurrent_fleet_pair.fleet_context import FleetContextPolicy


@torch.no_grad()
def rollout(net, inst, public, params):
    env = TensorFleetEnv(inst, 1, params, device='cuda')
    arrivals = {}
    original = env._process

    def process():
        arrived = (env.status == 1) & (env.arrival <= env.time[:, None]) & (env.target > 0)
        for v in arrived[0].nonzero().flatten().tolist():
            node = int(env.target[0, v])
            arrivals.setdefault(node, float(env.arrival[0, v]))
        original()
    env._process = process
    starts, enc = net.encode_events(inst, public)
    routes, confidence = {}, []
    with torch.autocast('cuda'):
        while not bool(env.done.all()):
            frame = env.frame()
            probs = net.probabilities(frame, starts, enc, env)
            action = probs.argmax(1)
            confidence.append(float(probs.max()))
            new, vehicle, dest = env.decode_action(action, frame)
            routes.setdefault(int(vehicle), []).append(int(dest))
            env.step(action, validate=True)
    m = env.metrics()
    close = env.close.cpu()
    late = {n: t-float(close[n]) for n, t in arrivals.items() if t > float(close[n])+1e-4}
    routes = sorted(tuple(r[:-1] if r and r[-1] == 0 else r) for r in routes.values())
    return dict(reward=float(m['reward']), vehicles=int(m['vehicles']), travel_time=float(m['travel_time']),
                total_late=float(m['total_late']), late_stops=int(m['late_count']), unserved=int(m['unserved']),
                late_customers={str(k): round(v, 3) for k, v in sorted(late.items())},
                routes=[list(r) for r in routes], min_confidence=min(confidence),
                mean_confidence=sum(confidence)/len(confidence),
                low_confidence_decisions=sum(c < .9 for c in confidence), decisions=len(confidence))


def edges(routes):
    out = set()
    for r in routes:
        path = [0, *r, 0]
        out |= set(zip(path, path[1:]))
    return out


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    _, source, _, cfg, _ = setup(5, portable=True)
    data_module.SOURCE = source
    params = cfg['environment']
    net = FleetContextPolicy(**cfg['model']).cuda().eval()
    net.load_state_dict(torch.load(run/'checkpoint.pt', map_location='cpu', weights_only=False)['model'])
    split = read(source/'split.json')
    rows = {}
    for part in ('train', 'test'):
        for row in split[part]:
            inst, public = load(row)
            nominal = copy.copy(inst)
            nominal['preset_events'] = []
            rows[row['name']] = dict(
                split=part, kind='RAIN' if '_RAIN_' in row['name'] else 'ACCIDENT',
                events=[dict(trigger=float(e['trigger_time']), duration=float(e['duration']),
                             multiplier=float(e['multiplier']), nodes=[int(x) for x in e['nodes']])
                        for e in inst['preset_events']],
                revealed=[float(e['revealed_at_min']) for e in public],
                full=rollout(net, inst, public, params),
                blind=rollout(net, inst, [], params),
                nominal=rollout(net, nominal, [], params))
            print(row['name'], part, rows[row['name']]['full']['reward'], flush=True)
    (out/'per_instance.json').write_text(json.dumps(rows, indent=1))

    summary = {}
    for part in ('train', 'test'):
        for kind in ('RAIN', 'ACCIDENT', 'ALL'):
            sel = [r for r in rows.values() if r['split'] == part and (kind == 'ALL' or r['kind'] == kind)]
            if not sel:
                continue
            mean = lambda variant, k: sum(r[variant][k] for r in sel)/len(sel)
            full_routes = Counter(tuple(map(tuple, r['full']['routes'])) for r in sel)
            modal = max(full_routes, key=full_routes.get)
            e_modal = edges(modal)
            summary[f'{part}/{kind}'] = dict(
                count=len(sel),
                **{f'{v}_{k}': mean(v, k) for v in ('full', 'blind', 'nominal')
                   for k in ('reward', 'vehicles', 'travel_time', 'total_late', 'late_stops', 'unserved')},
                distinct_route_sets=len(full_routes), modal_route_share=full_routes[modal]/len(sel),
                mean_edge_jaccard_to_modal=sum(len(edges(r['full']['routes']) & e_modal)/len(edges(r['full']['routes']) | e_modal)
                                               for r in sel)/len(sel),
                full_equals_blind=sum(r['full']['routes'] == r['blind']['routes'] for r in sel),
                full_equals_nominal=sum(r['full']['routes'] == r['nominal']['routes'] for r in sel),
                late_customer_counts=Counter(c for r in sel for c in r['full']['late_customers']).most_common(8),
                late_in_event_zone=sum(int(c) in {n for e in r['events'] for n in e['nodes']}
                                       for r in sel for c in r['full']['late_customers']),
                late_total=sum(len(r['full']['late_customers']) for r in sel),
                mean_confidence=mean('full', 'mean_confidence'),
                low_confidence_decisions=mean('full', 'low_confidence_decisions'))
    (out/'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
