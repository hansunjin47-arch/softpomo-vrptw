"""Common observed context, without a scenario-level retrieval step."""
import json
from experiments.ontology_rag.prompts import request


def scaling_request(library, template, target, events, *, stage, clock, fleet=None, history=False):
    if history:
        raise ValueError('Use subgraph retrieval for historical evidence')
    payload = request('raw', library, template, target, events, stage=stage, clock=clock, fleet=fleet)
    message = payload['messages'][-1]
    context = json.loads(message['content'])
    fixed = library['fixed_instance']
    groups = [dict(cluster=i, customers=g) for i, g in enumerate(library['groups'], 1)]
    relations = dict(groups=groups)
    context['relations'] = relations
    if fleet is not None:
        relations['vehicle_anchors'] = [[v['vehicle'], v['anchor_cluster']] for v in fleet['vehicles']]
    detail = None
    if context['public_events']:
        event, = context['public_events']
        affected = set(event['affected_nodes']).intersection(context['selectable_customers'])
        nodes = {r[0]: dict(zip(fixed['customer_columns'], r)) for r in fixed['customers']}
        by_group = []
        for group in groups:
            hits = sorted(affected.intersection(group['customers']))
            if hits:
                overlap = [i for i in hits if nodes[i]['open_min'] < event['end_min']
                           and nodes[i]['close_min'] > event['start_min']]
                by_group.append(dict(cluster=group['cluster'], customers=hits, overlapping_windows=overlap))
        relations['affected_selectable_by_group'] = by_group
    message['content'] = json.dumps(context, separators=(',', ':'), allow_nan=False)
    return payload, detail
