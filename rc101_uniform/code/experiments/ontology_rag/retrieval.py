"""Train-only case retrieval for the RC101 v100/l5 RL+LKH prompt."""
from statistics import mean


def signature(fixed, event, fleet=None):
    groups = {i: g['cluster'] for g in fixed['groups'] for i in g['customers']}
    nodes = {r[0]: dict(zip(fixed['customer_columns'], r)) for r in fixed['customers']}
    affected = set(event['affected_nodes'])
    exposed = affected if fleet is None else affected.intersection(fleet['unassigned_customers'])
    overlaps = {i for i in exposed if nodes[i]['open_min'] < event['end_min']
                and nodes[i]['close_min'] > event['start_min']}
    key = dict(event_type=event['event_type'], regions=sorted(event['regions']),
               intensity=event['rainfall_mm_per_hour'] if event['event_type']=='RAIN' else event['vehicles_involved'],
               start=event['start_min'], duration=event['end_min']-event['start_min'],
               affected_groups=sorted({groups[i] for i in affected}),
               overlap_groups=sorted({groups[i] for i in overlaps}),
               overlap_fraction=len(overlaps)/max(1,len(exposed)))
    if fleet is not None:
        busy = {v['anchor_cluster'] for v in fleet['vehicles'] if v['status'] in ('moving','in_service')}
        key.update(unassigned_fraction=len(fleet['unassigned_customers'])/len(groups),
                   affected_unassigned_fraction=len(exposed)/max(1,len(affected)),
                   busy_overlap_groups=sorted(busy.intersection(key['overlap_groups'])))
    return key


def distance(a, b):
    parts = {}
    for field in ('regions','affected_groups','overlap_groups','busy_overlap_groups'):
        if field in a:
            left,right=set(a[field]),set(b[field])
            parts[field] = len(left ^ right)/max(1,len(left | right))
    for field in ('start','duration','intensity'):
        parts[field]=abs(a[field]-b[field])/max(1,a[field],b[field])
    for field in ('overlap_fraction','unassigned_fraction','affected_unassigned_fraction'):
        if field in a:
            parts[field]=abs(a[field]-b[field])
    return parts


def retrieve(library, fixed, event, fleet, target):
    query = signature(fixed,event,fleet)
    ranked=[]
    for case in library:
        if case['name']==target or case['event']['event_type']!=event['event_type']:
            continue
        if fleet is not None and case['snapshot'] is None:
            continue
        key=signature(fixed,case['event'],case['snapshot'] if fleet is not None else None)
        diffs=distance(query,key)
        ranked.append((mean(diffs.values()),case['name'],diffs,case))
    if not ranked:
        raise ValueError('No eligible historical training case')
    score,name,diffs,chosen=min(ranked,key=lambda r:r[:2])
    return chosen,dict(source=name,distance=score,components=diffs,candidates=len(ranked))
