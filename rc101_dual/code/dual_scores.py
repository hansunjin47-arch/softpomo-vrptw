from experiments.concurrent_fleet_v9_guided.prompts import parse_test_response
class Dual(dict):
    def __init__(self,group,priority):
        super().__init__(group)
        self.priority=priority

def parse(payload,groups,ids):
    if not ids and payload=={'confidence':{}}:payload={'group':{},'priority':{}}
    if 'priority' not in payload:
        return parse_test_response(payload,groups,ids)
    assert set(payload)=={'priority','group'}
    def read(key):return parse_test_response({'confidence':payload[key]},groups,ids)
    return Dual(read('group'),read('priority'))

def dual_prompt(req):
    req['messages'][0]['content']="""Score every selectable customer on two independent scales in [0,1] for concurrent fleet routing.
Minimize the supplied weighted objective. Vehicle capacity is hard, time windows are soft.
priority measures the value of serving this customer soon regardless of vehicle or reference group. Use one comparable scale across groups, considering time windows, distance, and observable disruptions.
group measures the suitability of this customer for its own group vehicle, including geographic and temporal fit. The highest group score per group nominates a first stop (+5 NEW when an event is public during dispatch).
During routing each score can contribute up to 2.5 when enabled. Priority applies across groups and group fit applies only to the matching anchor. Always score both independently. Scores are preferences, not probabilities.
Use only supplied observations. Committed destinations cannot change. At offline_disclosure no live fleet state is available. Return priority and group objects each keyed by exactly the requested customer IDs."""
    schema=req['response_format']['json_schema']
    schema['name']='priority_and_group'
    s=schema['schema']
    sub=s['properties']['confidence']
    s['properties']={'priority':sub,'group':sub}
    s['required']=['priority','group']
    return req


import os
MODES={'B_PriorityGroup':(1,1),'B_NewOnly':(0,0),'B_PriorityOnly':(1,0),'B_GroupOnly':(0,1)}
def weights():
    return MODES[os.environ['DUAL_MODE']]
