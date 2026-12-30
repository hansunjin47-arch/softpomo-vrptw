from experiments.concurrent_fleet_v9_guided.prompts import parse_test_response
class Dual(dict):
    def __init__(self,group,priority):
        super().__init__(group)
        self.priority=priority

def parse(payload,groups,ids):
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
During routing all vehicles receive 2.5 times priority, and a vehicle anchored to the customer's group additionally receives 2.5 times group. Scores are preferences, not probabilities.
Use only supplied observations. Committed destinations cannot change. At offline_disclosure no live fleet state is available. Return priority and group objects each keyed by exactly the requested customer IDs."""
    schema=req['response_format']['json_schema']
    schema['name']='priority_and_group'
    s=schema['schema']
    sub=s['properties']['confidence']
    s['properties']={'priority':sub,'group':sub}
    s['required']=['priority','group']
    return req

