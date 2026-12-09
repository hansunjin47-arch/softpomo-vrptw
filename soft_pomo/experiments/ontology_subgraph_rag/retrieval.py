"""Bounded multi-scenario historical visit retrieval for RC101."""
import json

import networkx as nx
import tiktoken

from .context import scaling_request


def history(library):
    graph = nx.DiGraph()
    for case in library["cases"]:
        name = case["name"]
        event = case["event"]
        graph.add_node(name, kind="Scenario", event=event)
        for car, vehicle in enumerate(case["solutions"]["Pure RL"]["vehicle_details"], 1):
            owner = (name, car)
            graph.add_node(owner, kind="Vehicle")
            graph.add_edge(name, owner, relation="operates")
            previous = None
            assert vehicle["route"][1:-1] == [r[0] for r in vehicle["stops"]]
            for i, ((customer, start, late), arrival) in enumerate(zip(vehicle["stops"], vehicle["arrival_min"], strict=True)):
                visit = (name, car, i)
                graph.add_node(visit, kind="Visit", customer=customer, arrival=arrival, start=start, late=late)
                graph.add_node(customer, kind="Customer")
                graph.add_edge(owner, visit, relation="performsVisit")
                graph.add_edge(visit, customer, relation="visitsCustomer")
                if previous:
                    graph.add_edge(previous, visit, relation="precedes")
                previous = visit
    return graph


def neighbors(graph, visit, backward):
    edges = graph.in_edges(visit, data=True) if backward else graph.out_edges(visit, data=True)
    return [a if backward else b for a,b,attr in edges if attr["relation"] == "precedes"]


def segment(graph, visit):
    chain = neighbors(graph, visit, True) + [visit]
    for _ in range(2):
        nxt = neighbors(graph, chain[-1], False)
        if not nxt:
            break
        chain.extend(nxt)
    assert all(v[:2] == visit[:2] for v in chain)
    return [dict(graph.nodes[v], visit_id=v) for v in chain]


def preview(library, graph, row, event, template, stage, clock, fleet=None, token_budget=3200):
    packet, _ = scaling_request(library, template, row["name"], [event] if event else [], stage=stage, clock=clock, fleet=fleet, history=False)
    ctx = json.loads(packet["messages"][1]["content"])
    cases = {c["name"]: c for c in library["cases"]}
    nodes = {v[0]:v for v in library["fixed_instance"]["customers"]}
    ranked = []
    query_edges = []
    for group in ctx["relations"].get("affected_selectable_by_group", []):
        for seed in group["customers"]:
            query_edges.extend([("event","affectsCustomer",seed),(seed,"memberOf",group["cluster"])])
            _,_,_,_,opening,closing,_ = nodes[seed]
            def overlap(e):
                return max(0,min(closing,e["end_min"])-max(opening,e["start_min"]))/max(1,closing-opening)
            candidates = []
            for visit in graph.predecessors(seed):
                source = visit[0]
                past = cases[source]["event"]
                if source == row["name"] or past["event_type"] != event["event_type"] or seed not in past["affected_nodes"]:
                    continue
                if fleet is not None:
                    snapshot = cases[source]["snapshot"]
                    if snapshot is None or seed not in snapshot["unassigned_customers"]:
                        continue
                intensity = "rainfall_mm_per_hour" if past["event_type"] == "RAIN" else "vehicles_involved"
                diff = abs(past[intensity]-event[intensity])/max(1,past[intensity],event[intensity])
                score = (abs(overlap(past)-overlap(event))+diff+abs(past["start_min"]-event["start_min"])/max(1,past["start_min"],event["start_min"]))/3
                if fleet is not None:
                    demand = nodes[seed][3] / library["fixed_instance"]["capacity"]
                    def capacity_share(state):
                        active = [v for v in state["vehicles"] if v["status"] in ("moving", "in_service", "ready")
                                  and v["committed_destination"] != 0]
                        return sum(v["remaining_capacity_fraction"] >= demand for v in active) / max(1,len(active))
                    score = (3*score + abs(capacity_share(fleet)-capacity_share(snapshot))) / 4
                candidates.append((score, visit))
            ranked.append((seed,sorted(candidates)[:3]))
    evidence = []
    encoder = tiktoken.get_encoding("o200k_base")
    def tokens(items):
        return len(encoder.encode(json.dumps(items,separators=(",",":"),ensure_ascii=False)))
    for depth in range(3):
        candidates = sorted((items[depth][0],seed,items[depth][1]) for seed,items in ranked if len(items)>depth)
        for score,seed,visit in candidates:
            name,car,_ = visit
            sol = cases[name]["solutions"]["Pure RL"]
            segment_nodes = segment(graph,visit)
            by_id = {tuple(v["visit_id"]):v for v in segment_nodes}
            overlapping = [i for i,item in enumerate(evidence) if any(tuple(v["visit_id"]) in by_id for v in item["segment"])]
            targets = {seed:score}
            for index in overlapping:
                old = evidence[index]
                by_id.update((tuple(v["visit_id"]),v) for v in old["segment"])
                targets.update(old["target_distances"])
            ordered = sorted(by_id)
            assert all(key[:2]==visit[:2] for key in ordered)
            assert ordered[-1][2]-ordered[0][2]+1==len(ordered)
            item = dict(evidence_id=f"{name}/v{car}/{ordered[0][2]}-{ordered[-1][2]}",
                        scenario=name, vehicle=car, target_distances=targets, event=cases[name]["event"],
                        segment=[by_id[key] for key in ordered], vehicle_travel=sol["vehicle_details"][car-1]["travel_time"],
                        depot_return=sol["vehicle_details"][car-1]["depot_return"], fleet_outcome=sol["observed_performance"])
            proposal = [entry for i,entry in enumerate(evidence) if i not in overlapping]+[item]
            if len(proposal)<=10 and tokens(proposal)<=token_budget:
                evidence = proposal
    assert tokens(evidence)<=token_budget
    visits = [tuple(v["visit_id"]) for item in evidence for v in item["segment"]]
    assert len(visits)==len(set(visits))
    ctx["retrieved_experiences"] = evidence
    packet["messages"][0]["content"] += " Compare historical conditions and consequences with current observations. Use transferable evidence only. Observed costs do not establish causal effects."
    packet["messages"][1]["content"] = json.dumps(ctx,separators=(",",":"))
    return dict(query_edges=query_edges, candidate_paths=ranked, prompt=packet),len(ranked),len(evidence),len({x["scenario"] for x in evidence})
