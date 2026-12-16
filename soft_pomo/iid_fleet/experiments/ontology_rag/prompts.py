"""Matched raw-only and ontology-retrieval requests for single-event RC101."""
import json
from pathlib import Path

from .retrieval import retrieve

LIBRARY = Path(__file__).with_name("train20.json")
ARMS = ("raw", "rag", "matched_raw")
COMMON_INSTRUCTION = """Score each selectable customer in [0,1] for concurrent fleet routing.
Minimize the given weighted objective; capacity is hard and time windows are soft.
The dispatcher uses the highest score within each internal group as a first-stop
nominee (NEW bias +5). After dispatch, scores bias subsequent visits of the
anchored vehicle (5 times confidence). Scores are preferences, not probabilities.
Committed destinations cannot change. At offline_disclosure the report is public
but live fleet state is unavailable. Use only supplied observations."""
OUTPUT_INSTRUCTION = "Return a JSON confidence object with exactly the requested customer IDs as keys."
SYSTEM = COMMON_INSTRUCTION + " Historical\nexamples, when present, are observations of other runs, not target solutions.\n" + OUTPUT_INSTRUCTION
MATCHED_SYSTEM = COMMON_INSTRUCTION + " Interpret the current event and observed operating state directly.\n" + OUTPUT_INSTRUCTION
EVENT_FIELDS = ("event_type", "regions", "affected_nodes", "start_min", "end_min",
                "revealed_at_min", "rainfall_mm_per_hour", "vehicles_involved", "news_text")
VEHICLE_FIELDS = ("vehicle", "status", "last_observed_node", "committed_destination",
                  "remaining_capacity_fraction")


def request(arm, library, template, target, events, *, stage, clock, fleet=None):
    if arm not in ARMS:
        raise ValueError(arm)
    fixed = library["fixed_instance"]
    nodes = {r[0]: dict(zip(fixed["customer_columns"], r)) for r in fixed["customers"] if r[0]}
    groups = [dict(cluster=k, customers=g) for k,g in enumerate(library["groups"], 1)]
    public = [{k:e[k] for k in EVENT_FIELDS if k in e} for e in events if e["revealed_at_min"] <= clock]
    if len(public) > 1:
        raise ValueError("Only single-event RC101 is supported")
    selectable = sorted(nodes if fleet is None else fleet["unassigned_customers"])
    ctx = dict(stage=stage, clock_min=clock, fixed_instance=fixed, public_events=public,
               objective_weights=dict(vehicle=100, travel_min=1, late_min=5,
                                      unserved_customer=8484.75),
               selectable_customers=selectable)
    if fleet is not None:
        ctx["vehicles"] = [{k:v[k] for k in VEHICLE_FIELDS} for v in fleet["vehicles"]]
    if arm in ("rag", "matched_raw"):
        facts = dict(groups=groups)
        ctx["relations"] = facts
        if fleet is not None:
            facts["vehicle_anchors"] = [[v["vehicle"],v["anchor_cluster"]] for v in fleet["vehicles"]]
        if arm == "rag" and public:
            e = public[0]
            affected = set(e["affected_nodes"]).intersection(selectable)
            facts["affected_selectable_by_group"] = [
                dict(cluster=g["cluster"], customers=sorted(hits),
                     overlapping_windows=sorted(i for i in hits if nodes[i]["open_min"] < e["end_min"]
                                                and nodes[i]["close_min"] > e["start_min"]))
                for g in groups if (hits := affected.intersection(g["customers"]))]
            case, _ = retrieve(library["cases"], dict(fixed,groups=groups),e,fleet,target)
            ctx["historical_case"] = dict(name=case["name"], public_event=case["event"],
                solutions={"Pure RL": case["solutions"]["Pure RL"]}, stop_columns=["customer","service_start_min","lateness_min"],
                depot_return_columns=["arrival_min","lateness_min"])
            if fleet is not None:
                ctx["historical_case"]["fleet_at_disclosure"] = case["snapshot"]
    keys = [str(i) for i in selectable]
    scores = dict(type="object", properties={i:dict(type="number",minimum=0,maximum=1) for i in keys},
                  required=keys, additionalProperties=False)
    schema = dict(type="object", properties=dict(confidence=scores), required=["confidence"], additionalProperties=False)
    return {**{k:template[k] for k in ("model","max_tokens","provider")}, "messages":[
        dict(role="system",content=MATCHED_SYSTEM if arm == "matched_raw" else SYSTEM), dict(role="user",content=json.dumps(ctx,separators=(",",":"),allow_nan=False))],
        "response_format":dict(type="json_schema",json_schema=dict(name="customer_confidence",strict=True,schema=schema))}
