import json
import unittest

from .prompts import request
from .run import inputs


class PromptIsolation(unittest.TestCase):
    def test_train_and_live_requests(self):
        _,library,template=inputs()
        for case in library["cases"]:
            event=case["event"]
            for clock,fleet in ((0.,None),(event["revealed_at_min"],case["snapshot"])):
                outputs=[request(arm,library,template,case["name"],[event],stage="sample",
                                 clock=clock,fleet=fleet) for arm in ("raw","rag")]
                a,b=[json.loads(r["messages"][1]["content"]) for r in outputs]
                self.assertEqual(outputs[0]["messages"][0],outputs[1]["messages"][0])
                self.assertEqual(outputs[0]["response_format"],outputs[1]["response_format"])
                self.assertEqual(set(a),{"stage","clock_min","fixed_instance","public_events",
                                         "objective_weights","selectable_customers"} | ({"vehicles"} if fleet else set()))
                self.assertNotIn("groups",a["fixed_instance"])
                self.assertTrue(all("anchor_cluster" not in v for v in a.get("vehicles",[])))
                self.assertIn("relations",b)
                b.pop("relations")
                if clock < event["revealed_at_min"]:
                    self.assertEqual(a["public_events"],[])
                    self.assertNotIn("historical_case",b)
                else:
                    source=b.pop("historical_case")
                    self.assertEqual(set(source["solutions"]), {"Pure RL"})
                    self.assertNotIn("LKH", json.dumps(source).upper())
                    self.assertNotEqual(source["name"],case["name"])
                    self.assertEqual(source["public_event"]["event_type"],event["event_type"])
                self.assertEqual(a,b)
