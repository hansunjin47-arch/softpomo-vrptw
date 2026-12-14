# RC101 Subgraph RAG decision audit

Frozen run `subgraph_rag_train80_lib80_localpure_s46`, evaluation `3e6d2d64aca2`. Train80, Library80, seed 46, objective weights 100/1/5, KL coefficient 0.1, bias 5. The Test80 split is 40 rain and 40 accident cases. Source results commit `90cbbbe530977020c63836e8ea4f67fa56e1cb58`.

* test80/results.json contains final per-case metrics. The 80 instances/*/result.json files preserve the original archived histories (9280 decisions). Array order is the decision order. Each step has clock_min and action_slot. A slot is interpreted using the contemporaneous action mapping.
* confidence/train_cache contains all 80 training caches, verified against the trained model's ordered cache SHA-256. library80.json contains the historical reference routes and groups. Its routes belong to the experience library.
* dataset contains the original split and all 80 test scenario texts plus public observation sidecars. Every scenario text matches the split SHA-256. provenance contains the model protocol and completion record.
* The Git exports did not provide the original evaluation's per-instance calls.json, causal test confidence responses, explicit vehicle visit sequences, feasible action maps, or pre/post-bias logits and probabilities. This is the recoverable evaluation export. Other runs' responses have not been substituted. Checkpoint omitted as requested.

For exact same-state attribution, obtain this run's checkpoint and original online responses from the producing PC. Replay the archived actions and verify identical case IDs, clock, selected slots and final metrics. At each state record the feasible mapping, unguided and guided distributions from the same trained weights and their argmax/ranks, before advancing with the archived action. Count tied maxima separately and report intervention rates by dispatch/routing and event visibility. A fresh API response would be a new evaluation.
