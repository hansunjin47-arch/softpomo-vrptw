# RC101 raw-only versus ontology-guided case retrieval

Run from the repository's `soft_pomo` directory. Both arms use the same GPT-5.4
provider template, objective (100/1/5), customer-keyed output and downstream
NEW/routing guidance (5/5). Raw sends current observable facts and task instructions.
RAG additionally sends group/anchor and exposure/window relations, and retrieves
one Train20 case when an event is public. Both omit previous confidence.

`train20.json` contains 10 rain and 10 accident reference runs using a frozen
Pure AC seed 46 and the Train-history LKH-3 plan. Historical solutions and
per-customer lateness are payloads only. The prompt exposes only the Pure AC history. LKH-3 is retained for external evaluation and is excluded from both training and test requests. Search uses observable features,
same event type, equal-weight normalized distances and name tie-breaks.
Training queries exclude their own case. Offline accident caches have no
live fleet state and activate at disclosure. Test refresh queries use the
evaluated actor's actual snapshot. Before disclosure neither arm retrieves
an accident. The static group relation is available to RAG throughout.

Preview both arms (21 requests each, no API calls):

```powershell
python -m experiments.ontology_rag.run preview --arm raw
python -m experiments.ontology_rag.run preview --arm rag
python -m unittest experiments.ontology_rag.test_prompts
```

Generate separate caches and train matching POMO models. These commands
require a configured OpenRouter account for paid cache misses.

```powershell
foreach ($arm in 'raw','rag') {
    python -m experiments.ontology_rag.run train-cache --arm $arm --allow-paid
    if ($LASTEXITCODE) { break }
    python -m experiments.fleet_pomo_kl.train --confidence-cache "result/ontology_rag_rl_history/$arm" --out "result/pomo_rl_history_$arm" --kl-coef 0.1 --kl-anneal-epochs 1000 --batch 16
    if ($LASTEXITCODE) { break }
}
```

For the frozen-policy intervention, pass the same compatible checkpoint to
both arms. For end-to-end comparison, pass each arm's own epoch-1000 checkpoint.
The learner consumes local cached scores only. The online evaluator can make
paid requests when explicitly enabled.

```powershell
python -m experiments.ontology_rag.run test --arm raw --checkpoint result/pomo_rl_history_raw/checkpoint.pt --allow-paid
python -m experiments.ontology_rag.run test --arm rag --checkpoint result/pomo_rl_history_rag/checkpoint.pt --allow-paid
```

## Train80 with the Train20 update budget

From the repository's soft_pomo directory in the existing CUDA Python environment:

```powershell
python -m experiments.ontology_rag.train80 --check
python -u -m experiments.ontology_rag.train80 --allow-paid
```

The offline check prints the exact training cache misses. The archive includes the nested
Train80 (40 rain and 40 accident), legacy Test80, and 41 reusable GPT responses from Train40.
The second command uses OPENROUTER_API_KEY for missing responses, trains from seed 46 and
then evaluates the actual online legacy Test80. With an empty local cache, 40 additional
training responses are needed. Test80 can require additional rain responses and accident
refreshes at the observed fleet state. Run the same command to resume from the last
completed epoch. Results are under result/ontology_rag_train80_lib20_s46.

Library20, top-1, vehicle/travel/late weights 100/1/5, NEW/routing bias 5/5, KL 0.1,
batch 16 and 100 rollouts match Train20. Each of 250 epochs consumes all 80 scenarios.
The optimizer attempts 20,000 updates and collects 32 million rollouts. KL, learning
rate and exploration advance on the original 20-update clock.
