# C101 and R101 stochastic IID experiments

From the repository root use Python 3.12, the project CUDA-enabled PyTorch environment, NumPy (reference 2.4.2), pandas and pyarrow. Use the same environment for both arms. All commands below address the family-specific run directory under soft_pomo/iid_fleet/runs.

```powershell
$run = 'soft_pomo/iid_fleet/run_cr.py'
foreach ($family in 'c101','r101') { python $run $family prepare }
python $run c101 pure
python $run r101 pure
```

Each family uses its own Solomon instance, reference groups and cost normalization. Both use the RC101 IID generator at baseline event strength. Event types are sampled independently with equal probabilities at each draw. The default seeds give 22 clear, 32 rain and 26 accident training cases, and 22 clear, 22 rain and 36 accident test cases. Each scenario has its own fixed directed lognormal travel factors (mean 1, CV 0.2). All arms and intervention branches use the same saved realization. The prompt receives public distribution parameters. Train80, Test80, seed 46, cost weights 100/1/5, batch 16, 100 rollouts and 250 epochs match the RC101 stochastic runs.

## Raw guidance

Set OPENROUTER_API_KEY in the local environment before allowing paid calls. Each family needs at most 59 distinct training requests, including one shared clear/predisclosure request. Test requests depend on the observed fleet at accident disclosure. Responses are reused by exact request digest; failed attempts require inspection.

```powershell
foreach ($family in 'c101','r101') {
    python $run $family cache --allow-paid
    if ($LASTEXITCODE -ne 0) { throw "Cache incomplete for $family" }
    python $run $family raw
    if ($LASTEXITCODE -ne 0) { throw "Training incomplete for $family" }
    python $run $family test --condition D --allow-paid
}
```

Pure uses KL 0. Raw uses NEW/routing bias 5/5 and KL coefficient 0.1 with the server schedule. Pure training includes its greedy Test80. The separate test command records all decision candidates and final metrics. Reuse the training command to resume a saved checkpoint at the same location.

## Tracking and interventions

Training records rollout row 0 on the first train scenario of each event type per epoch. Checkpoints include epoch 0 and every 25 epochs. Test modes A/B use Pure weights and C/D use Raw weights. B/D enable inference guidance. With --forks, each greedy disagreement is replayed to the same state and branched by changing only the current action; future disclosures use each branch's public state. Missing cache entries are reported per scenario or branch. For controlled spending, run the branch diagnostic cache-only first.

```powershell
python $run c101 test --condition A
python $run c101 test --condition D --forks --scenario C101_RAIN_IID033
python soft_pomo/iid_fleet/summarize_branches.py soft_pomo/iid_fleet/runs/c101/decision_audit
```

Training and test traces record candidate logits, probabilities, choices and realized leg times. With pyarrow installed all trace tables use Parquet. probe_snapshots.py accepts the family, training scenario names, checkpoint paths and output path to compare multiple snapshots on exactly the same greedy reference trajectory. See each script's --help.

Reproduce the C101, R101 and RC101 paired LKH-3 replay with python soft_pomo/iid_fleet/evaluate_lkh.py from the repository root. The evaluator verifies the Train80 planning matrix against the archived route plan, then replays the same routes on Test80 at CV 0 and 0.2. Results include paired differences and t-based 95% intervals in runs/lkh_cv02/summary.json.
