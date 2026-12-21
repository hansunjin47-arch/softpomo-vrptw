# RC101 daily traffic, CV 0.2

Use a CUDA PyTorch environment (tested Python 3.12, torch 2.9.1, NumPy; PyArrow optional). Run from repository root.

    python soft_pomo/rc101_daily/run.py check
    python -u soft_pomo/rc101_daily/run.py pure

The first check creates travel/ and replays the existing fixed LKH-3 plan (routes.json) without re-optimizing. For a new clean folder the draws are reproducible. Run check once before concurrent jobs. Preserve the same folder to resume. Pure includes Test80. Never mix daily and arc checkpoints.

Each day has one lognormal factor (population mean 1, CV 0.2) for every vehicle, direction and return. Seeds use daily-travel-v1, master 2026121601, split and scenario name. Diagonal entries are 1. Event effects apply separately. The draw is private and never included in the policy observation or public prompt. The operational policy architecture is unchanged. No explicit daily factor estimator is added.

Matched regular Raw uses the original top customer per group, NEW 5 and routing 5, initial KL 0.1, no public gate. Both models use seed 46, IID Train80/Test80, late 5, vehicle 100, 250 epochs, batch 16 and 100 rollouts. Training traces cover three scenarios, snapshots every 25 epochs.

Raw requires fresh daily-scope responses. Only use the paid flags with authorization and OPENROUTER_API_KEY set. Training calls are separate from testing. Training uses up to 59 requests. Test-only can require up to 22 new rain and 36 accident responses after training. No automatic paid retries. Cached responses must match the request.

    python -u soft_pomo/rc101_daily/run.py raw --allow-train-paid
    python -u soft_pomo/rc101_daily/run.py raw --test-only --allow-paid

The first Raw command runs cache-only Test after training. Review runs/raw/test80/evaluation_status.json for missing requests. Complete results go to runs/<model>/test80/results.json. Reference metrics are in travel/lkh3.json.
