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

## Distance-only Raw prompts

Run `python soft_pomo/rc101_daily/run_distance.py check` first. This offline check prepares the same fixed daily draws if missing. The new runner keeps the original event reports, objective, and observed fleet state. The LLM receives customer coordinates and the Euclidean distance rule without the distribution or daily multiplier description. The original run.py remains unchanged.

Labels Raw25, Raw5, and Raw10 use lateness weights 2.5, 5, and 10 with initial KL 0.1. Raw5_noKL uses weight 5 with KL 0. All outputs and caches are isolated under distance_only/. The two weight-5 runs share identical training prompts.

After approval, run `python soft_pomo/rc101_daily/run_distance.py Raw5 --allow-train-paid` for training and cached evaluation. Use `python soft_pomo/rc101_daily/run_distance.py Raw5 --test-only --allow-paid` only if new test calls are authorized. Keep credentials outside the repository.

## Paired training with repeated daily draws

From the repository root, run the offline preflight once before parallel jobs.

    python soft_pomo/rc101_daily/run_distance.py check
    python soft_pomo/rc101_daily/verify_epoch.py

Then run the following in separate terminals. The second command needs an approved distance-only training cache or separate authorization for paid calls.

    python -u soft_pomo/rc101_daily/run_distance.py Pure5 --draws-per-scenario 10
    python -u soft_pomo/rc101_daily/run_distance.py Raw5 --draws-per-scenario 10

For the first authorized cache creation append --allow-train-paid to Raw5. Test uses cached responses by default. Append --test-only --allow-paid with the same label and draw count only when new test calls are authorized. Pure evaluates automatically.

Omit --draws-per-scenario to use the original fixed Train80. With K positive, each day cycles through K independent draws in order, one per epoch. K=10 uses 800 draws 25 times each. K=250 uses 20,000 draws once each. All copies and vehicles on one day share one factor. The K smaller pools use the first K draws from the same sequence. Fixed Test80 and final train_greedy use the original matrices. Pool runs are under distance_only/train_pool_K/runs. Raw training responses are shared across pool sizes at the same objective. PC-independent preflight uses temporary dummy scores only for adapter checks.

## PC2 follow-up for daily RC101, lateness 5

The B policy enables NEW bias and its KL term during dispatch only when an event is public. It retains routing guidance after dispatch. Raw keeps NEW guidance active. Labels B5 and B5_noKL select initial KL 0.1 and 0. All runs use seed 46, 250 epochs, and the original Test80. Existing unmodified Raw and Pure checkpoints retain their protocol.

Run these commands from the repository root with the existing Python environment.

    python soft_pomo/rc101_daily/run_distance.py check
    python soft_pomo/rc101_daily/verify_epoch.py
    python soft_pomo/rc101_daily/pc2_followup.py

The last command prints the plan only. Append the following launcher after the existing PC2 queue or run it while the prior distance-only jobs are finishing in the same checkout.

    python -u soft_pomo/rc101_daily/pc2_followup.py --start

The launcher waits for complete Test80 results for Pure5 K10, Raw5 K10, Raw5 K1 and Raw5_noKL K10. It reads the local distance_only/calls training responses. It never requests paid training responses. Without explicit test authorization, missing test responses pause progression after the pair. To allow new Test requests only when authorized, add --allow-paid to the launcher. Repeat the same command to resume. Failed paid requests are not automatically retried.

| Pair | First lane | Second lane |
|---|---|---|
| 1 | B5 K1 | B5 K10 |
| 2 | Pure5 K250 | Raw5 K250 |
| 3 | B5 K250 | Raw5_noKL K1 |
| 4 | B5_noKL K1 | B5_noKL K10 |

K1 uses the original fixed draws and omits --draws-per-scenario. K10 cycles ten draws. K250 draws once per epoch. Per-run logs are named pc2_followup.log. If using a separate checkout, preserve the existing local tracking modifications and point the distance_only folder to the same prior results and response cache before launching. The launcher does not publish results or replace machine-specific Test tracing.
