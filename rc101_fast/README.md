# RC101 optimized queues

Use the existing CUDA Python environment from rc101_uniform. From this directory on the second PC run the following commands in PowerShell with OPENROUTER_API_KEY available. Keep the terminal open.

    python -B queue_fast.py --pc 2
    python -B -u queue_fast.py --pc 2 --start

The first command is an offline check. The second waits on the sibling rc101_uniform/queue.lock if held, then runs pairs. If that queue lives elsewhere, append --after "C:\path\to\rc101_uniform" to --start. A lock in another directory cannot be detected automatically. Do not start while other independent GPU queues are active. Resume with the same command. Inspect status_pc2.json and distance_only/runs/<name>/worker.log. Failed jobs are listed at the end. No automatic retries for paid calls.

RC101 Train80 and Test80 retain BASE, RAIN and ACCIDENT events. Each model starts from seed 46 for 250 epochs, batch 16 x 100 rollouts, objective weights 100/1/L, initial uniform KL coefficient 0.1 annealed over 1000 reference epochs, snapshot interval 25. Training confidence uses the matching distance-only cache. Test uses exact response replay and may call OpenRouter at accident disclosure. No hidden multiplier is in the prompt. Each pair waits for both evaluations before moving on. Use smoke.py 1 or smoke.py 2 for an optional offline check with mock responses.

PC1 uses CV0 with the nominal arc times and retains the event multiplier. For each L in 5, 2.5, 10 run Pure and Raw, then B and Event. All guided variants regularize post-bias probabilities. PC2 uses daily CV0.2, K10. For each L in 2.5, 10 run Raw and B post-bias, Raw and B pre-bias, Event post-bias and Event pre-bias. Existing U01-U08 are separate and never resubmitted here. Raw always applies guidance. B restricts NEW guidance to public events. Event restricts both guidance stages to public events. Pre-bias changes only the distribution used in the uniform KL, keeping action guidance.

The optimized simulator reuses index lists and dispatch metadata, skips NEW preparation after the last dispatch closes, and shares the action decode with the guided environment. Training collects KL step counts on-device. Each episode uses a fresh simulator. All comparisons use the same Test80 scenario identifiers. The local PC1 publication helper is separate. PC2 publication is manual.

