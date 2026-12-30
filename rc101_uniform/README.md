# Daily Uniform KL • RC101 PC2

Use Windows PowerShell in the same CUDA Python environment as rc101_dual. Run from rc101_uniform. The default command checks data and cached inputs without starting work.

    python -B queue_pc2.py
    python -B -u queue_pc2.py --start

Keep the terminal running. Set OPENROUTER_API_KEY in the session for exact-cache misses at accident disclosure. No API calls during training. The launch command waits for the sibling rc101_dual queue lock if occupied. For an existing dual queue in another checkout append --after-dual "C:\path\to\rc101_dual" to --start. Other independent jobs are not detected. The launcher holds its own lock, runs two training processes, then sequential Test80 evaluations, then the second pair. Reissue the same command after an interruption to resume. Review any attempted marker without a response before retrying. Logs and results are under distance_only/train_pool_10/runs/<label>/. Publication is manual on PC2.

| Pair | Label | Action bias | Uniform KL distribution |
|---|---|---|---|
| 1 | Raw_U05 | Always | Before bias |
| 1 | B_U06 | NEW only with public event, routing always | Before bias |
| 2 | Event_U07 | Public event only | After bias |
| 2 | Event_U08 | Public event only | Before bias |

All four use the same fixed RC101 Train80/Test80, instance CV 0.2, K=10, seed 46, objective 100/1/5, batch 16, 100 rollouts, 250 epochs, 25-epoch snapshots, three training traces and full Test80 traces. Uniform KL starts at 0.1 with the PC1 annealing schedule. Sampling and log probability use the acting distribution. Both entropy variants include the same NEW exploration mixture. Event-only disables both biases on clear days and before accident disclosure. Rain is public at dispatch. Cached scores may be loaded even when gated off.

The shared trainer and settings also support PC1 U01-U04. The PC2 launcher excludes them. Training scores and hashed Test response payloads are provided without credentials. Test requests are matched exactly. Never substitute the dual-score cache.

Optional free checks

    python -B verify_gate.py
    python -B smoke.py

The first checks same-state policy outputs and event disclosure. The second runs temporary CLI setup, sampled forward/backward and mock online evaluation for all eight labels. It needs CUDA for CLI initialization.
