# RC101 dual-score factorial, PC2

In a Windows CUDA Python environment matching rc101_daily, set OPENROUTER_API_KEY in the session. Run from this folder. Only start when both GPU slots are available. The queue uses its own lock and does not manage other queues.

    python -B smoke.py
    python -B -u queue_pc2.py --start

The first command uses simulated scores and temporary outputs. The second enables paid calls and runs both pairs with Test80 after each pair. Reuse the same command and directory for resume. Keep the process running. Check distance_only/train_pool_10/runs/<name>/worker.log. A failed API attempt without a saved response requires review before retry.

All runs use RC101 daily CV 0.2, K10, seed 46, 250 epochs, 80 training and 80 test scenarios, objective 100/1/5, KL starting at 0.1. All share the same two-score training responses. NEW has +5 for each group head when the event is public at dispatch. After dispatch, customer priority applies across groups and fit applies to the anchored group. Each enabled component has weight 2.5 in the action bias and KL prior. A flat prior skips KL. Changing the number of components also changes the maximum bias. Test refreshes depend on actual state.

| Pair | Name | Priority | Group fit |
|---|---|---:|---:|
|1|B_PriorityGroup|2.5|2.5|
|1|B_NewOnly|0|0|
|2|B_PriorityOnly|2.5|0|
|2|B_GroupOnly|0|2.5|

Share experiment.json, epochs and test80/results.json separately after validation. Private calls, caches, and checkpoints are excluded from git.
