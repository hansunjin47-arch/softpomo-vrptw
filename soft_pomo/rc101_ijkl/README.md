# RC101 additional experiments I through L

Use Python 3.12, NumPy and CUDA PyTorch (tested with 2.9.1+cu128). PyArrow is optional for Parquet tracking. From the repository root:

    python soft_pomo/rc101_ijkl/run.py check
    python -u soft_pomo/rc101_ijkl/run.py all

Use I, J, K or L instead of all for one run. All runs execute sequentially. Keep the same folder to resume. Do not start the same label twice. Results are under runs/<label>. The package is self-contained and uses the included code directory, not the parent experiments directory.

| Label | Tardiness weight | Initial KL coefficient |
|---|---:|---:|
| I | 10 | 0.1 |
| J | 10 | 0 |
| K | 5 | 0.1 |
| L | 2.5 | 0.1 |

All four combine the NEW-only public-event gate and continuous NEW bias. Rain is public at dispatch. For rain each feasible new customer receives 5 times its confidence. Clear and pre-disclosure accident dispatch get no NEW guidance. Post-dispatch anchor-group guidance stays enabled across all scenarios. The KL prior uses the same gate. J retains action guidance. Compare I vs J for KL. Compare against matching single-change controls for the effect of the combination.

Fixed seed 46, IID Train80 and Test80, CV 0.2, vehicle 100, travel 1. Batch 16, 100 rollouts, 250 epochs, 20,000 case updates scheduled. KL decays linearly on the existing 1,000-block schedule. Save snapshots every 25 epochs and trace rollout 0 of three training scenarios. The included Raw confidence responses keep the original top-nominee prompt to isolate policy changes. This does not test an adapted continuous-scoring prompt.

Training is offline. Automatic Test80 uses the 69 distinct cached initial responses across the three weights. Accident refresh requests use each actual observed state. Missing responses are listed in test80/evaluation_status.json. Only full Test80 writes test80/results.json. To authorize paid missing calls explicitly with OPENROUTER_API_KEY configured, run:

    python -u soft_pomo/rc101_ijkl/run.py all --test-only --allow-paid

An attempted request without a response is not automatically retried. Never commit keys, calls or run directories.
