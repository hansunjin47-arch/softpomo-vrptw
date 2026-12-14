# IID weather dataset generator

From the repository root, using the existing project Python environment:

```powershell
python soft_pomo/analysis/generate_iid_weather.py --benchmark rc101 --out datasets/rc101_iid80
```

Use `c101` or `r101` for the other Solomon instances. All three use baseline event strength. Each split draws its event types independently with probabilities 1/3 (clear), 1/3 (rain), and 1/3 (accident). Defaults are 80 training and 80 test cases. Clear draws are repeated observations of the same event-free base instance. Rain is visible at dispatch and accidents become visible at disclosure. The output contains public observation sidecars and separate simulator inputs.

To reproduce the current RC101 dataset, use the same base file, code, split sizes and all three seeds: train types 20261214, test types 20261215, event parameters 20261216. Model seed 46 is separate. Event parameters use one random stream grouped by type across both splits, so changing sizes or type seeds can change the other split's realized events. Reuse the saved split to keep a benchmark fixed across training runs. A new output directory is required.

Verified on Python 3.12 with NumPy 2.4.2 against the active experiment: all 321 files matched. The RC101 default split.json SHA-256 is `3d6a86d39e9879f06e802b4fd84199fcb1caf9239f77e12f2abf140e082dc7d4`. The generator uses the existing project dependencies and does not require GPU training or API calls.
