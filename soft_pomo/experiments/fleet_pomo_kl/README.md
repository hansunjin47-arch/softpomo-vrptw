# POMO shared baseline + KL toward the LLM prior (RC101, late 5)

One trainer, three methods, same concurrent event-driven environment (`TensorFleetEnv`,
vehicles move simultaneously; accident inputs and confidence updates are gated by the
simulation clock). Only the training signal is POMO-style: `batch` copies x `rollouts`
of one instance, advantage = reward minus the mean of the rollouts in the same copy,
std-normalized (same as `experiments.concurrent_fleet_pair.train.train_batch`).
No sequential vehicle-by-vehicle construction, no forced multi-start.

| Method | Command flags | Acting policy | Extra loss |
|---|---|---|---|
| Pure RL (no LLM) | `--pure --kl-coef 0` | `FleetContextPolicy` | none |
| Kim (LLM bias) | `--kl-coef 0` | `FleetContextKimPolicy`: softmax(l + b) | none |
| Kim + KL | `--kl-coef 0.1` (or 1.0) | same as Kim | lambda_e * sum_t KL(pi \|\| softmax(b)) |

`b` is the guidance logit bias (dispatch: +5 on each group's head; after dispatch:
5 x confidence of the vehicle's anchor group). The prior is rebuilt with
`fleet_alt_rl.state.action_bias` and matches the policy's own bias to 1e-6 on real
rollouts. KL is 0 exactly when the network residual `l` is constant over legal actions,
so lambda keeps the policy near the LLM-guided distribution unless reward pays for a
deviation. KL is applied only at guided decisions (~94% of decisions). lambda anneals
linearly to 0 at `--kl-anneal-epochs` (default 500); with lambda = 0 the run is the Kim method.

Unchanged from the existing fleet-context runs: seed 46, objective 100/1/5
(`vehicle_penalty` 5.8929 = 100 x 100 / 1696.95), Train20 cached confidence, Adam 1e-4
to epoch 500 then linear to 1e-5 at 1000, NEW-customer epsilon 0.05 -> 0.01, grad clip 1, AMP.

## Run (from `soft_pomo`)

```powershell
python -u -m experiments.fleet_pomo_kl.train --out result/pomokl_kim_l5_lam0.1_b16_s46 --kl-coef 0.1 --batch 16
python -u -m experiments.fleet_pomo_kl.train --out result/pomokl_kim_l5_lam0_b16_s46   --kl-coef 0   --batch 16
python -u -m experiments.fleet_pomo_kl.train --out result/pure_l5_b16_s46              --pure --kl-coef 0 --batch 16
```

- `--batch 16 --rollouts 100` = 1,600 trajectories per update: ~3.7 GB peak, 35-50 s/epoch
  on an RTX 4060 Ti 8 GB (~12 h for 1000 epochs). Two runs at once exceed 8 GB there.
  The original fleet-context trainers used 128 x 100; keep `--batch` equal across the
  methods you compare.
- A checkpoint is written every epoch. Re-running the same command resumes; any
  argument change is refused as a protocol mismatch. Use a new `--out` for new settings.
- Outputs: `train.log`, `epochs/NNNN.json` (per case: reward, best rollout, vehicles,
  travel, lateness, `kl_per_guided_step`, `kl_coef`, grad norm, AMP skips),
  `train_greedy.json` (Train20 greedy), `complete.json`.
- The first few updates may show `step_skipped: true` while the AMP GradScaler calibrates.
- Test80 evaluation is not included: guided methods need causal test-time LLM responses,
  which are not cached in this branch.

## Local Pure RL reference (this PC, batch 16, 1000 epochs, greedy)

Diagnosis script: `analysis/diagnose_pure_fleet_20261129.py <run> <out>`.

| Set | reward | vehicles | travel | late (min) |
|---|---|---|---|---|
| Train20 | -2.293 | 19.10 | 1913 | 13.5 |
| Test80 | -2.376 | 19.06 | 1924 | 40.4 |
| LKH-3 Full History, Test80 (master reference summary, rescored with 100/1/5) | -2.205 | 19.0 | 1786 | 11.2 |

The LKH row is a single static plan (Train80 event-averaged matrix) replayed on Test80,
evaluated by master's `vrptw_env`, not by this environment.
Pure RL barely reacts to accident information (Test80 routes identical to an
event-input-blind run in 29/40 accident cases) and overfits Train20 (lateness 13.5 -> 40.4).
