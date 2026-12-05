# GRPO-style trainer: group-relative advantage + PPO clip + KL to the LLM prior (RC101, late 5)

Same concurrent event-driven environment (`TensorFleetEnv`) and same three methods as
`experiments/fleet_pomo_kl`. The difference is in the update:

- Collect `batch` copies x `rollouts` of one instance without gradients and store
  the actions and the probability each action had when it was sampled.
- The advantage is group-relative (GRPO, arXiv 2402.03300): reward minus the mean of the
  R rollouts of the same copy, std-normalized. This is the same as the POMO shared baseline.
- `--ppo-epochs` (default 2) updates are made on each collected batch with the PPO
  clipped ratio (`--clip 0.2`). Each update re-runs the stored actions in a fresh copy of
  the environment, which is deterministic. The run stops with an error if the re-run
  ends up in a different state from the collected one.
- With `--ppo-epochs 1` the gradient is the REINFORCE gradient of `fleet_pomo_kl`.

| Method | Flags | Acting policy | Extra loss |
|---|---|---|---|
| Pure RL (no LLM) | `--pure --kl-coef 0` (optionally `--entropy-coef 0.01`) | `FleetContextPolicy` | none |
| Kim (LLM bias) | `--kl-coef 0` | `FleetContextKimPolicy`: softmax(l + b) | none |
| Kim + KL | `--kl-coef 0.1` | same as Kim | lambda_e * sum_t KL(pi \|\| softmax(b)), annealed to 0 at epoch 500 |

All other settings match `fleet_pomo_kl`:
- seed 46, objective weights 100/1/5, Train20;
- Adam 1e-4, linear decay to 1e-5 over epochs 500-1000;
- NEW-customer epsilon 0.05 -> 0.01;
- gradient clipping at 1, AMP.

## Run (from `soft_pomo`)

```powershell
python -u -m experiments.fleet_grpo.train --out result/grpo_kim_l5_lam0.1_b16_k2_s46 --kl-coef 0.1
python -u -m experiments.fleet_grpo.train --out result/grpo_kim_l5_lam0_b16_k2_s46   --kl-coef 0
python -u -m experiments.fleet_grpo.train --out result/grpo_pure_l5_b16_k2_s46       --pure --kl-coef 0
```

- Defaults are `--batch 16 --rollouts 100 --minibatch 16 --ppo-epochs 2`. On an RTX 4060 Ti
  this takes about 90-115 s per epoch (about 2.5x REINFORCE), roughly 28 h for 1000 epochs,
  with a peak of about 1.5 GB. The collection pass needs no gradient memory.
- A checkpoint is written every epoch, and re-running the same command resumes. Changing
  any argument is refused as a protocol mismatch.
- `epochs/NNNN.json` records, per case:
  - reward, best rollout, vehicles, travel time, lateness;
  - per update: `clip_fraction`, `approx_kl` (to the behaviour policy), `kl_prior`,
    `grad_norm`, `step_skipped`.
- The first update of each collection has `approx_kl` = 0. That is the replay check.
- Test80 diagnosis of a Pure run: `python -m analysis.diagnose_pure_fleet_20261129 <run> <run>/diagnosis`.

## Local Pure RL comparison (this PC, batch 16, greedy, same diagnosis script)

| Run | Train20 | Test80 | Test80 vehicles | Test80 travel | Test80 late (min) |
|---|---|---|---|---|---|
| REINFORCE (`fleet_pomo_kl --pure`), epoch 1000 | -2.293 | -2.376 | 19.06 | 1924 | 40.4 |
| GRPO (this trainer), epoch 1000 | -2.080 | -2.119 | 16.52 | 1776 | 33.5 |
| GRPO + `--entropy-coef 0.01`, epoch 1000 | -2.062 | -2.109 | 17.00 | 1750 | 25.6 |
| LKH-3 Full History static plan (master `vrptw_env`, 100/1/5) | - | -2.205 | 19.0 | 1786 | 11.2 |

On Test80, GRPO with true rain information scores -2.053, against -2.219 with the event
inputs removed (blind). Accident information is used only weakly. In 23 of 40 accident
cases the routes are identical to the blind routes. Of the remaining cases, 15 score
better and 2 score worse than blind. The mean is -2.185 with accident information and
-2.197 blind, and most of the remaining lateness occurs in the accident cases.

Entropy bonus (`--entropy-coef 0.01`, per decision). Without it, the rollouts of an
accident case converge onto one route set. Train best-rollout minus mean is about 0.015.
The policy then learns two plans selected by the t=0 input:
- With a rain forecast it uses 16 vehicles.
- Without one, as in every accident case, it uses a weaker 17-vehicle plan. In that plan
  customers 5, 21, 45 and 79 are late in every case.

With the bonus, the policy uses one 17-vehicle plan for all cases. Results:
- The event-free route improves from -2.092 to -2.007, with about 1.5 min of lateness.
- Test80 accident cases improve from -2.185 to -2.102.
- Test80 rain cases worsen from -2.053 to -2.115, because the 16-vehicle plan is not found.
- Event inputs no longer help: Test80 scores -2.109 with event information and -2.098 blind.

Pass `--entropy-coef` to the Kim runs as well when they are compared against this Pure baseline.
