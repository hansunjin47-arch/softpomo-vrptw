"""GRPO-style trainer (group-relative advantage, PPO clipping, KL to the LLM prior).

Literature mapping
- Group-relative advantage, no critic, KL term in the loss toward a reference policy:
  GRPO (Shao et al., DeepSeekMath, arXiv 2402.03300). The group is the R rollouts of
  one instance copy, i.e. the POMO shared baseline (Kwon et al., NeurIPS 2020).
- PPO clipped surrogate with several updates per collected batch (Schulman et al. 2017).
- Reference policy = LLM prior softmax(b): LLM-as-action-prior / KL-regularized RL
  (Yan et al., ICLR 2025, arXiv 2410.07927) and annealed teacher guidance
  (LLM4Teach, Zhou et al., IJCAI 2024).

Mechanics. Collection runs without gradients and stores actions and behaviour
log-probs. Each update replays the stored actions in a fresh copy of the deterministic
environment (validate=True turns any divergence into an error), recomputes
log pi_theta and applies, per decision,
    min(r A, clip(r, 1-eps, 1+eps) A),  r = pi_theta / pi_old,
summed over decisions and averaged over rollouts. With --ppo-epochs 1 this equals the
REINFORCE trainer in experiments.fleet_pomo_kl (r = 1, same gradient).

Routing stays concurrent and event-driven (TensorFleetEnv). Methods:
  --pure --kl-coef 0   Pure RL (no LLM)
  --kl-coef 0          Kim guided policy
  --kl-coef 0.1        Kim + KL(pi || softmax(guidance bias)), annealed to 0

--entropy-coef c adds -c * sum_t H(pi(.|s_t)) (mean over rollouts) to keep the R rollouts
of a group diverse; without it the group can collapse onto one route set and the
group-relative advantage stops carrying signal (standard PPO entropy bonus).
"""
import argparse
from pathlib import Path
import random
import time

import numpy as np
import torch

from analysis.train_kim_fleet_context_20261124 import setup
from experiments.concurrent_fleet_v3 import run as data_module
from experiments.concurrent_fleet_bias_guided.support import load, read
from experiments.concurrent_fleet_pair_kim.fleet_context import FleetContextKimPolicy
from experiments.concurrent_fleet_pair.fleet_context import FleetContextPolicy
from experiments.concurrent_fleet_pair.io import write
from experiments.fleet_pomo_kl.train import prior_kl, BETA


@torch.no_grad()
def collect(net, env, item, batch, amp):
    inst, public = item
    starts, enc = net.encode_events(inst, public, batch_size=batch)
    actions, old, lives = [], [], []
    with torch.autocast('cuda', enabled=amp):
        for _ in range(600):
            if bool(env.done.all()):
                break
            live = ~env.done
            probs = net.probabilities(env.frame(), starts, enc, env)
            action = probs.multinomial(1).squeeze(1)
            actions.append(action)
            old.append(probs[env.ids, action].float().clamp_min(1e-30).log())
            lives.append(live)
            env.step(action, validate=True)
        else:
            raise RuntimeError('Exceeded max_steps')
    return env.metrics(), torch.stack(actions), torch.stack(old), torch.stack(lives)


def replay_loss(net, Env, params, item, rows, copies, actions, old, lives, advantage, args, lam, guided):
    """Clipped surrogate (+ KL) on the rollouts `rows` (copy-major indices)."""
    inst, public = item
    env = Env(inst, len(rows), params, device='cuda')
    starts, enc = net.encode_events(inst, public, batch_size=copies)
    surrogate = torch.zeros(len(rows), device='cuda')
    kl = torch.zeros(len(rows), device='cuda')
    entropy = torch.zeros(len(rows), device='cuda')
    clipped = weight = 0.
    approx_kl = 0.
    with torch.autocast('cuda', enabled=args.amp):
        for t in range(len(actions)):
            live = ~env.done
            if not bool(torch.equal(live, lives[t, rows])):
                raise RuntimeError('Replay diverged from collection (live mask)')
            if not bool(live.any()):
                break
            probs = net.probabilities(env.frame(), starts, enc, env)
            a = actions[t, rows]
            log_new = probs[env.ids, a].float().clamp_min(1e-30).log()
            ratio = (log_new-old[t, rows]).exp()
            surr = torch.minimum(ratio*advantage, ratio.clamp(1-args.clip, 1+args.clip)*advantage)
            surrogate = surrogate+torch.where(live, surr, torch.zeros_like(surr))
            if args.entropy_coef > 0:
                pf = probs.float()
                plogp = torch.where(pf > 0, pf*pf.clamp_min(1e-38).log(), torch.zeros_like(pf))
                entropy = entropy+torch.where(live, -plogp.sum(1), torch.zeros_like(surr))
            if guided:
                with torch.set_grad_enabled(lam > 0):
                    step_kl, _ = prior_kl(probs, env)
                kl = kl+step_kl
            with torch.no_grad():
                clipped += float((((ratio-1).abs() > args.clip) & live).sum())
                approx_kl += float(((old[t, rows]-log_new)*live).sum())
                weight += float(live.sum())
            env.step(a, validate=True)
    if not bool(env.done.all()):
        raise RuntimeError('Replay did not finish')
    loss = -surrogate.mean()+lam*kl.mean()-args.entropy_coef*entropy.mean()
    return loss, dict(clip_fraction=clipped/max(1, weight), approx_kl=approx_kl/max(1, weight),
                      kl_prior=float(kl.detach().mean()),
                      entropy_per_step=float(entropy.detach().sum())/max(1, weight))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--kl-coef', type=float, required=True)
    p.add_argument('--kl-anneal-epochs', type=int, default=500)
    p.add_argument('--pure', action='store_true')
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--batch', type=int, default=16, help='instance copies collected per update round')
    p.add_argument('--rollouts', type=int, default=100)
    p.add_argument('--minibatch', type=int, default=16, help='copies per gradient step')
    p.add_argument('--ppo-epochs', type=int, default=2)
    p.add_argument('--clip', type=float, default=.2)
    p.add_argument('--entropy-coef', type=float, default=0., help='entropy bonus per decision (0 = off)')
    p.add_argument('--cases', type=int, default=20)
    p.add_argument('--no-amp', dest='amp', action='store_false')
    args = p.parse_args()
    if args.pure and args.kl_coef != 0:
        raise ValueError('--pure has no LLM prior; use --kl-coef 0')
    if args.batch % args.minibatch:
        raise ValueError('--batch must be a multiple of --minibatch')
    args.out.mkdir(exist_ok=True, parents=True)
    random.seed(46)
    torch.manual_seed(46)
    _, source, _, cfg, Env = setup(5, portable=True)
    data_module.SOURCE = source
    params = cfg['environment']
    items = {row['name']: load(row) for row in read(source/'split.json')['train'][:args.cases]}
    net = (FleetContextPolicy if args.pure else FleetContextKimPolicy)(**cfg['model']).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    checkpoint = args.out/'checkpoint.pt'
    protocol = {**vars(args), 'out': str(args.out), 'seed': 46, 'objective': [100, 1, 5],
                'beta': 0. if args.pure else BETA,
                'method': 'GRPO-style: group-relative advantage, PPO clip, replayed updates'
                          + ('' if args.pure else ', annealed KL(pi || softmax(guidance bias))')}
    if not args.entropy_coef:
        protocol.pop('entropy_coef')  # runs started before --entropy-coef existed stay resumable
    state = dict(epoch=0)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['protocol'] != protocol:
            raise ValueError('Checkpoint protocol mismatch')
        net.load_state_dict(saved['model']); opt.load_state_dict(saved['opt']); scaler.load_state_dict(saved['scaler'])
        state = saved['state']
        random.setstate(saved['python_rng']); torch.set_rng_state(saved['rng']); torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    else:
        write(args.out/'experiment.json', protocol)
    R = args.rollouts
    for epoch in range(state['epoch']+1, args.epochs+1):
        start = time.monotonic()
        names = list(items)
        random.shuffle(names)
        lam = 0. if args.pure else args.kl_coef*max(0., 1-(epoch-1)/max(1, args.kl_anneal_epochs))
        for group in opt.param_groups:
            group['lr'] = 1e-4*(1-max(0, epoch-500)*.9/500)
        net.train()
        net.new_customer_epsilon = .05-.04*min(1, (epoch-1)/999)
        rows = []
        for name in names:
            env = Env(items[name][0], args.batch*R, params, device='cuda')
            m, actions, old, lives = collect(net, env, items[name], args.batch, args.amp)
            reward = m['reward'].float().reshape(args.batch, R)
            shifted = reward-reward[:, :1]
            advantage = shifted-shifted.mean(1, keepdim=True)
            advantage = (advantage/advantage.std(1, keepdim=True).clamp(min=1e-6)).reshape(-1)
            row = {k: float(m[k].float().mean()) for k in ('reward', 'vehicles', 'travel_time', 'total_late', 'unserved')}
            row.update(best_rollout_reward=float(reward.max(1).values.mean()), kl_coef=lam, updates=[])
            for _ in range(args.ppo_epochs):
                order = torch.randperm(args.batch).tolist()
                for i in range(0, args.batch, args.minibatch):
                    copies = order[i:i+args.minibatch]
                    idx = torch.cat([torch.arange(c*R, (c+1)*R) for c in copies]).cuda()
                    loss, info = replay_loss(net, Env, params, items[name], idx, len(copies), actions, old, lives,
                                             advantage[idx], args, lam, not args.pure)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                    skipped = not bool(torch.isfinite(norm))
                    if skipped and not args.amp:
                        raise RuntimeError('Nonfinite gradient without AMP')
                    scaler.step(opt); scaler.update()
                    info.update(grad_norm=None if skipped else float(norm), step_skipped=skipped)
                    row['updates'].append(info)
            rows.append(row)
        state['epoch'] = epoch
        write(args.out/f'epochs/{epoch:04}.json', dict(epoch=epoch, cases=dict(zip(names, rows)),
              seconds=time.monotonic()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(dict(protocol=protocol, model=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        state=state, python_rng=random.getstate(), rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()), tmp)
        tmp.replace(checkpoint)
        mean = lambda k: np.mean([r[k] for r in rows])
        last = [r['updates'][-1] for r in rows]
        print(f'epoch={epoch} lam={lam:.4f} reward={mean("reward"):.4f} best={mean("best_rollout_reward"):.4f} '
              f'vehicles={mean("vehicles"):.2f} late={mean("total_late"):.0f} unserved={mean("unserved"):.2f} '
              f'clip={np.mean([u["clip_fraction"] for u in last]):.3f} '
              f'approx_kl={np.mean([u["approx_kl"] for u in last]):.4f} '
              f'ent={np.mean([u.get("entropy_per_step", float("nan")) for u in last]):.3f} sec={time.monotonic()-start:.1f}', flush=True)
    net.eval()
    from experiments.fleet_pomo_kl.train import episode
    with torch.no_grad():
        scores = {name: episode(net, Env(item[0], 1, params, device='cuda'), item, 1, 1, args.amp, train=False,
                                guided=not args.pure)[0] for name, item in items.items()}
    write(args.out/'train_greedy.json', scores)
    write(args.out/'complete.json', dict(epochs=args.epochs, train_cases=len(items), protocol=protocol))


if __name__ == '__main__':
    main()
