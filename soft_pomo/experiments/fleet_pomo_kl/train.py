"""POMO-style shared baseline + KL regularization toward the LLM prior (RC101 Train20, late 5).

Routing stays concurrent and event-driven (TensorFleetEnv); only the training signal
follows POMO: B copies x R rollouts of one instance, advantage = reward minus the mean
of the R rollouts in the same copy, std-normalized (identical to
experiments.concurrent_fleet_pair.train.train_batch).

Acting policy (unchanged Kim guided policy):   pi = softmax(l_theta + b)
LLM prior over the same legal actions:          p  = softmax(b)
where b is the guidance logit bias (dispatch: +beta on group heads; after dispatch:
beta * confidence of the vehicle's anchor group), rebuilt with state.action_bias.

loss = -(A * sum_t log pi(a_t|s_t)).mean() + lambda_e * sum_t KL(pi(.|s_t) || p(.|s_t)).mean()

KL(pi || p) = 0 exactly when the network residual l_theta is constant over legal actions,
so lambda keeps the policy near the LLM-guided distribution unless the reward gradient
pays for the deviation. KL is taken only at guided decisions (b not constant over legal
actions); elsewhere p is uniform and the term would be a plain entropy bonus.
lambda_e anneals linearly from --kl-coef to 0 at --kl-anneal-epochs; lambda = 0 is the
existing Kim fleet-context POMO trainer.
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
from experiments.fleet_alt_rl.state import observe, action_bias

BETA = 5.


def prior_kl(probs, env):
    """Per-row KL(pi || softmax(b)) over legal actions, and the guided-row mask."""
    s = observe(env, True)
    mask = s['mask'].clone()
    mask[:, 0] |= ~mask.any(1)
    b = action_bias(s, BETA).float().masked_fill(~mask, -torch.inf)
    legal_b = b.masked_fill(~mask, 0)
    guided = (legal_b.amax(1) > legal_b.masked_fill(~mask, torch.inf).amin(1)) & ~env.done
    log_prior = b.log_softmax(1)
    p = probs.float()
    # Not xlogy: its gradient at p=0 (illegal actions) is -inf and turns into NaN.
    positive = mask & (p > 0)
    log_p = torch.where(positive, p.clamp_min(1e-38).log(), torch.zeros_like(p))
    kl = (p*(log_p-log_prior.masked_fill(~mask, 0))).sum(1)
    return torch.where(guided, kl, torch.zeros_like(kl)), guided


def episode(net, env, item, batch, rollouts, amp=True, train=True, guided=True, kl_grad=True):
    """kl_grad=False (lambda=0): KL is still logged but kept out of the autograd graph."""
    inst, public = item
    starts, enc = net.encode_events(inst, public, batch_size=batch)
    logps, kls, guided_steps = [], [], 0
    with torch.autocast('cuda', enabled=amp):
        for step in range(600):
            if bool(env.done.all()):
                break
            frame = env.frame()
            live = ~env.done
            probs = net.probabilities(frame, starts, enc, env)
            with torch.no_grad():
                action = probs.multinomial(1).squeeze(1) if train else probs.argmax(1)
            if train:
                selected = probs[env.ids, action]
                logps.append(torch.where(live, selected, 1.).float().log())
                if guided:
                    with torch.set_grad_enabled(kl_grad):
                        kl, guided_rows = prior_kl(probs, env)
                    kls.append(kl)
                    guided_steps += int(guided_rows.sum())
                else:
                    kls.append(torch.zeros(env.count, device=env.device))
            env.step(action, validate=True)
        else:
            raise RuntimeError('Exceeded max_steps')
    m = env.metrics()
    out = {k: float(m[k].float().mean()) for k in ('reward', 'vehicles', 'travel_time', 'total_late', 'unserved')}
    if not train:
        return out, None
    reward = m['reward'].float().reshape(batch, rollouts)
    shifted = reward-reward[:, :1]
    advantage = shifted-shifted.mean(1, keepdim=True)
    advantage = advantage/advantage.std(1, keepdim=True).clamp(min=1e-6)
    log_prob = torch.stack(logps, 1).sum(1).reshape(batch, rollouts)
    kl = torch.stack(kls, 1).sum(1)
    out.update(best_rollout_reward=float(reward.max(1).values.mean()),
               kl_per_trajectory=float(kl.detach().mean()),
               kl_per_guided_step=float(kl.detach().sum()/max(1, guided_steps)),
               guided_steps_per_rollout=guided_steps/env.count)
    return out, (-(advantage*log_prob).mean(), kl.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--kl-coef', type=float, required=True)
    p.add_argument('--kl-anneal-epochs', type=int, default=500)
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--confidence-cache', help='Use a separately generated guidance cache')
    p.add_argument('--rollouts', type=int, default=100)
    p.add_argument('--cases', type=int, default=20)
    p.add_argument('--no-amp', dest='amp', action='store_false')
    p.add_argument('--pure', action='store_true', help='Pure RL: no guidance bias, no KL (requires --kl-coef 0)')
    p.add_argument('--train-dataset', dest='train_dataset', help='Train on the full supplied split each epoch')
    p.add_argument('--match-train20-budget', action='store_true',
                   help='Use the Train20 schedule every 20 case updates')
    args = p.parse_args()
    if args.match_train20_budget and not (args.train_dataset and args.epochs * args.cases == 20000 and args.kl_anneal_epochs == 1000):
        p.error('Matching Train20 requires 20000 case updates and 1000 reference schedule epochs')
    if args.train_dataset:
        if args.cases not in (40, 80) or not args.confidence_cache:
            p.error('A custom split requires --cases 40 or 80, a separate confidence cache')
    if args.pure and args.kl_coef != 0:
        raise ValueError('--pure has no LLM prior; use --kl-coef 0')
    args.out.mkdir(exist_ok=True, parents=True)
    random.seed(46)
    torch.manual_seed(46)
    _, source, _, cfg, Env = setup(5, portable=True, confidence_cache=args.confidence_cache, dataset=args.train_dataset)
    data_module.SOURCE = source
    params = cfg['environment']
    train_rows = read(source/'split.json')['train'][:args.cases]
    if args.train_dataset and len(read(source/'split.json')['train']) != args.cases:
        raise ValueError('Requested case count differs from full training split')
    items = {row['name']: load(row) for row in train_rows}
    net = (FleetContextPolicy if args.pure else FleetContextKimPolicy)(**cfg['model']).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    checkpoint = args.out/'checkpoint.pt'
    protocol = {**vars(args), 'out': str(args.out), 'seed': 46, 'objective': [100, 1, 5], 'beta': BETA,
                'method': 'POMO shared baseline (concurrent env) + annealed KL(pi || softmax(guidance bias))'}
    if not args.match_train20_budget:
        protocol.pop('match_train20_budget')
    if not args.train_dataset:
        protocol.pop('train_dataset')
    else:
        protocol['sampling'] = 'full shuffled train split per epoch'
    if args.confidence_cache is None:
        protocol.pop('confidence_cache')
    else:
        import hashlib
        folder = Path(args.confidence_cache)
        protocol['confidence_cache'] = hashlib.sha256(b''.join(
            (folder/'train_cache'/(row['name']+'.json')).read_bytes()
            for row in read(source/'split.json')['train'])).hexdigest()
    if args.pure:
        protocol.update(beta=0., method='Pure RL: POMO shared baseline (concurrent env), no guidance')
    else:
        protocol.pop('pure')  # keeps checkpoints written before --pure existed resumable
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
    for epoch in range(state['epoch']+1, args.epochs+1):
        start = time.monotonic()
        names = list(items)
        random.shuffle(names)
        net.train()
        rows = []
        for index, name in enumerate(names):
            update_index = (epoch - 1) * len(names) + index
            schedule_epoch = 1 + update_index // 20 if args.match_train20_budget else epoch
            lam = args.kl_coef * max(0., 1 - (schedule_epoch - 1) / max(1, args.kl_anneal_epochs))
            for group in opt.param_groups:
                group['lr'] = 1e-4 * (1 - max(0, schedule_epoch - 500) * .9 / 500)
            net.new_customer_epsilon = .05 - .04 * min(1, (schedule_epoch - 1) / 999)
            env = Env(items[name][0], args.batch*args.rollouts, params, device='cuda')
            row, (pg, kl) = episode(net, env, items[name], args.batch, args.rollouts, args.amp,
                                    guided=not args.pure, kl_grad=lam > 0)
            loss = pg+lam*kl
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            skipped = not bool(torch.isfinite(norm))
            if skipped and not args.amp:
                raise RuntimeError('Nonfinite gradient without AMP')
            scaler.step(opt); scaler.update()
            row.update(kl_coef=lam, pg_loss=float(pg.detach()), grad_norm=None if skipped else float(norm),
                       step_skipped=skipped)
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
        print(f'epoch={epoch} lam={lam:.4f} reward={mean("reward"):.4f} best={mean("best_rollout_reward"):.4f} '
              f'vehicles={mean("vehicles"):.2f} late={mean("total_late"):.0f} unserved={mean("unserved"):.2f} '
              f'kl/step={mean("kl_per_guided_step"):.3f} sec={time.monotonic()-start:.1f}', flush=True)
    net.eval()
    with torch.no_grad():
        scores = {name: episode(net, Env(item[0], 1, params, device='cuda'), item, 1, 1, args.amp, train=False,
                                guided=not args.pure)[0]
                  for name, item in items.items()}
    write(args.out/'train_greedy.json', scores)
    write(args.out/'complete.json', dict(epochs=args.epochs, train_cases=len(items), protocol=protocol))


if __name__ == '__main__':
    main()
