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


def prior_kl(probs, env, alpha=0., uniform=False):
    """Per-row KL(pi || softmax(b)) over legal actions, and the guided-row mask."""
    if uniform:
        mask=env.frame()['mask']
        n=mask.sum(1).clamp_min(1)
        p=probs.float()
        kl=(p*p.clamp_min(1e-38).log()).sum(1)+n.float().log()
        live=(n>1)&~env.done
        return torch.where(live,kl,torch.zeros_like(kl)),live
    s = observe(env, True)
    mask = s['mask'].clone()
    mask[:, 0] |= ~mask.any(1)
    b = action_bias(s, BETA, alpha).float().masked_fill(~mask, -torch.inf)
    legal_b = b.masked_fill(~mask, 0)
    guided = (legal_b.amax(1) > legal_b.masked_fill(~mask, torch.inf).amin(1)) & ~env.done
    guided = guided & env.allow_guidance
    log_prior = b.log_softmax(1)
    p = probs.float()
    # Not xlogy: its gradient at p=0 (illegal actions) is -inf and turns into NaN.
    positive = mask & (p > 0)
    log_p = torch.where(positive, p.clamp_min(1e-38).log(), torch.zeros_like(p))
    kl = (p*(log_p-log_prior.masked_fill(~mask, 0))).sum(1)
    return torch.where(guided, kl, torch.zeros_like(kl)), guided


def episode(net, env, item, batch, rollouts, amp=True, train=True, guided=True, kl_grad=True, trace=None, coef=0.):
    """kl_grad=False (lambda=0): KL is still logged but kept out of the autograd graph."""
    inst, public = item
    if trace is not None:
        trace.attach(env,public)
    starts, enc = net.encode_events(inst, public, batch_size=batch)
    logps, kls, guided_steps = [], [], 0
    with torch.autocast('cuda', enabled=amp):
        for step in range(600):
            if bool(env.done.all()):
                break
            frame = env.frame()
            live = ~env.done
            if net.variant=='klonly' and guided:
                env.allow_guidance=(env.time>=net.first_report)|~env.dispatch_open
                probs=FleetContextPolicy.probabilities(net,frame,starts,enc,env)
                if trace is not None:trace.bias=torch.zeros_like(trace.raw)
            else:
                probs = net.probabilities(frame, starts, enc, env)
            with torch.no_grad():
                action = probs.multinomial(1).squeeze(1) if train else probs.argmax(1)
            if train:
                selected = probs[env.ids, action]
                logps.append(torch.where(live, selected, 1.).float().log())
                if guided or net.variant=='uniform':
                    with torch.set_grad_enabled(kl_grad):
                        kl, guided_rows = prior_kl(probs,env,net.cross_group_alpha,net.variant=='uniform')
                    kls.append(kl)
                    guided_steps += int(guided_rows.sum())
                else:
                    kls.append(torch.zeros(env.count, device=env.device))
            if trace is not None:
                trace.decision(env,frame,probs,action,step+1,guided,getattr(net,'cross_group_alpha',0.))
            env.step(action, validate=True)
        else:
            raise RuntimeError('Exceeded max_steps')
    m = env.metrics()
    out = {k: float(m[k].float().mean()) for k in ('reward', 'vehicles', 'travel_time', 'total_late', 'unserved')}
    if not train:
        if trace is not None: trace.finish(env)
        return out, None
    reward = m['reward'].float().reshape(batch, rollouts)
    shifted = reward-reward[:, :1]
    advantage = shifted-shifted.mean(1, keepdim=True)
    advantage = advantage/advantage.std(1, keepdim=True).clamp(min=1e-6)
    log_prob = torch.stack(logps, 1).sum(1).reshape(batch, rollouts)
    kl = torch.stack(kls, 1).sum(1)
    if trace is not None: trace.finish(env,advantage,log_prob,kl,coef)
    out.update(best_rollout_reward=float(reward.max(1).values.mean()),
               kl_per_trajectory=float(kl.detach().mean()),
               kl_per_guided_step=float(kl.detach().sum()/max(1, guided_steps)),
               guided_steps_per_rollout=guided_steps/env.count)
    return out, (-(advantage*log_prob).mean(), kl.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--kl-coef', type=float, required=True)
    p.add_argument('--cross-group-alpha', type=float, default=0.)
    p.add_argument('--late',type=float,required=True,choices=(2.5,5,10))
    p.add_argument('--trace-scenario', action='append', default=[], help='Repeat for selected training scenarios')
    p.add_argument('--trace-groups', help='Optional group labels for unguided rollout analysis')
    p.add_argument('--trace-rows', type=int, nargs='+', default=[0], help='Flattened batch-copy/rollout indices')
    p.add_argument('--snapshot-every', type=int, default=0, help='Archive epoch 0, intervals and final actor')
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
    p.add_argument('--draws-per-scenario', type=int, default=0)
    p.add_argument('--gate',choices=['always','new'],default='always')
    p.add_argument('--variant',required=True,choices=['soft','uniform','klonly','split'])
    args = p.parse_args()
    if not 0 <= args.draws_per_scenario <= args.epochs:
        p.error('Invalid draw pool size')
    if args.draws_per_scenario:
        from stochastic_arc_times import training_draw

    if not 0 <= args.cross_group_alpha <= 1 or (args.pure and args.cross_group_alpha):
        p.error('Cross-group alpha must be in [0,1] and zero for Pure')
    if args.match_train20_budget and not (args.train_dataset and args.epochs * args.cases == 20000 and args.kl_anneal_epochs == 1000):
        p.error('Matching Train20 requires 20000 case updates and 1000 reference schedule epochs')
    if args.train_dataset:
        if args.cases not in (40, 80, 160) or (not args.pure and not args.confidence_cache):
            p.error('A custom split requires --cases 40 or 80, a separate confidence cache')
    if args.pure != (args.variant=='uniform'):
        raise ValueError('--pure has no LLM prior; use --kl-coef 0')
    args.out.mkdir(exist_ok=True, parents=True)
    random.seed(46)
    torch.manual_seed(46)
    if args.pure and args.train_dataset:
        from experiments.concurrent_fleet_pair.env import TensorFleetEnv as Env
        source = Path(args.train_dataset)
        cfg = read(Path(__file__).resolve().parents[2]/'experiment_inputs/fleet_context/config_l5.json')
    else:
        _, source, _, cfg, Env = setup(5, portable=True, confidence_cache=args.confidence_cache, dataset=args.train_dataset)
    data_module.SOURCE = source
    params = dict(cfg['environment'],late_penalty=args.late)
    train_rows = read(source/'split.json')['train'][:args.cases]
    if args.train_dataset and len(read(source/'split.json')['train']) != args.cases:
        raise ValueError('Requested case count differs from full training split')
    items = {row['name']: load(row) for row in train_rows}
    if set(args.trace_scenario)-items.keys() or not all(0<=r<args.batch*args.rollouts for r in args.trace_rows):
        p.error('Invalid trace scenario or rollout row')
    if len(set(args.trace_rows))!=len(args.trace_rows) or args.snapshot_every<0:
        p.error('Duplicate trace rows or negative snapshot interval')
    net = (FleetContextPolicy if args.pure else FleetContextKimPolicy)(**cfg['model']).cuda()
    net.variant=args.variant
    net.gate=args.gate
    net.cross_group_alpha = args.cross_group_alpha
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    checkpoint = args.out/'checkpoint.pt'
    protocol = {**vars(args), 'out': str(args.out), 'seed': 46, 'objective': [100, 1, args.late], 'beta': BETA,
                'method': 'POMO shared baseline (concurrent env) + annealed KL(pi || softmax(guidance bias))'}
    protocol['travel_time_cv']=0.2
    protocol['travel_time_mean']=1.
    protocol['travel_seed_master']=2026121601
    protocol['scope']='daily-v1'
    if protocol.pop('draws_per_scenario'):
        protocol['draws_per_scenario'] = args.draws_per_scenario
        protocol['training_draw'] = 'train-epoch-v1'
    if not args.match_train20_budget:
        protocol.pop('match_train20_budget')
    if not args.cross_group_alpha:
        protocol.pop('cross_group_alpha')
    for field in ('trace_scenario','trace_rows','snapshot_every','trace_groups'):
        protocol.pop(field)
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
    protocol['method']={'klonly':'B prior KL, no action bias','uniform':'Pure, uniform KL on all nontrivial steps','soft':'B soft group action and KL','split':'B group NEW, priority 2.5 plus group 2.5 for routing and KL'}[args.variant]
    from dual_scores import weights
    protocol['method']='B dual-score factorial'
    protocol['routing_weights']=[2.5*v for v in weights()]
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
    def snapshot(epoch):
        directory=args.out/'checkpoints'
        directory.mkdir(exist_ok=True)
        path=directory/f'epoch_{epoch:04}.pt'
        torch.save(dict(model=net.state_dict(),protocol=protocol,epoch=epoch),path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    if args.snapshot_every and state['epoch']==0:
        snapshot(0)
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
            draw = training_draw(name, epoch, args.draws_per_scenario) if args.draws_per_scenario else None
            opts = dict(travel_realization=draw) if draw is not None else {}
            env = Env(items[name][0], args.batch*args.rollouts, params, device='cuda', **opts)
            trace=None
            if name in args.trace_scenario:
                from .tracking import DecisionTrace
                groups=read(Path(args.confidence_cache)/'groups.json') if args.confidence_cache else (read(Path(args.trace_groups)) if args.trace_groups else None)
                trace=DecisionTrace(args.out/'tracking',args.out.name,46,epoch,name,args.rollouts,args.trace_rows,groups=groups)
            row, (pg, kl) = episode(net, env, items[name], args.batch, args.rollouts, args.amp,
                                    guided=not args.pure, kl_grad=lam > 0,trace=trace,coef=lam)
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
            if draw is not None:
                row.update(stochastic_seed=draw.seed, daily_factor=float(draw.factors[0,1]))
            rows.append(row)
        state['epoch'] = epoch
        write(args.out/f'epochs/{epoch:04}.json', dict(epoch=epoch, cases=dict(zip(names, rows)),
              seconds=time.monotonic()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(dict(protocol=protocol, model=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        state=state, python_rng=random.getstate(), rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()), tmp)
        tmp.replace(checkpoint)
        if args.snapshot_every and (epoch%args.snapshot_every==0 or epoch==args.epochs):
            snapshot(epoch)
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
    if (args.pure or args.variant=='klonly') and args.train_dataset:
        from experiments.concurrent_fleet_pair.env import TensorFleetEnv as TestEnv
        if args.variant=='klonly':
            bare=FleetContextPolicy(**cfg['model']).cuda().eval();bare.load_state_dict(net.state_dict());bare.variant='test';net=bare
        test = read(source/'split.json')['test']
        assert len({r['name'] for r in test}) == 80
        with torch.inference_mode():
            results = []
            for row in test:
                item = load(row)
                from .tracking import DecisionTrace
                trace=DecisionTrace(args.out/'test_tracking',args.out.name,46,250,row['name'],1,groups=read(Path(args.train_dataset).parent/'groups.json'))
                metrics, _ = episode(net, TestEnv(item[0], 1, params, device='cuda'), item, 1, 1,
                                     args.amp, train=False, guided=False,trace=trace)
                results.append(dict(name=row['name'], **metrics))
            write(args.out/'test80/results.json', results)
    write(args.out/'complete.json', dict(epochs=args.epochs, train_cases=len(items), protocol=protocol))


if __name__ == '__main__':
    main()
