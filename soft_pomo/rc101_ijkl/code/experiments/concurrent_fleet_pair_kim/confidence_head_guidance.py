"""NEW-only bias for group heads during dispatch, then legacy Kim routing."""
import math
import torch
from experiments.concurrent_fleet_pair.policy import mix_new_customers
from experiments.concurrent_fleet_pair_kim.run import GuidedPolicy


class ConfidenceHeadGuidedPolicy(GuidedPolicy):
    # Independent of env.guidance.beta, which controls subsequent routing.
    # Heads are fixed from each group's confidence available at t=0.
    new_head_beta = 5.0
    gate = 'both'
    new_rule = 'continuous'

    def dispatch_weights(self, guidance):
        scores = guidance.initial.sum(0)
        if self.new_rule == 'continuous':
            return scores
        if self.new_rule == 'flat':
            scores[1:] = 1.
            return scores
        if self.new_rule != 'top2':
            raise ValueError(self.new_rule)
        weights = torch.zeros_like(scores)
        for group in guidance.groups:
            ids = torch.tensor(group, device=scores.device)
            order = scores[ids].argsort(descending=True, stable=True)
            weights[ids[order[:2]]] = 1.
        return weights

    def encode_events(self, inst, public, batch_size=1):
        self.first_report = min((float(e['revealed_at_min']) for e in public), default=math.inf)
        return super().encode_events(inst, public, batch_size=batch_size)

    def probabilities(self, frame, starts, encodings, env):
        # Same per-rollout mask for acting, tracking and the KL regularizer.
        disclosed = env.time >= self.first_report
        if self.gate == 'new':
            disclosed = disclosed | ~env.dispatch_open
        elif self.gate == 'routing':
            disclosed = disclosed | env.dispatch_open
        env.allow_guidance = disclosed
        if not hasattr(env, 'dispatch_weights'):
            env.dispatch_weights = self.dispatch_weights(env.guidance)
        beta = float(self.new_head_beta)
        if not math.isfinite(beta) or beta < 0:
            raise ValueError('new_head_beta must be finite and nonnegative')
        epsilon = self.new_customer_epsilon
        self.new_customer_epsilon = 0.
        try:
            # Legacy Kim: no existing-pair bias during dispatch; normal
            # anchor-group confidence after dispatch has closed.
            base = super().probabilities(frame, starts, encodings, env)
        finally:
            self.new_customer_epsilon = epsilon
        if beta and not getattr(env, '_new_head_bias_finished', False):
            active = env.dispatch_open & ~env.done & env.allow_guidance
            if bool(active.any()):
                bias = torch.zeros_like(base)
                bias[:, :env.n] = active[:, None] * env.dispatch_weights[None, 1:] * beta
                bias = bias.masked_fill(base == 0, 0.)
                # Already assigned heads stay masked; never promote runner-up.
                if getattr(env, "decision_trace", None) is not None:
                    env.decision_trace.bias += bias.detach().index_select(0, env.decision_trace.indices)
                weighted = base * (bias-bias.max(1, keepdim=True).values).exp()
                adjusted = weighted / weighted.sum(1, keepdim=True)
                base = torch.where(active[:, None], adjusted, base)
            else:
                # Dispatch cannot reopen. Avoid subsequent NEW-bias work/syncs.
                env._new_head_bias_finished = True
        if getattr(env, 'decision_trace', None) is not None:
            env.decision_trace.guided_probs = base.detach().index_select(0, env.decision_trace.indices)
        return mix_new_customers(base, frame['mask'], env.n,
                                 epsilon if self.training else 0.)
