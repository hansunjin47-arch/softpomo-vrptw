"""NEW-only bias for group heads during dispatch, then legacy Kim routing."""
import math
import torch
from experiments.concurrent_fleet_pair.policy import mix_new_customers
from experiments.concurrent_fleet_pair_kim.run import GuidedPolicy


class ConfidenceHeadGuidedPolicy(GuidedPolicy):
    # Independent of env.guidance.beta, which controls subsequent routing.
    # Heads are fixed from each group's confidence available at t=0.
    new_head_beta = 5.0

    gate='always'
    def encode_events(self, inst, public, batch_size=1):
        self.first_report=min((float(e['revealed_at_min']) for e in public),default=math.inf)
        return super().encode_events(inst,public,batch_size=batch_size)

    def probabilities(self, frame, starts, encodings, env):
        env.allow_guidance = (env.time >= self.first_report) | ((self.gate=='new') & ~env.dispatch_open) | (self.gate=='always')
        beta = float(self.new_head_beta)
        if not math.isfinite(beta) or beta < 0:
            raise ValueError('new_head_beta must be finite and nonnegative')
        epsilon = self.new_customer_epsilon
        self.new_customer_epsilon = 0.
        try:
            # Legacy Kim: no existing-pair bias during dispatch; normal
            # anchor-group confidence after dispatch has closed.
            base = super().probabilities(frame, starts, encodings, env)
            if self.training and getattr(self,'variant',None)=='raw_uniform':
                env.entropy_probs=mix_new_customers(env.unbiased_probs,frame['mask'],env.n,epsilon)
                del env.unbiased_probs
        finally:
            self.new_customer_epsilon = epsilon
        if beta and not getattr(env, '_new_head_bias_finished', False):
            active = env.dispatch_open & ~env.done & env.allow_guidance
            if bool(active.any()):
                heads = env.guidance.new_head_slots
                bias = torch.zeros_like(base)
                bias.scatter_(1, heads, active[:, None].to(base.dtype).expand_as(heads) * beta)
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
        if getattr(env,'routing_only',False):
            return base
        return mix_new_customers(base, frame['mask'], env.n,
                                 epsilon if self.training else 0.)
