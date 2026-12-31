import math
import torch
from experiments.concurrent_fleet_v8.env import TensorFleetEnv as ReferenceEnv


from functools import lru_cache
from pathlib import Path
import json
from stochastic_arc_times import ArcRealization

TRAVEL = Path(__file__).resolve().parents[3]/'travel'

@lru_cache(maxsize=1)
def travel_index():
    manifest = json.loads((TRAVEL/'manifest.json').read_bytes())
    assert manifest['scope']=='daily-v1' and manifest['cv']==0.2 and len(manifest['scenarios'])==160
    return {r['name']:r for r in manifest['scenarios']}

@lru_cache(maxsize=160)
def scenario_draw(name):
    row = travel_index()[name]
    draw = ArcRealization.load(TRAVEL/row['matrix'])
    assert draw.seed==row['seed'] and draw.cv==0.2
    if __import__('os').environ.get('RC101_FAST_CV') == '0':
        return ArcRealization.generate(101, draw.seed, 0.)
    return draw

class TensorFleetEnv(ReferenceEnv):
    def __init__(self, *args, travel_realization=None, **kwargs):
        super().__init__(*args, **kwargs)
        if travel_realization is None:
            travel_realization = scenario_draw(self.inst['name'])
        self._arc_factors = None
        self.travel_time_cv = 0.
        self.stochastic_seed = None
        if travel_realization is not None:
            factors = torch.as_tensor(travel_realization.factors, dtype=self.base.dtype, device=self.device)
            if factors.shape != self.base.shape or not torch.isfinite(factors).all() or not (factors > 0).all():
                raise ValueError('Invalid scenario travel factors')
            self._arc_factors = factors
            self.travel_time_cv = travel_realization.cv
            self.stochastic_seed = travel_realization.seed
        self.dispatch_open = torch.ones(self.count, dtype=torch.bool, device=self.device)
        self.pending = torch.full_like(self.status, -1)
        self.dispatch_end_time = torch.full_like(self.time, -1)
        self.prebook_count = torch.zeros_like(self.k)
        # Demands and each vehicle's capacity are normalized to capacity=1.
        # Tolerance matches the environment's existing capacity comparisons.
        self.minimum_dispatch_vehicles = max(0, math.ceil(float(self.demand[1:].double().sum()) - 1e-5))
        if self.params.get('require_dispatch_capacity', False):
            if self.minimum_dispatch_vehicles > self.v or bool((self.demand[1:] > 1. + 1e-5).any()):
                raise ValueError('Instance cannot satisfy dispatch capacity with the available fleet')

    @property
    def done(self):
        retired = ((self.status == 0) | (self.status == 4)).all(1)
        return retired & ~self.dispatch_open

    def frame(self):
        if 'pair_frame' in self._state_cache:
            return self._state_cache['pair_frame']
        active_dispatch = self.dispatch_open & ~self.done
        # Dispatch is irreversible. Sentinel -1 distinguishes a closed batch
        # from an open batch with zero vehicles at the initial decision.
        if not getattr(self, 'routing_only', False):
            width = int(self.k.masked_fill(~active_dispatch, -1).max())
            self.routing_only = width < 0
            q = max(1, width)
        else:
            q = 1
        slots = torch.arange(q, device=self.device)[None].expand(self.count, -1)
        selected, ready, _ = self.next_vehicle()
        vehicles = torch.where(active_dispatch[:, None], slots, selected[:, None])
        status = self.status.gather(1, vehicles)
        is_pending = active_dispatch[:, None] & ((status == 1) | (status == 2))
        nodes = torch.where(is_pending, self.target.gather(1, vehicles), self.node.gather(1, vehicles))
        loads = self.load.gather(1, vehicles)
        free = self.customer == 0
        old = free[:, None, :] & (self.demand[None, None, :] <= loads[:, :, None] + 1e-5)
        old[:, :, 0] = True
        available = torch.where(active_dispatch[:, None], (status > 0) & (status < 4),
                                ready[:, None] & (slots == 0))
        old &= available[:, :, None] & ~self.done[:, None, None]
        if self.params.get('protect_last_service_vehicle', False):
            # A returning vehicle cannot be replaced after dispatch closes.
            servicing = ((self.status == 1) | (self.status == 2) | (self.status == 3))
            servicing &= ~((self.status == 1) & (self.target == 0))
            can_serve = servicing[:, :, None] & free[:, None, :]
            can_serve &= self.demand[None, None, :] <= self.load[:, :, None] + 1e-5
            can_serve[:, :, 0] = False
            sole_provider = can_serve & (can_serve.sum(1)[:, None, :] == 1)
            protect = sole_provider.any(2).gather(1, vehicles)
            protect &= ~self.dispatch_open[:, None]
            old[:, :, 0] &= ~protect
        new = free[:, 1:] & (self.demand[None, 1:] <= 1. + 1e-5)
        new &= (active_dispatch & (self.time == 0) & (self.k < self.v))[:, None]
        if self.params.get('require_dispatch_capacity', False):
            # Any existing-vehicle action ends dispatch. Block ALL of them,
            # not merely depot actions, until the demand lower bound is met.
            must_dispatch = active_dispatch & (self.k < self.minimum_dispatch_vehicles)
            old &= ~must_dispatch[:, None, None]
        frame = dict(node=nodes, load=loads, time=self.time / self.horizon,
                     vehicles=vehicles, prebook=is_pending,
                     mask=torch.cat([new, old.flatten(1)], 1))
        self._state_cache['pair_frame'] = frame
        return frame

    def mask(self):
        return self.frame()['mask']

    def decode_action(self, action, frame=None):
        frame = self.frame() if frame is None else frame
        new = action < self.n
        pair = (action - self.n).clamp(min=0)
        slot = pair // (self.n + 1)
        vehicle = torch.where(new, self.k, frame['vehicles'][self.ids, slot])
        dest = torch.where(new, action + 1, pair % (self.n + 1))
        return new, vehicle.clamp(max=self.v - 1), dest

    def _depart(self, rows, vehicles, dest, charged=False):
        idx = (rows, vehicles)
        origin = self.node[idx]
        base = self.base[origin, dest]
        now = self.time[rows]
        mult = torch.ones_like(now)
        for start, end, value, zone in self.true_events:
            affected = (now >= start) & (now < end) & (zone[origin] | zone[dest])
            mult = torch.where(affected, mult.clamp(min=value), mult)
        realized_base = base if self._arc_factors is None else base * self._arc_factors[origin, dest]
        duration = realized_base * mult
        self.target[idx] = dest
        self.status[idx] = 1
        self.departure[idx] = now
        self.arc[idx] = duration
        self.arc_base[idx] = base
        self.arrival[idx] = now + duration
        if getattr(self, 'decision_trace', None) is not None:
            self.decision_trace.departure(self, rows, vehicles, dest, mult)
        self.available[idx] = torch.maximum(now + duration, self.open[dest]) + self.service[dest]
        if not charged:
            self.load[idx] -= torch.where(dest > 0, self.demand[dest], 0.)
        self.customer[rows, dest] = torch.where(dest > 0, 1, self.customer[rows, dest])
        self._state_cache.clear()

    def _settle(self):
        # Process committed departures at their own service completion time,
        # including those earlier than another vehicle's next policy decision.
        for _ in range(4 * self.n + 4 * self.v + 16):
            self._process()
            auto = (self.status == 3) & (self.pending >= 0)
            if bool(auto.any()):
                rows, vehicles = auto.nonzero(as_tuple=True)
                dest = self.pending[rows, vehicles].clone()
                self.pending[rows, vehicles] = -1
                self._depart(rows, vehicles, dest, charged=True)
                continue
            free = (self.customer[:, 1:] == 0).any(1)
            close = self.dispatch_open & ((self.k >= self.v) | ~free)
            self.dispatch_open &= ~close
            self.dispatch_end_time = torch.where(close, self.time, self.dispatch_end_time)
            self._state_cache.clear()
            ready = (self.status == 3).any(1)
            advance = ~self.dispatch_open & ~self.done & ~ready
            if not bool(advance.any()):
                return
            moving_customer = ((self.status == 1) | (self.status == 2)) & (self.target != 0)
            completion = self.available.masked_fill(~moving_customer, torch.inf).amin(1)
            returns = self.arrival.masked_fill((self.status != 1) | (self.target != 0), torch.inf).amin(1)
            next_time = torch.minimum(completion, returns)
            if not bool((~advance | torch.isfinite(next_time)).all()):
                raise RuntimeError('No event for live rollout')
            self.time = torch.where(advance, next_time, self.time)
            self.first_positive = torch.where((self.first_positive < 0) & (self.time > 0),
                                              self.time, self.first_positive)
        raise RuntimeError('Event loop did not settle')

    def step(self, action, validate=False):
        live = ~self.done
        if validate and not bool((self.mask()[self.ids, action] | ~live).all()):
            raise ValueError('Invalid pair action')
        new, vehicle, dest = self.decode_action(action)
        self._before_move(new, vehicle, dest, live)
        closing = live & ~new & self.dispatch_open
        self.dispatch_open &= ~closing
        self.dispatch_end_time = torch.where(closing, self.time, self.dispatch_end_time)
        defer = closing & (self.status[self.ids, vehicle] != 3)
        rows = defer.nonzero(as_tuple=True)[0]
        v = vehicle[rows]
        d = dest[rows]
        self.pending[rows, v] = d
        self.load[rows, v] -= torch.where(d > 0, self.demand[d], 0.)
        self.customer[rows, d] = torch.where(d > 0, 1, self.customer[rows, d])
        self.prebook_count += defer.long()
        self.k += (new & live).long()
        self.last_vehicle = vehicle
        immediate = live & ~defer
        go = immediate.nonzero(as_tuple=True)[0]
        self._depart(go, vehicle[go], dest[go])
        self._settle()
        self._after_move(new, vehicle, dest, live)

    def _before_move(self, new, vehicle, dest, live):
        pass

    def _after_move(self, new, vehicle, dest, live):
        pass

    def metrics(self):
        return dict(super().metrics(), prebook_count=self.prebook_count,
                    dispatch_end_time=self.dispatch_end_time)
