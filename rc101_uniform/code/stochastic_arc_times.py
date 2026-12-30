"""Private, scenario-wide daily times. Public nominal inputs live separately."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np


@dataclass(frozen=True)
class ArcRealization:
    seed: int
    cv: float
    factors: np.ndarray

    @classmethod
    def generate(cls, n, seed, cv):
        if not np.isfinite(cv) or cv < 0:
            raise ValueError('CV must be finite and nonnegative')
        variance = np.log1p(cv ** 2)
        rng = np.random.default_rng(seed)
        factors = np.full((n, n), rng.lognormal(-variance / 2, np.sqrt(variance)))
        np.fill_diagonal(factors, 1.)
        return cls(seed, cv, factors)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(int(data['seed']), float(data['cv']), data['factors'])

    def save(self, path, base):
        np.savez_compressed(path, seed=np.int64(self.seed), cv=self.cv,
                            factors=self.factors, realized_base=base*self.factors)


def scenario_seed(master, split, name):
    key = f'daily-travel-v1/{master}/{split}/{name}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') >> 1


def training_draw(name, epoch, draws, master=2026121601):
    """Independent of policy RNG, shuffling, batch size and restart position."""
    if epoch < 1:
        raise ValueError("Training epochs start at 1")
    if draws < 1: raise ValueError("Empty draw pool")
    slot = (epoch - 1) % draws + 1
    seed = scenario_seed(master, f"train-epoch-v1/{slot}", name)
    return ArcRealization.generate(101, seed, 0.2)
