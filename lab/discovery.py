"""Multiple testing in a controlled world with no true discoveries."""

import numpy as np
import pandas as pd


def step_up(pvalues, level: float = 0.05) -> np.ndarray:
    """Benjamini–Hochberg rejection mask. Last axis indexes one hypothesis family."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim == 0 or p.size == 0 or not (0 < level < 1):
        raise ValueError("Need a nonempty family and a level between zero and one")
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("p-values must be finite and within [0, 1]")
    m = p.shape[-1]
    ordered = np.sort(p, axis=-1)
    passing = ordered <= np.arange(1, m + 1) * level / m
    boundary = np.where(passing, ordered, -1.0).max(axis=-1, keepdims=True)
    return p <= boundary


def null_trials(seed: int, trials: int = 6000, level: float = 0.05) -> pd.DataFrame:
    """Each row compares methods on *identical* families of independent null p-values."""
    if type(trials) is not int or trials < 1:
        raise ValueError("Expected a positive number of repetitions")
    sizes = (1, 4, 12, 24, 48)
    draws = np.random.default_rng(seed).random((trials, max(sizes)))
    rows = []
    for m in sizes:
        p = draws[:, :m]
        raw_rate = (p <= level).any(axis=1).mean()
        bh_rate = step_up(p, level).any(axis=1).mean()
        rows.append((m, raw_rate, bh_rate, 1 - (1 - level) ** m))
    return pd.DataFrame(rows, columns=["tests", "raw", "bh", "theory"]).set_index("tests")
