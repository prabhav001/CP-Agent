"""pass@k and confidence intervals."""

from math import comb

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate that at least one of k samples is correct, given c of n were."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n} c={c} k={k}")
    # comb(n - c, k) is 0 when fewer than k samples were wrong, giving 1.0.
    return 1.0 - comb(n - c, k) / comb(n, k)


def bootstrap_ci(per_problem, resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean, resampling problems (not samples)."""
    values = np.asarray(per_problem, dtype=float)
    if values.size == 0:
        raise ValueError("no problems")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, (resamples, values.size))
    low, high = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)
