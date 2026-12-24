"""Small statistics helpers: Wilson intervals, bootstrap quantiles, latency summaries."""

from __future__ import annotations

import numpy as np


def wilson(k, n, z: float = 1.96):
    """95% Wilson interval for k successes in n trials."""
    k, n = float(k), float(n)
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def latency_summary(ns, rng=None, boots: int = 200) -> dict:
    """Median, p99 and p99.9 in microseconds with 95% bootstrap intervals over shots."""
    x = np.asarray(ns, dtype=np.float64) / 1e3
    rng = rng or np.random.default_rng(0)
    qs = (0.5, 0.99, 0.999)
    point = np.quantile(x, qs)
    reps = np.array([np.quantile(x[rng.integers(0, len(x), len(x))], qs) for _ in range(boots)])
    lo, hi = np.quantile(reps, (0.025, 0.975), axis=0)
    out = {"n": len(x), "mean_us": float(x.mean())}
    for i, name in enumerate(("median", "p99", "p99.9")):
        out[f"{name}_us"] = float(point[i])
        out[f"{name}_lo_us"] = float(lo[i])
        out[f"{name}_hi_us"] = float(hi[i])
    return out
