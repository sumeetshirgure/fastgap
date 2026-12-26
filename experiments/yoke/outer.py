"""E2 stage 2: the iceberg outer code [[n, n-2, 2]] with one perfect yoke check, semi-analytically
(experiments.md §2.3).

Patches are i.i.d. The outer code succeeds iff no patch failed, or exactly one failed and it wins the
minimum of the soft values (ties are broken uniformly at random). Hence

    p_L(n) = P(at least 2 patches fail) + n p_f (1 - p_f)^(n-1) * misblame(n),
    misblame(n) = sum_g P1(g)/p_f * mean over x in [F_<(g), F_<=(g)] of 1 - (1 - x)^(n-1),

where F is the distribution of the soft value of an innocent patch. This equals the formula of §2.3
(the mean over x is its bracket term), but computes the small number p_L directly rather than as a
difference from 1.
"""

from __future__ import annotations

import numpy as np

NS = (2, 4, 8, 16, 32, 64)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)  # exact for polynomials up to degree 63
_NODES, _WEIGHTS = (_NODES + 1) / 2, _WEIGHTS / 2


def misblame_given_failure(p1, q, n: int) -> float:
    """`p1`, `q`: mass of failed and innocent patches on the sorted distinct soft values (any scale)."""
    keep = p1 > 0
    q = np.asarray(q, dtype=np.float64)
    hi = np.cumsum(q)
    total = hi[-1]
    lo, width = (hi - q)[keep] / total, q[keep] / total
    w = p1[keep] / p1[keep].sum()

    def f(x):
        return -np.expm1((n - 1) * np.log1p(-np.minimum(x, 1 - 1e-16)))

    out = np.zeros(len(lo))
    narrow = width < 1e-6  # relative error of the midpoint rule below ~(n * width)^2
    out[narrow] = f(lo[narrow] + width[narrow] / 2)
    out[~narrow] = f(lo[~narrow, None] + width[~narrow, None] * _NODES) @ _WEIGHTS
    return float(out @ w)


def at_least_two(p_f: float, n: int) -> float:
    """P(at least 2 of n fail), without cancellation."""
    from scipy.stats import binom
    return float(binom.sf(1, n, p_f))


def logical_error_rate(p_f: float, misblame: float, n: int) -> float:
    return at_least_two(p_f, n) + n * p_f * np.exp((n - 1) * np.log1p(-p_f)) * misblame


def hard_misblame(n: int) -> float:
    return (n - 1) / n


def pi_fail(gap_nats):
    """Rao-Blackwell weight 1 / (1 + e^gap)."""
    return 1 / (1 + np.exp(np.minimum(gap_nats, 700)))


def monte_carlo(fail, value, n: int, trials: int, rng, batch: int = 200_000):
    """Direct outer simulation: (logical failures, single-failure trials, misblamed ones)."""
    out = np.zeros(3, dtype=np.int64)
    for start in range(0, trials, batch):
        k = min(batch, trials - start)
        i = rng.integers(0, len(fail), (k, n))
        e, g = fail[i], value[i]
        ties = g == g.min(axis=1, keepdims=True)
        blamed = np.argmax(ties * rng.random((k, n)), axis=1)
        fired = e.sum(axis=1) % 2 == 1
        residual = e.copy()
        residual[np.flatnonzero(fired), blamed[fired]] ^= 1
        single = e.sum(axis=1) == 1
        bad = residual.any(axis=1)
        out += [bad.sum(), single.sum(), (bad & single).sum()]
    return out
