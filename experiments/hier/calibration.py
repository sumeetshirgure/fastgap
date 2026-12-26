"""Per-estimator calibration: soft value -> prior failure probability (experiments.md §3.4, §0.3).

One rule for every estimator, fitted on the calibration half only:
  - bins are 0.5 dB wide; neighbouring bins are merged from below until each holds MIN_SHOTS shots;
  - a bin with at least MIN_FAILS failures gets its empirical failure rate;
  - a sparser bin gets the Rao-Blackwellised rate E[pi(gap_exact) | bin], pi(x) = 1 / (1 + e^x),
    which may use the exact gap because calibration is offline.
"""

from __future__ import annotations

import numpy as np

BIN_DB = 0.5
MIN_SHOTS = 200
MIN_FAILS = 50
FLOOR = 1e-12


def fit(value_db, fail, pi):
    """Returns (upper bin edges, prior per bin, whether the bin uses the empirical rate)."""
    b = np.floor(np.maximum(value_db, 0) / BIN_DB).astype(np.int64)
    size = b.max() + 1
    shots, fails, mass = (np.bincount(b, w, size) for w in (None, fail, pi))
    edges, prior, empirical = [], [], []
    s = f = r = 0.0
    for i in range(size):
        s, f, r = s + shots[i], f + fails[i], r + mass[i]
        if s >= MIN_SHOTS or i == size - 1:
            use = f >= MIN_FAILS
            edges.append((i + 1) * BIN_DB)
            prior.append(np.clip((f if use else r) / max(s, 1), FLOOR, 1 - FLOOR))
            empirical.append(bool(use))
            s = f = r = 0.0
    return np.array(edges), np.array(prior), np.array(empirical)


def apply(value_db, edges, prior):
    return prior[np.minimum(np.searchsorted(edges, np.maximum(value_db, 0), side="right"), len(prior) - 1)]


def information(prior, fail) -> float:
    """Mean log loss in bits of the calibrated prior on held-out records (lower is better)."""
    return float(-np.mean(np.where(fail > 0, np.log2(prior), np.log2(1 - prior))))
