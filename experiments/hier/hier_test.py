import ctypes

import numpy as np
import pytest

from experiments.hier.bp import decode, library, run_trials
from experiments.hier.qclp import check_matrices, distance_upper_bound, logical_z, rank, report
from experiments.hier.window import geometry


def test_code_parameters():
    r = report()  # also asserts commutation and the logical basis
    assert (r["n"], r["k"], r["m_z"]) == (1054, 140, 465)
    assert r["hz_row_weights"] == [8] and r["cnot_layers"] == 8
    assert 18 <= distance_upper_bound(25, seed=1) <= 30


def test_window_length():
    assert [geometry(d)["T_swap"] for d in (5, 7)] == [4560, 6384]
    assert geometry(7)["T_derived"] == 6392 and geometry(7)["grid_side"] == 39


def test_bp_is_exact_on_a_tree():
    rng = np.random.default_rng(1)
    h = np.array([[1, 1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1, 1]], dtype=np.uint8)
    errors = (np.arange(128)[:, None] >> np.arange(7)) & 1
    for _ in range(20):
        p = rng.uniform(0.01, 0.45, 7)
        s = rng.integers(0, 2, 3)
        w = np.prod(np.where(errors, p, 1 - p), axis=1) * np.all(errors @ h.T % 2 == s, axis=1)
        marginal = w @ errors / w.sum()
        _, _, post = decode(h, np.log((1 - p) / p), s, max_iter=10, stop=False)
        assert 1 / (1 + np.exp(post)) == pytest.approx(marginal, rel=1e-9)


def test_vectorised_functions():
    x = np.concatenate([np.linspace(-45, 45, 100_001), np.logspace(-12, 1, 1000)])
    th, ath = np.zeros_like(x), np.zeros_like(x)
    library().bp_functions(len(x), *(a.ctypes.data_as(ctypes.c_void_p) for a in (x, th, ath)))
    c = np.clip(x, -40, 40)
    assert np.max(np.abs(th - np.tanh(c / 2))) < 1e-14
    want = 2 * np.arctanh(np.clip(np.tanh(c / 2), -(1 - 1e-15), 1 - 1e-15))
    inner = np.abs(x) < 20
    assert np.max(np.abs(ath - want)[inner]) < 1e-6 and np.max(np.abs(ath - want)[np.abs(x) < 5]) < 1e-12


def test_perfect_priors_never_fail_and_trials_add_up():
    rng = np.random.default_rng(2)
    fail = (rng.random(5000) < 0.1).astype(np.uint8)
    out = run_trials(fail, [np.where(fail, 1 - 1e-6, 1e-6), np.full(5000, 0.1)], 300, seed=3)
    assert out["good"][0, 0] == 300 and out["joint"].sum() == 300
    failed = 300 - out["good"].sum(axis=1)
    assert failed[1] == out["joint"][2] + out["joint"][3] and failed[0] == 0
    assert abs(out["inner_fails"] / (300 * 1054) - fail.mean()) < 0.005


def test_failure_check_matches_the_code():
    """A logical X operator is invisible to H_Z but flagged by the Z logicals; a stabiliser is not."""
    hx, hz = check_matrices()
    assert not np.any(logical_z().astype(int) @ hx[7] % 2)
    assert rank(np.vstack([hx, logical_z()[:1]])) == rank(hx) + 1
