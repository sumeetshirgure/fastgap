import numpy as np
import pytest

from experiments.yoke.outer import (
    NS, at_least_two, hard_misblame, logical_error_rate, misblame_given_failure, monte_carlo)


def plan_formula(p1, q, n):
    """1 - P_succ exactly as written in experiments.md §2.3."""
    p_f = p1.sum()
    q_gt = q.sum() - np.cumsum(q)
    q_ge = q_gt + q
    with np.errstate(invalid="ignore", divide="ignore"):
        bracket = np.where(q > 0, (q_ge**n - q_gt**n) / q, n * q_gt ** (n - 1))
    return 1 - (1 - p_f) ** n - np.sum(p1 * bracket)


@pytest.mark.parametrize("n", NS)
def test_matches_the_formula_of_the_plan(n):
    rng = np.random.default_rng(n)
    for values in (1, 3, 40):
        p1, q = rng.random(values) * (rng.random(values) < 0.8) + 1e-3, rng.random(values) * (rng.random(values) < 0.8)
        q[-1] += 0.1
        s = (p1.sum() * 5 + q.sum())
        p1, q = p1 / s * 5, q / s
        ours = logical_error_rate(p1.sum(), misblame_given_failure(p1, q, n), n)
        assert ours == pytest.approx(plan_formula(p1, q, n), rel=1e-9)


def test_monte_carlo_with_ties():
    rng = np.random.default_rng(0)
    value = rng.integers(0, 6, 50_000)
    fail = (rng.random(50_000) < 0.25 / (1 + value)).astype(np.int8)
    p1, q = (np.bincount(value[fail == f], minlength=6) / 50_000 for f in (1, 0))
    for n in (2, 4, 8):
        mis = misblame_given_failure(p1, q, n)
        bad, single, misblamed = monte_carlo(fail, value, n, 400_000, rng)
        p = logical_error_rate(p1.sum(), mis, n)
        assert abs(bad / 400_000 - p) < 5 * np.sqrt(p / 400_000)
        assert abs(misblamed / single - mis) < 5 * np.sqrt(mis / single)


def test_constant_value_is_the_hard_reference():
    for n in NS:
        assert misblame_given_failure(np.array([0.1]), np.array([0.9]), n) == pytest.approx(hard_misblame(n))


def test_small_rates():
    assert at_least_two(1e-9, 2) == pytest.approx(1e-18)
    p1, q = np.array([1e-9, 0.0]), np.array([1e-9, 1 - 2e-9])
    assert misblame_given_failure(p1, q, 2) == pytest.approx(0.5e-9, rel=1e-3)
