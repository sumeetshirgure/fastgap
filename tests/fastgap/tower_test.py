"""fastgap.TowerDecoder: windowed gaps of towers whose noise varies in time, checked against
monolithic decodes as in CLAUDE.md §10.8. All comparisons use integer internal units."""

import functools

import numpy as np
import pymatching
import pytest
import stim

import fastgap
from fastgap_helpers import SHOTS

TOWER_SHOTS = max(20, SHOTS // 50)


def parts(d, p, task="rotated_memory_z"):
    c = stim.Circuit.generated(
        f"surface_code:{task}", distance=d, rounds=9, after_clifford_depolarization=p,
        before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
    i = next(i for i, op in enumerate(c) if isinstance(op, stim.CircuitRepeatBlock))
    return c[:i], c[i].body_copy(), c[i + 1:]


def mixed_circuit(d, quiet, loud, loud_rounds, rounds):
    """Round 0 and the readout are quiet; rounds in `loud_rounds` have noise `loud`."""
    head, body, tail = parts(d, quiet)
    loud_body = parts(d, loud)[1]
    for t in range(1, rounds):
        head += loud_body if t in loud_rounds else body
    return head + tail


@functools.lru_cache(maxsize=None)
def tower(d, quiet, loud, loud_rounds, rounds, block_rounds):
    c = mixed_circuit(d, quiet, loud, loud_rounds, rounds)
    return c, fastgap.TowerDecoder(c.detector_error_model(decompose_errors=True), block_rounds, check=True)


CASES = [
    (3, 5e-3, 5e-2, (7, 20), 31, 3),
    (5, 3e-3, 3e-2, (6, 17, 28), 37, 5),
    (5, 3e-3, 3e-2, (6, 17, 28), 37, 2),  # eta < 1: walks are missed often
]


@pytest.mark.parametrize("case", CASES)
def test_against_monolithic(case):
    d, quiet, loud, _, rounds, b = case
    c, dec = tower(*case)
    dem = c.detector_error_model(decompose_errors=True)
    ref = mixed_circuit(d, quiet, loud, (d,), 2 * d).detector_error_model(decompose_errors=True)
    choice = fastgap.choose_block_rounds(ref, d)
    assert choice.d_lr_int == dec.d_lr_int and choice.normalising_constant == dec.normalising_constant
    assert choice.eta == 1.0
    m = choice.crossing_costs_int
    eta_d = min(dec.d_lr_int, 2 * m[b + 1] - dec.d_lr_int, m[2 * b + 1] - dec.d_lr_int)
    assert (eta_d == dec.d_lr_int) == (b >= choice.block_rounds)

    dets = c.compile_detector_sampler(seed=5).sample(TOWER_SHOTS, bit_packed=True)
    res = dec.decode_batch(dets)
    pred, weights = pymatching.Matching.from_detector_error_model(dem).decode_batch(
        dets, bit_packed_shots=True, return_weights=True)
    exact = fastgap.exact_gap_batch(dec.tower, dets)
    assert np.array_equal(res.weight, weights)
    assert np.array_equal(res.weight_int, exact.w_star_int)
    unique = exact.gap_int > 0
    assert np.array_equal(res.prediction[unique], pred[unique])
    assert np.all(res.gap_win_int <= 2 * (exact.w_star_int + exact.gap_int) - eta_d)
    assert np.all(res.gap_win_int <= dec.d_lr_int)

    # Same decode, hence the same duals: the windows only drop walks, and landmarks only lower prices.
    windowed = dec.decode_batch(dets, pricing="exact").gap_win_int
    mono = fastgap.GapDecoder(dec.tower).decode_batch(dets, pricing="exact").gap_lb_int
    assert np.all(mono <= exact.gap_int)
    assert np.all(windowed >= mono)
    assert np.all(res.gap_win_int <= windowed)
    if TOWER_SHOTS >= 1000 and b == 2:
        assert np.any(windowed > mono)


def test_one_window_is_the_certified_bound():
    d, rounds = 5, 10
    c = mixed_circuit(d, 3e-3, 3e-2, (4,), rounds)
    dem = c.detector_error_model(decompose_errors=True)
    dec = fastgap.TowerDecoder(dem, 5, check=True)
    assert len(dec.windows) == 1
    dets = c.compile_detector_sampler(seed=6).sample(TOWER_SHOTS, bit_packed=True)
    single = fastgap.GapDecoder(fastgap.GapIndex.from_dem(dem, strategy="faces_corners")).decode_batch(dets)
    assert np.array_equal(dec.decode_batch(dets).gap_win_int, single.gap_lb_int)
    assert np.all(single.gap_lb_int <= fastgap.exact_gap_batch(dec.tower, dets).gap_int)


def test_agrees_with_streaming_on_uniform_noise():
    d, p, rounds = 5, 4e-3, 43

    def dem(r):
        return mixed_circuit(d, p, p, (), r).detector_error_model(decompose_errors=True)

    index = fastgap.StreamIndex.from_generator(dem, d, strategy="faces_corners")
    dec = fastgap.TowerDecoder(dem(rounds), index.block_rounds, check=True)
    assert dec.d_lr_int == index.d_lr_int
    assert len(dec.indices) < len(dec.windows)  # bulk windows share one index
    dets = mixed_circuit(d, p, p, (), rounds).compile_detector_sampler(seed=7).sample(TOWER_SHOTS, bit_packed=True)
    a, b = dec.decode_batch(dets), fastgap.StreamDecoder(index, 0).decode_batch(dets, rounds)
    assert np.array_equal(a.weight_int, b.weight_int)
    # Optimal duals are not unique, so single shots may differ, but not many.
    assert np.mean(a.gap_win_int == b.gap_win_int) > 0.9


def test_too_little_padding_is_refused():
    c = mixed_circuit(5, 3e-3, 3e-2, (12,), 30)
    with pytest.raises(ValueError, match="padding|slice"):
        fastgap.TowerDecoder(c.detector_error_model(decompose_errors=True), 5, padding=0)


@pytest.mark.parametrize("fan_out", [2, 3, 16, 10_000])
def test_exact_baseline_with_a_spread_hub_is_identical(fan_out):
    circuits = [mixed_circuit(5, 3e-3, 3e-2, (6, 17, 28), 37), mixed_circuit(3, 1.2e-2, 1.2e-2, (), 25)]
    for i, c in enumerate(circuits):
        idx = fastgap.GapIndex.from_dem(c.detector_error_model(decompose_errors=True), strategy="boundary_only")
        dets = c.compile_detector_sampler(seed=i).sample(TOWER_SHOTS, bit_packed=True)
        a = fastgap.exact_gap_batch(idx, dets)
        b = fastgap.exact_gap_batch(idx, dets, fan_out=fan_out)
        for name in ("w_star_int", "gap_int", "prediction"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), name
    with pytest.raises(ValueError):
        fastgap.exact_gap_batch(idx, dets, fan_out=1)


@pytest.mark.parametrize("case", CASES + [(3, 1.5e-2, 1.5e-2, (), 40, 3), (5, 8e-3, 4e-2, (10, 20), 31, 5)])
def test_certified_gap_equals_the_two_decode_gap(case):
    c, dec = tower(*case)
    dets = c.compile_detector_sampler(seed=9).sample(TOWER_SHOTS, bit_packed=True)
    res = dec.decode_batch(dets, certify_gap=True)
    exact = fastgap.exact_gap_batch(dec.tower, dets).gap_int
    known = res.gap_exact_int >= 0
    assert np.array_equal(res.gap_exact_int[known], exact[known])
    assert np.mean(known) > 0.999
    assert np.array_equal(res.gap_win_int, dec.decode_batch(dets).gap_win_int)
