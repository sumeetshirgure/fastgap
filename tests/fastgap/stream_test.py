"""CLAUDE.md §10: streaming decodes of long memories, compared with monolithic decodes.

All comparisons use integer internal units. ``gap_win`` may exceed the exact gap (§10.4); what must
hold on every shot is ``gap_win <= 2 W^c - eta * d_LR``.
"""

import functools

import numpy as np
import pymatching
import pytest
import stim

import fastgap
from fastgap import _cpp_fastgap
from fastgap_helpers import SHOTS, sample, surface_circuit, surface_dem

# Towers are several times larger than the d-round DEMs of the other tests.
STREAM_SHOTS = max(20, SHOTS // 10)


def make(task, d, p):
    return lambda rounds: surface_dem(task, d, p, rounds)


@functools.lru_cache(maxsize=None)
def index(task="rotated_memory_x", d=5, p=5e-3, block_rounds=None):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # deliberately small blocks have eta < 1
        return fastgap.StreamIndex.from_generator(make(task, d, p), d, block_rounds=block_rounds)


def check_tower(idx, task, d, p, rounds, shots, seed, workers=0):
    dem = surface_dem(task, d, p, rounds)
    dets, _ = sample(dem, shots, seed=seed)
    dec = fastgap.StreamDecoder(idx, num_gap_workers=workers, check=True)
    res = dec.decode_batch(dets, rounds)

    matching = pymatching.Matching.from_detector_error_model(dem)
    pred, weights = matching.decode_batch(dets, bit_packed_shots=True, return_weights=True)
    assert np.array_equal(res.weight, weights)
    exact = fastgap.exact_gap_batch(fastgap.GapIndex.from_dem(dem, strategy="boundary_only"), dets)
    assert np.array_equal(res.weight_int, exact.w_star_int)
    unique = exact.gap_int > 0  # otherwise both classes are equally good
    assert np.array_equal(res.prediction[unique], pred[unique])

    w_c = exact.w_star_int + exact.gap_int
    assert np.all(res.gap_win_int <= 2 * w_c - idx.eta_times_d_int)
    assert np.all(res.gap_win_int <= idx.d_lr_int)
    assert np.all(res.certified == (rounds <= 2 * idx.block_rounds))
    assert np.array_equal(res.windowed, ~res.certified)
    if rounds <= 2 * idx.block_rounds:
        assert np.all(res.gap_win_int <= exact.gap_int)
    return dets, res, exact


@pytest.mark.parametrize("task", ["rotated_memory_x", "rotated_memory_z"])
@pytest.mark.parametrize("d", [3, 5])
def test_default_blocks_against_exact_gap(task, d):
    p = 5e-3
    idx = index(task, d, p)
    b = idx.block_rounds
    assert idx.eta == 1.0
    for i, rounds in enumerate([idx.min_rounds, 2 * b, 2 * b + 1, 3 * b, 3 * b + 1, 5 * b + 2]):
        check_tower(idx, task, d, p, rounds, STREAM_SHOTS, seed=10 * d + i)


def test_larger_distance():
    idx = index("rotated_memory_x", 9, 2e-3)
    assert idx.block_rounds == 10 and idx.eta == 1.0
    for rounds in (20, 45):
        check_tower(idx, "rotated_memory_x", 9, 2e-3, rounds, max(20, STREAM_SHOTS // 5), seed=rounds, workers=2)


@pytest.mark.parametrize("d", [3, 5])
def test_small_blocks_miss_walks_but_keep_the_inequality(d):
    p = 1.2e-2 if d == 3 else 8e-3
    b = (d + 1) // 2
    idx = index("rotated_memory_x", d, p, b)
    assert idx.eta < 1
    rounds = 6 * b + 1
    dets, res, exact = check_tower(idx, "rotated_memory_x", d, p, rounds, STREAM_SHOTS, seed=77)
    r = fastgap.StreamDecoder(idx, 0)._run_batch(
        dets, rounds, pricing="exact", monolithic=idx.tower_index(rounds)._core)
    mono = r["monolithic"]["gap_lb"]
    assert np.all(mono <= exact.gap_int)
    assert np.all(r["gap_win"] >= mono)
    if STREAM_SHOTS >= 1000:
        assert np.any(r["gap_win"] > mono)


def test_block_height_does_not_depend_on_the_reference_height():
    for d, p in [(5, 1e-3), (7, 3e-3), (9, 3e-3)]:
        found = []
        for rounds in (2 * d, 6 * d):
            dem = surface_dem("rotated_memory_x", d, p, rounds)
            core = _cpp_fastgap.GapIndexCore.create_from_dem(str(dem), 0)
            coords = dem.get_detector_coordinates()
            layer_of = [int(coords[i][2]) for i in range(dem.num_detectors)]
            m = _cpp_fastgap.extend_crossing_costs(_cpp_fastgap.crossing_costs(core, layer_of, d), 4 * d + 1)
            found.append(next(b for b in range(1, 2 * d + 1) if _cpp_fastgap.eta_numerator(m, core.d_lr, b) >= core.d_lr))
        assert found[0] == found[1] == (10 if d == 9 else d)


def test_index_records_its_parameters():
    idx = index()
    c = idx.config
    assert (c["block_rounds"], c["eta"], c["d_lr_int"]) == (5, 1.0, idx.d_lr_int)
    assert c["w_perp"] == pytest.approx(idx.crossing_costs[1])
    assert 0 < c["w_perp"] < c["d_lr"]
    m = idx.crossing_costs_int
    assert m[0] == 0 and all(a <= b for a, b in zip(m, m[1:]))
    b = idx.block_rounds
    assert idx.eta_times_d_int == min(idx.d_lr_int, 2 * m[b + 1] - idx.d_lr_int, m[2 * b + 1] - idx.d_lr_int)
    # `auto` recognises the lattice, also for the variants.
    assert "face:t=max" in idx.landmarks["bulk"]
    # d_LR is that of an ordinary index.
    assert idx.d_lr == fastgap.GapIndex.from_dem(surface_dem("rotated_memory_x", 5, 5e-3, 12)).d_lr


def test_small_eta_warns():
    with pytest.warns(UserWarning):
        fastgap.StreamIndex.from_generator(make("rotated_memory_x", 5, 5e-3), 5, block_rounds=3)


def test_streaming_equals_batch():
    idx = index()
    rounds = 23
    dem = surface_dem("rotated_memory_x", 5, 5e-3, rounds)
    dets, _ = sample(dem, 30, seed=5)
    dense = np.unpackbits(dets, axis=1, bitorder="little")[:, :dem.num_detectors]
    offsets = idx.layer_offsets(rounds)
    assert offsets[-1] == dem.num_detectors
    dec = fastgap.StreamDecoder(idx, num_gap_workers=2)
    batch = dec.decode_batch(dets, rounds)
    for i, row in enumerate(dense):
        dec.begin()
        for t in range(rounds):
            layer = row[offsets[t]:offsets[t + 1]]
            if i % 2:
                dec.push_round(layer)
            else:
                dec.push_round(detection_events=np.flatnonzero(layer))
        assert dec.rounds_received == rounds
        assert dec.prefix().gap_win >= 0
        r = dec.finish(row[offsets[rounds]:])
        assert (r.gap_win_int, r.weight_int) == (batch.gap_win_int[i], batch.weight_int[i])
        assert np.array_equal(r.prediction, batch.prediction[i])
        assert (r.rounds, r.num_blocks, r.certified, r.windowed) == (rounds, 5, False, True)
        windows = dec.windows()
        assert len(windows) == 4 and all(w.done for w in windows)
        assert r.gap_win_int == min([idx.d_lr_int] + [w.gap_int for w in windows])
        assert len(dec.block_stats()) == 5
        one = dec.decode(row, rounds)
        assert one.gap_win_int == r.gap_win_int
        assert dec.decode(detection_events=np.flatnonzero(row), rounds=rounds).gap_win_int == r.gap_win_int


def test_workers_reruns_and_pruning_do_not_change_results():
    idx = index("rotated_memory_x", 3, 1.2e-2)
    rounds = 8 * idx.block_rounds + 1
    dets, _ = sample(surface_dem("rotated_memory_x", 3, 1.2e-2, rounds), min(300, STREAM_SHOTS), seed=6)
    want = fastgap.StreamDecoder(idx, 0).decode_batch(dets, rounds)
    assert want.num_reruns.sum() > 0
    for workers, fusion_core in ((1, False), (2, False), (4, False), (0, True), (2, True)):
        dec = fastgap.StreamDecoder(idx, workers, fusion_core=fusion_core)
        for options in ({}, {"shared_pruning": True}, {"debug_rerun_all": True, "debug_jitter_us": 30}):
            got = dec._run_batch(dets, rounds, **options)
            assert np.array_equal(got["gap_win"], want.gap_win_int)
            assert np.array_equal(got["w_star"], want.weight_int)
            assert not got["censored"].any()


def test_threshold():
    idx = index("rotated_memory_x", 3, 1.2e-2)
    rounds = 20
    dets, _ = sample(surface_dem("rotated_memory_x", 3, 1.2e-2, rounds), min(500, STREAM_SHOTS), seed=7)
    dec = fastgap.StreamDecoder(idx, 2)
    full = dec.decode_batch(dets, rounds)
    tau = float(np.median(full.gap_win))
    cut = dec.decode_batch(dets, rounds, threshold=tau)
    assert np.array_equal(cut.gap_win >= tau, full.gap_win >= tau)
    below = full.gap_win < tau
    assert np.array_equal(cut.gap_win_int[below], full.gap_win_int[below])
    assert not cut.censored[below].any()


def test_save_and_load(tmp_path):
    idx = index()
    path = tmp_path / "tower.json"
    idx.save(path)
    back = fastgap.StreamIndex.load(path)
    assert back.config == idx.config
    assert back.crossing_costs_int == idx.crossing_costs_int
    assert back.landmarks == idx.landmarks
    for rounds in (7, 23):  # a short tower, which needs an index of its own, and a tall one
        dets, _ = sample(surface_dem("rotated_memory_x", 5, 5e-3, rounds), 200, seed=8)
        a = fastgap.StreamDecoder(idx, 0).decode_batch(dets, rounds)
        b = fastgap.StreamDecoder(back, 0).decode_batch(dets, rounds)
        assert np.array_equal(a.gap_win_int, b.gap_win_int)
    path.write_text("{}")
    with pytest.raises(ValueError):
        fastgap.StreamIndex.load(path)


@pytest.mark.parametrize("strategy", ["boundary_only", "faces", "fps", "phenomenological"])
def test_strategies(strategy):
    idx = fastgap.StreamIndex.from_generator(make("rotated_memory_z", 3, 5e-3), 3, strategy=strategy, num_landmarks=6)
    check_tower(idx, "rotated_memory_z", 3, 5e-3, 14, 50, seed=9)


def test_rejects_noise_that_varies_in_time():
    def uneven(rounds):
        # One kind of noise in the first rounds and another one after them.
        weak, strong = (surface_circuit("rotated_memory_x", 3, p, rounds).flattened() for p in (1e-3, 2e-3))
        out, ticks = stim.Circuit(), 0
        for a, b in zip(weak, strong):
            ticks += a.name == "TICK"
            out.append(b if ticks > first_ticks else a)
        return out

    ticks_per_round = sum(c.name == "TICK" for c in surface_circuit("rotated_memory_x", 3, 1e-3, 9).flattened()) // 9
    first_ticks = 3 * ticks_per_round  # the 6-round reference sees both kinds
    with pytest.raises(ValueError, match="bulk"):
        fastgap.StreamIndex.from_generator(uneven, 3)
    first_ticks = 8 * ticks_per_round  # only the taller DEM does
    with pytest.raises(ValueError, match="same noise in every bulk round"):
        fastgap.StreamIndex.from_generator(uneven, 3)


def test_input_errors():
    idx = index()
    dec = fastgap.StreamDecoder(idx, 1)
    n = idx.num_detectors(20)
    with pytest.raises(ValueError):
        dec.decode(np.zeros(n + 1, dtype=np.uint8), 20)
    with pytest.raises(ValueError):
        dec.decode(detection_events=[n], rounds=20)
    with pytest.raises(ValueError):
        dec.decode(detection_events=[3, 3], rounds=20)
    with pytest.raises(ValueError):
        dec.decode(detection_events=[], rounds=1)
    with pytest.raises(ValueError):
        dec.decode(np.zeros(n, dtype=np.uint8), 20, threshold=-1.0)
    dec.begin()
    with pytest.raises(ValueError):
        dec.push_round(np.zeros(5, dtype=np.uint8))
    with pytest.raises(ValueError):
        dec.push_round(detection_events=[10 ** 6])
    with pytest.raises(ValueError):
        fastgap.StreamIndex.from_generator(lambda r: stim.DetectorErrorModel("error(0.1) D0 L0"), 3)
    r = dec.decode(np.zeros(n, dtype=np.uint8), 20)
    assert r.gap_win_int == idx.d_lr_int and r.weight_int == 0
