"""Tests of the E1 harness. Run from the repository root: pytest experiments/msc"""

import numpy as np
import pytest
import sinter
import stim

import fastgap
from experiments.msc.configs import CONFIGS, CULTIV
from experiments.msc.sampler import Pipeline, joint_counts, sinter_samplers

pytestmark = pytest.mark.skipif(not CULTIV.exists(), reason="needs extern/magic-state-cultivation")


@pytest.fixture(scope="module", params=list(CONFIGS))
def pipe(request):
    return Pipeline.for_config(CONFIGS[request.param])


def test_every_kept_shot_is_sound_and_matches_the_published_sampler(pipe):
    dets, obs = pipe.kept(2000, seed=3)
    res, exact, _ = pipe.decode(dets, obs, check_published=True)
    assert np.all(~res.walk_simple | (res.gap_ub_int >= exact.gap_int))


def test_decoder_invariants(pipe):
    dets, _ = pipe.kept(200, seed=4)
    checked = fastgap.GapDecoder(pipe.index, check=True).decode_batch(dets, upper_bound=True)
    assert np.array_equal(checked.gap_lb_int, pipe.decoder.decode_batch(dets).gap_lb_int)


def test_seeded_sampling_is_reproducible(pipe):
    a, b = (next(pipe.sample(100_000, seed=9)) for _ in range(2))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_joint_counts():
    c = joint_counts([10.4, 10.4, 3.0], [9.6, 9.6, 3.0], [0, 0, 1])
    assert c == {"C10:10": 2, "E3:3": 1}


def test_sinter_sampler():
    cfg = CONFIGS["C3-1e-3"]
    task = sinter.Task(circuit=stim.Circuit.from_file(cfg.circuit_path()))
    s = sinter_samplers()["fastgap_desaturation"].compiled_sampler_for_task(task).sample(5000)
    assert s.shots == 5000 and 0.4 < s.discards / s.shots < 0.52
    assert sum(s.custom_counts.values()) == s.shots - s.discards
    assert sum(v for k, v in s.custom_counts.items() if k[0] == "E") == s.errors
