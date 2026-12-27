"""E1 sampler: Gidney's desaturation sampler plus fastgap's lower bound on the same shots.

``FastgapDesaturationSampler`` is a sinter sampler (name ``fastgap_desaturation``):

    PYTHONPATH=. sinter collect --custom_decoders experiments.msc.sampler:sinter_samplers \\
        --decoders fastgap_desaturation ...

``Pipeline`` is what our own collector uses, because it needs per-shot rows and fixed seeds. Both
share every step.
"""

from __future__ import annotations

import collections
import json
import sys
import time
from functools import cached_property

import numpy as np
import sinter
import stim

import fastgap
from experiments.common.provenance import RAW, fastgap_commit, sha
from experiments.common.records import check_soundness
from experiments.msc.configs import CULTIV, HEADLINE, Config
from experiments.msc.landmarks import GraftedCorners, cultivation_meta

if str(CULTIV / "src") not in sys.path:
    sys.path.insert(0, str(CULTIV / "src"))
from cultiv._decoding._desaturation_sampler import CompiledDesaturationSampler  # noqa: E402

SAMPLE_BATCH = 1 << 16  # part of the seeding: changing it changes the shots


def circuit_dem(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """The DEM sinter builds for a task without one. These circuits have errors that do not
    decompose, so sinter falls back to the undecomposed DEM, which is what the published
    statistics were collected with (DesaturationSampler does its own decomposition)."""
    try:
        return circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    except ValueError:
        return circuit.detector_error_model(approximate_disjoint_errors=True)


class Pipeline:
    def __init__(self, task: sinter.Task, metadata: dict | None = None):
        circuit = task.circuit
        if task.detector_error_model is None:
            task = sinter.Task(circuit=circuit, detector_error_model=circuit_dem(circuit),
                               json_metadata=task.json_metadata)
        self.published = CompiledDesaturationSampler.from_task(task)
        self.gap_dem = self.published.gap_dem
        self.discard_mask = self.published._discard_mask
        self.metadata = metadata or {}
        self.meta = cultivation_meta(circuit.num_detectors, self.gap_dem)

    @staticmethod
    def for_config(config: Config) -> "Pipeline":
        circuit = stim.Circuit.from_file(config.circuit_path())
        return Pipeline(sinter.Task(circuit=circuit), {
            "id": config.id, "circuit_type": config.circuit_type, "d1": config.d1, "d2": config.d2,
            "r1": config.r1, "r2": config.r2, "p": config.p, "noise": "uniform", "basis": "Y",
            "circuit_sha256": sha(str(circuit)),
        })

    # ------------------------------------------------------------------ index

    def build_index(self, strategy: str, k: int) -> fastgap.GapIndex:
        """from_gap_dem asserts that the edges, weights and normalising constant equal those of
        PyMatching's own graph for gap_dem."""
        meta = dict(self.meta, num_landmarks=k)
        if strategy == "greedy_cover":
            meta["hop_pairs"] = self.hop_pairs
        strat = GraftedCorners() if strategy == "grafted_corners" else strategy
        return fastgap.GapIndex.from_gap_dem(self.gap_dem, strategy=strat, num_landmarks=max(k, 1), meta=meta)

    @cached_property
    def index(self) -> fastgap.GapIndex:
        return self.build_index(*HEADLINE)

    @cached_property
    def decoder(self) -> fastgap.GapDecoder:
        return fastgap.GapDecoder(self.index)

    @cached_property
    def hop_pairs(self) -> list:
        """Hops of real walks, from shots that no experiment run uses (seed 1)."""
        dets, _, _ = next(self.sample(400_000, seed=1))
        dense = np.unpackbits(dets[:2000], axis=1, bitorder="little")[:, : self.index.num_detectors]
        return [(a, b) for row in dense for a, b, _, _ in self.decoder.decode(row, keep_walk=True).walk
                if a >= 0 and b >= 0]

    def config_hash(self) -> str:
        """Hash of circuit, noise, rounds, DEM, index and fastgap commit (experiments.md §0.2)."""
        return sha({**self.metadata, "dem_sha256": sha(str(self.gap_dem)),
                    "index_hash": self.index.strategy_hash, "fastgap_commit": fastgap_commit()})[:16]

    # ------------------------------------------------------------------ shots

    def sample(self, shots: int, seed: int | None):
        """Yields (kept detection events, actual observable, shot ids), postselection applied."""
        sampler = self.published.gap_circuit.compile_detector_sampler(seed=seed)
        done = 0
        while done < shots:
            dets, obs = sampler.sample(SAMPLE_BATCH, separate_observables=True, bit_packed=True)
            n = min(SAMPLE_BATCH, shots - done)
            keep = np.flatnonzero(~np.any(dets[:n] & self.discard_mask, axis=1))
            yield dets[keep], obs[keep, 0], done + keep
            done += n

    def kept(self, count: int, seed: int):
        """The first ``count`` kept shots of a seed, as (events, observable)."""
        dets, obs, n = [], [], 0
        for d, o, _ in self.sample(1 << 40, seed):
            dets.append(d)
            obs.append(o)
            n += len(d)
            if n >= count:
                return np.concatenate(dets)[:count], np.concatenate(obs)[:count]

    def decode(self, dets, obs, upper_bound: bool = True, check_published: bool = False):
        """(fastgap result, exact result, fail) for kept shots, with all per-shot assertions."""
        res = self.decoder.decode_batch(dets, upper_bound=upper_bound)
        exact = fastgap.exact_gap_batch(self.index, dets)
        check_soundness(res.gap_lb_int, exact.gap_int)
        pred = exact.prediction.reshape(-1)
        differ = res.prediction.reshape(-1) != pred
        assert not np.any(differ & (exact.gap_int != 0)), "prediction differs from the exact decode without a tie"
        assert np.array_equal(res.weight_int, exact.w_star_int), "W* differs from the exact decode"
        if check_published:
            ppred, pgap = self.published._decode_batch_overwrite_last_byte(dets.copy())
            assert np.allclose(pgap, fastgap.GapIndex.to_db(exact.gap), rtol=0, atol=1e-6)
            assert not np.any((ppred != pred) & (exact.gap_int != 0))
        return res, exact, (pred ^ obs).astype(np.int8)


def rounded_db(gap_db) -> np.ndarray:
    """dB bin, rounded as in the published sampler. Rounding is monotone, so lb <= exact holds
    for the bins too."""
    return np.rint(gap_db).astype(np.int64)


def joint_counts(exact_db, lb_db, fail) -> collections.Counter:
    keys = np.stack([np.asarray(fail, dtype=np.int64), rounded_db(exact_db), rounded_db(lb_db)], axis=1)
    rows, counts = np.unique(keys, axis=0, return_counts=True)
    return collections.Counter({
        f"{'E' if f else 'C'}{e}:{l}": int(c) for (f, e, l), c in zip(rows.tolist(), counts.tolist())})


class CompiledFastgapDesaturationSampler(sinter.CompiledSampler):
    def __init__(self, task: sinter.Task):
        self.pipeline = Pipeline(task)

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        t0 = time.monotonic()
        kept = errors = 0
        counts: collections.Counter = collections.Counter()
        for dets, obs, _ in self.pipeline.sample(suggested_shots, seed=None):
            if not len(dets):
                continue
            res, exact, fail = self.pipeline.decode(dets, obs, upper_bound=False)
            counts += joint_counts(fastgap.GapIndex.to_db(exact.gap), res.gap_lb_db, fail)
            kept += len(dets)
            errors += int(fail.sum())
        return sinter.AnonTaskStats(shots=suggested_shots, errors=errors, discards=suggested_shots - kept,
                                    seconds=time.monotonic() - t0, custom_counts=counts)


class FastgapDesaturationSampler(sinter.Sampler):
    def compiled_sampler_for_task(self, task: sinter.Task) -> CompiledFastgapDesaturationSampler:
        return CompiledFastgapDesaturationSampler(task)


def sinter_samplers() -> dict:
    return {"fastgap_desaturation": FastgapDesaturationSampler()}


def raw_dir(config_hash: str):
    return RAW / "msc" / config_hash


def write_index_config(pipeline: Pipeline, path) -> dict:
    from experiments.common.provenance import git_commit, machine, write_json

    idx = pipeline.index
    info = {
        "config": pipeline.config_hash(), **pipeline.metadata,
        "dem_sha256": sha(str(pipeline.gap_dem)), "fastgap_commit": fastgap_commit(),
        "cultivation_commit": git_commit(CULTIV), "machine": machine(),
        "num_detectors": idx.num_detectors, "postselected_detectors": len(pipeline.published.postselected_detectors),
        "normalising_constant": idx.normalising_constant, "d_lr_db": idx.to_db(idx.d_lr),
        "index_hash": idx.strategy_hash, "index_memory": idx.memory_report(),
        "landmarks": [{"label": l.label, "size": len(l.nodes)} for l in idx.landmarks],
        "sample_batch": SAMPLE_BATCH,
    }
    write_json(path, json.loads(json.dumps(info)))
    return info
