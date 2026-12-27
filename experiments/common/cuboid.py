"""Inner level of E2 and E3 (experiments.md §0.4): surface-code cuboids and their per-shot records.

A record is (shot_id, num_defects, fail, gap_exact_int, gap_lb_int, windowed). It drops these
columns of §0.2:
  - the dB columns: dB = 10 log10(e) * int / normalising_constant (stored in config.json);
  - the timing columns: latency plays no role in E2 and E3;
  - gap_ub, num_blossoms and the walk flags: the streaming decoder does not report them.
For windowed cuboids (T > 2B) `gap_lb_int` holds gap_win, which is NOT a certified lower bound.
"""

from __future__ import annotations

import functools
import json
import multiprocessing as mp
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import stim

import fastgap
from experiments.common.provenance import RAW, fastgap_commit, machine, sha, write_json
from experiments.common.records import check_soundness

DB = 10 * np.log10(np.e)
STRATEGY = "faces_corners"


class WindowInequalityError(AssertionError):
    """gap_win > 2 W^c - eta d_LR on some shot (CLAUDE.md §10.4). Stop and investigate."""


def memory_circuit(d: int, rounds: int, p: float) -> stim.Circuit:
    """Rotated Z-memory, uniform circuit-level noise: the one generator of both experiments."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=rounds, after_clifford_depolarization=p,
        before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)


@dataclass(frozen=True)
class Cuboid:
    exp: str  # "yoke" or "hier"
    d: int
    p: float
    rounds: int
    seed: int  # chunk c samples with seed * 10**6 + c
    chunk_shots: int
    method: str = "tower"  # "tower" (TowerPipeline) or "stream" (StreamPipeline)

    @property
    def id(self) -> str:
        return f"d{self.d}-T{self.rounds}-p{self.p:g}"

    def circuit(self) -> stim.Circuit:
        return memory_circuit(self.d, self.rounds, self.p)

    def build(self):
        return (TowerPipeline if self.method == "tower" else StreamPipeline)(self)

    def reference(self) -> stim.Circuit:
        """The 2d-round reference of CLAUDE.md §10.4, for B_min."""
        return memory_circuit(self.d, 2 * self.d, self.p)

    def describe(self) -> dict:
        return {"circuit": "surface_code:rotated_memory_z, all four noise arguments = p", "rounds": self.rounds}


class StreamPipeline:
    """gap_win from fastgap.StreamDecoder and the exact gap from two PyMatching decodes."""

    def __init__(self, cfg: Cuboid):
        self.cfg = cfg
        circuit = cfg.circuit()
        dem = circuit.detector_error_model(decompose_errors=True)
        self.sampler_of = lambda seed: circuit.compile_detector_sampler(seed=seed)
        self.index = fastgap.StreamIndex.from_generator(
            lambda r: memory_circuit(cfg.d, r, cfg.p), cfg.d, strategy=STRATEGY)
        self.exact = fastgap.GapIndex.from_dem(dem, strategy="boundary_only")
        assert self.exact.normalising_constant == self.index.normalising_constant
        assert int(self.exact._core.d_lr) == self.index.d_lr_int
        self.decoder = fastgap.StreamDecoder(self.index, num_gap_workers=0)
        self.eta_d = self.index.eta_times_d_int
        self.info = {
            **self.index.config, "strategy": STRATEGY, "landmarks": self.index.landmarks,
            "windowed": cfg.rounds > 2 * self.index.block_rounds,
            "method": "stream", "exact_method": "two-decode baseline", **cfg.describe(), "dem_sha256": sha(str(dem)), "num_detectors": dem.num_detectors,
        }

    def clone(self):
        raise NotImplementedError("use processes")

    def decode(self, dets, pricing="index"):
        """(prediction, W*, gap_win or gap_lb, exact gap, number of defects), and counters."""
        r = self.decoder.decode_batch(dets, self.cfg.rounds, pricing=pricing)
        exact = fastgap.exact_gap_batch(self.exact, dets)
        if not np.array_equal(r.weight_int, exact.w_star_int):
            raise AssertionError("W* differs between fastgap and the exact baseline")
        return (r.prediction[:, 0], r.weight_int, r.gap_win_int, exact.gap_int.astype(np.int64), r.num_defects), {}


class TowerPipeline:
    """gap_win and the exact gap from fastgap.TowerDecoder: one decode, one dual state.

    The exact gap comes from `certify_gap` (NOTES.md): equal lower and upper bounds, or else branch and
    bound. Shots where its budget runs out get the two-decode baseline. The baseline also decodes the first CROSS_CHECK shots of every chunk, and the
    integers must agree."""

    CROSS_CHECK = 20
    FAN_OUT = 16

    def __init__(self, cfg):
        self.cfg = cfg
        circuit = cfg.circuit()
        dem = circuit.detector_error_model(decompose_errors=True)
        choice = fastgap.choose_block_rounds(cfg.reference().detector_error_model(decompose_errors=True), cfg.d)
        self.sampler_of = lambda seed: circuit.compile_detector_sampler(seed=seed)
        self.decoder = fastgap.TowerDecoder(dem, choice.block_rounds, strategy=STRATEGY)
        self.exact = self.decoder.tower
        if (choice.d_lr_int, choice.normalising_constant) != (self.decoder.d_lr_int, self.decoder.normalising_constant):
            raise AssertionError("the reference DEM does not describe the tower")
        self.eta_d = choice.eta_times_d_int
        nc = choice.normalising_constant
        self.info = {
            "method": "tower", "exact_method": "certified by equal bounds, else two-decode baseline",
            **cfg.describe(), "block_rounds": choice.block_rounds, "eta": choice.eta, "eta_times_d_int": self.eta_d,
            "d_lr_int": choice.d_lr_int, "d_lr": choice.d_lr_int / nc, "w_perp": choice.crossing_costs_int[1] / nc,
            "normalising_constant": nc, "strategy": STRATEGY, "halo_layers": self.decoder.halo_layers,
            "padding": self.decoder.padding, "num_window_indices": len(self.decoder.indices),
            "windowed": len(self.decoder.windows) > 1, "dem_sha256": sha(str(dem)), "num_detectors": dem.num_detectors,
        }

    def clone(self):
        """For another thread: shares the indices, but no decoder state."""
        out = object.__new__(TowerPipeline)
        out.__dict__.update(self.__dict__)
        out.decoder = self.decoder.clone()
        out.exact = fastgap.GapIndex(self.exact._core)  # has its own cache of baseline decoders
        return out

    def decode(self, dets, pricing="index"):
        r = self.decoder.decode_batch(dets, pricing=pricing, certify_gap=True)
        exact = np.array(r.gap_exact_int, dtype=np.int64)
        unresolved = exact < 0
        rows = np.flatnonzero(unresolved | (np.arange(len(dets)) < self.CROSS_CHECK))
        if len(rows):
            base = fastgap.exact_gap_batch(self.exact, dets[rows], fan_out=self.FAN_OUT)
            g = base.gap_int.astype(np.int64)
            if not np.array_equal(base.w_star_int, r.weight_int[rows]):
                raise AssertionError("W* differs between fastgap and the exact baseline")
            if not np.array_equal(g[~unresolved[rows]], exact[rows][~unresolved[rows]]):
                raise AssertionError("a certified gap differs from the two-decode gap")
            exact[rows] = g
        stats = {"two_decode_fallback": int(unresolved.sum()), "cross_checked": int((~unresolved[rows]).sum())}
        return (r.prediction[:, 0], r.weight_int, r.gap_win_int, exact, r.num_defects), stats


def config_info(pipe) -> dict:
    cfg = pipe.cfg
    key = {"exp": cfg.exp, "d": cfg.d, "p": cfg.p, "rounds": cfg.rounds, "seed": cfg.seed,
           "chunk_shots": cfg.chunk_shots, "index": pipe.info, "fastgap": fastgap_commit(), "stim": stim.__version__}
    return {**key, "config": sha(key)[:16]}


def raw_dir(cfg) -> Path:
    return RAW / cfg.exp / cfg.id


@functools.lru_cache(maxsize=1)
def _pipeline(cfg):
    return cfg.build()


def sample_records(pipe, shots: int, seed: int) -> tuple[dict, dict]:
    """Records of `shots` shots, and the counters of the per-shot checks (§0.3, §0.4)."""
    dets, obs = pipe.sampler_of(seed).sample(shots, separate_observables=True, bit_packed=True)
    (pred, w_star, gap, g_ex, ndef), extra = pipe.decode(dets)
    w_ex, gap = w_star.astype(np.int64), gap.astype(np.int64)
    slack = 2 * (w_ex + g_ex) - pipe.eta_d - gap
    if slack.min() < 0:
        raise WindowInequalityError(f"{int((slack < 0).sum())} shots, first {np.flatnonzero(slack < 0)[:5]}")
    windowed = pipe.info["windowed"]
    if not windowed:
        check_soundness(gap, g_ex)
    excess = gap - g_ex
    fail = (np.asarray(pred).astype(np.uint8) ^ (obs[:, 0] & 1)).astype(np.int8)
    cols = {"num_defects": np.asarray(ndef, dtype=np.int32), "fail": fail, "gap_exact_int": g_ex, "gap_lb_int": gap,
            "windowed": np.full(shots, windowed)}
    stats = {"shots": shots, "fails": int(fail.sum()), "equal": int((excess == 0).sum()), "ties": int((g_ex == 0).sum()),
             "excess_count": int((excess > 0).sum()), "excess_ints": np.sort(excess[excess > 0])[::-1][:50].tolist(),
             "inequality_violations": 0, **extra}
    return cols, stats


def run_chunk(cfg, chunk, pipe=None):
    out = raw_dir(cfg)
    done = out / f"chunk-{chunk:05d}.json"
    if done.exists():
        return cfg.id, json.loads(done.read_text())["shots"]
    t0 = time.time()
    seed = cfg.seed * 10**6 + chunk
    cols, stats = sample_records(pipe or _pipeline(cfg), cfg.chunk_shots, seed)
    ids = np.arange(cfg.chunk_shots, dtype=np.int64) + chunk * cfg.chunk_shots
    tmp = done.with_suffix(".tmp-pq")
    pq.write_table(pa.table({"shot_id": ids, **cols}), tmp, compression="zstd")
    tmp.replace(done.with_suffix(".parquet"))
    write_json(done, {"chunk": chunk, "seed": seed, "seconds": time.time() - t0, **stats})
    return cfg.id, cfg.chunk_shots


def _run_chunk(job):
    return run_chunk(*job)


def _prepare(pipe) -> None:
    path, info = raw_dir(pipe.cfg) / "config.json", config_info(pipe)
    if path.exists() and json.loads(path.read_text())["config"] != info["config"]:
        raise RuntimeError(f"{path} belongs to another configuration; move it away first")
    write_json(path, {**info, "machine": machine()})


def collect(targets, procs: int) -> None:
    """Samples `shots` shots of every configuration, for (cfg, shots) in `targets`. Resumable. One
    pool of processes works on all of them."""
    jobs = []
    if not targets:
        return
    for cfg, shots in targets:
        _prepare(_pipeline(cfg))
        jobs += [(cfg, c) for c in range(-(-shots // cfg.chunk_shots))]
    t0, last, count = time.time(), 0.0, {}
    with mp.get_context("spawn").Pool(procs) as pool:
        for i, (cid, n) in enumerate(pool.imap_unordered(_run_chunk, jobs), 1):
            count[cid] = count.get(cid, 0) + n
            if time.time() - last > 60 or i == len(jobs):
                last = time.time()
                print(f"[{last - t0:.0f} s] {i}/{len(jobs)} chunks; {cid}: {count[cid]} shots", flush=True)


def collect_threaded(targets, threads: int) -> None:
    """Like `collect`, one configuration after the other with threads that share its indices: a tower
    of T_derived rounds needs gigabytes."""
    for cfg, shots in targets:
        chunks = [c for c in range(-(-shots // cfg.chunk_shots)) if not (raw_dir(cfg) / f"chunk-{c:05d}.json").exists()]
        if not chunks:
            continue
        t0 = time.time()
        pipe, local = cfg.build(), threading.local()
        _prepare(pipe)

        def work(chunk):
            if not hasattr(local, "pipe"):
                local.pipe = pipe.clone()
            return run_chunk(cfg, chunk, local.pipe)

        with ThreadPoolExecutor(min(threads, len(chunks))) as pool:
            for f in as_completed([pool.submit(work, c) for c in chunks]):
                f.result()
        print(f"{cfg.id}: {shots} shots in {time.time() - t0:.0f} s", flush=True)


def load(cfg, columns=("fail", "gap_exact_int", "gap_lb_int"), max_chunks=None):
    """(list of per-chunk column dicts, list of chunk stats, config info)."""
    d = raw_dir(cfg)
    done = sorted(d.glob("chunk-*.json"))[:max_chunks]
    chunks = [{k: v.to_numpy() for k, v in zip(columns, pq.read_table(j.with_suffix(".parquet"), columns=list(columns)).columns)}
              for j in done]
    return chunks, [json.loads(j.read_text()) for j in done], json.loads((d / "config.json").read_text())
