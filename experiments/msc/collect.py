"""E1 main collection: joint (exact, lb, fail) records on the same kept shots.

    python -m experiments.msc.collect --kept 10000000 --ablation-kept 1000000 --procs 12

Work is split into seeded chunks. A finished chunk leaves a Parquet file (every kept shot, ignored
by git) and a small JSON with its counts, so an interrupted run resumes where it stopped. The
timing columns of these rows come from a loaded machine: use latency.py for latency numbers.
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import time

import numpy as np

import fastgap
from experiments.common.provenance import RESULTS, write_json
from experiments.common.records import check_soundness, make_columns, write_parquet
from experiments.msc.configs import ABLATION, CONFIGS
from experiments.msc.sampler import Pipeline, joint_counts, raw_dir, write_index_config

_state: dict = {}


def _pipeline(config_id: str):
    if config_id not in _state:
        _state.clear()  # one configuration in memory at a time
        p = Pipeline.for_config(CONFIGS[config_id])
        _state[config_id] = (p, p.config_hash(), {})
    return _state[config_id]


def run_chunk(job):
    config_id, chunk, with_ablation = job
    cfg = CONFIGS[config_id]
    pipe, chash, decoders = _pipeline(config_id)
    out = raw_dir(chash)
    done = out / f"chunk-{chunk:05d}.json"
    if done.exists():
        old = json.loads(done.read_text())
        if old["ablation"] or not with_ablation:
            return config_id, chunk, old["kept"]
    t0 = time.time()
    if with_ablation and not decoders:
        for s, k in ABLATION:
            decoders[f"{s}/{k}"] = fastgap.GapDecoder(pipe.build_index(s, k))
    joint, abl, cols = collections.Counter(), {k: collections.Counter() for k in decoders if with_ablation}, []
    seed = cfg.seed * 10**6 + chunk
    uncertain: collections.Counter = collections.Counter()
    for dets, obs, ids in pipe.sample(cfg.chunk_shots, seed):
        if not len(dets):
            continue
        res, exact, fail = pipe.decode(dets, obs, check_published=chunk == 0)
        c = make_columns(chunk * cfg.chunk_shots + ids, res, exact, fail)
        cols.append(c)
        joint += joint_counts(c["gap_exact_db"].astype(float), c["gap_lb_db"].astype(float), fail)
        # Shots with gap_lb < tau <= gap_ub, per integer tau (keep rule: gap >= tau).
        lo = np.floor(res.gap_lb_db).astype(int) + 1
        hi = np.floor(np.minimum(fastgap.GapIndex.to_db(res.gap_ub), 400)).astype(int)
        diff = np.zeros(403, dtype=np.int64)
        ok = hi >= lo
        np.add.at(diff, lo[ok], 1)
        np.add.at(diff, hi[ok] + 1, -1)
        uncertain.update({int(t): int(v) for t, v in enumerate(np.cumsum(diff)) if v})
        for name in abl:
            r = decoders[name].decode_batch(dets)
            check_soundness(r.gap_lb_int, exact.gap_int)
            abl[name] += joint_counts(fastgap.GapIndex.to_db(exact.gap), r.gap_lb_db, fail)
    allc = {k: np.concatenate([c[k] for c in cols]) for k in cols[0]}
    write_parquet(out / f"chunk-{chunk:05d}.parquet", allc, chash)
    ub_bad = int(np.sum(allc["walk_simple"] & (allc["gap_ub_db"] < allc["gap_exact_db"] - 1e-3)))
    kept = len(allc["fail"])
    write_json(done, {
        "config": chash, "chunk": chunk, "seed": seed, "shots": cfg.chunk_shots, "kept": kept,
        "errors": int(allc["fail"].sum()), "violations": 0, "ub_violations": ub_bad,
        "equal_int": int(np.sum(allc["gap_exact_int"] == allc["gap_lb_int"])),
        "ties": int(np.sum(allc["gap_exact_int"] == 0)), "walk_simple": int(allc["walk_simple"].sum()),
        "blossom_shots": int(np.sum(allc["num_blossoms"] > 0)), "defects": int(allc["num_defects"].sum()),
        "seconds": time.time() - t0, "joint": joint, "uncertain": uncertain,
        "ablation": {k: v for k, v in abl.items()},
    })
    return config_id, chunk, kept


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--kept", type=int, default=10_000_000)
    ap.add_argument("--ablation-kept", type=int, default=1_000_000)
    ap.add_argument("--procs", type=int, default=12)
    args = ap.parse_args()
    with mp.get_context("spawn").Pool(args.procs) as pool:
        for cid in args.configs:
            cfg = CONFIGS[cid]
            pipe = Pipeline.for_config(cfg)
            write_index_config(pipe, RESULTS / "msc" / cid / "index_config.json")
            n = sum(len(d) for d, _, _ in pipe.sample(cfg.chunk_shots, seed=1))
            chunks, abl = (int(np.ceil(k / (0.99 * n))) for k in (args.kept, args.ablation_kept))
            t0, kept = time.time(), 0
            jobs = [(cid, c, c < abl) for c in range(chunks)]
            for i, (_, _, k) in enumerate(pool.imap_unordered(run_chunk, jobs), 1):
                kept += k
                if i % 20 == 0 or i == chunks:
                    print(f"{cid}: {i}/{chunks} chunks, {kept} kept, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
