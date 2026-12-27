"""E1 compute-only latency per kept shot (experiments.md §1.4, metric 2). Run on a quiet machine.

    python -m experiments.msc.latency --shots 30000

Everything runs in one process. fastgap and the exact method alternate in blocks of 1000 shots, so
slow drifts of the machine hit both alike. ``t_exact`` is the published method, two class-forced
PyMatching decodes, timed in C++ like fastgap's stages (no Python overhead on either side).
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import fastgap
from experiments.common.provenance import RESULTS, machine, write_json
from experiments.common.stats import latency_summary
from experiments.msc.configs import ABLATION, CONFIGS, HEADLINE
from experiments.msc.sampler import Pipeline, raw_dir

BLOCK = 1000


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()})


def measure(cid: str, shots: int, threads, ablation_shots: int):
    pipe = Pipeline.for_config(CONFIGS[cid])
    dets, _ = pipe.kept(shots + BLOCK, seed=CONFIGS[cid].seed * 10**6 + 900_000)
    warm, dets = dets[:BLOCK], dets[BLOCK:]
    decs = {t: fastgap.GapDecoder(pipe.index, num_threads=t) for t in threads}
    fastgap.exact_gap_batch(pipe.index, warm)
    raw = {f"T{t}_{s}_ns": [] for t in threads for s in ("decode", "gap")}
    raw.update({"exact_ns": [], "exact_mstar_ns": [], "exact_comp_ns": []})
    cpu = {t: 0.0 for t in threads}
    for i in range(0, shots, BLOCK):
        block = dets[i:i + BLOCK]
        for t, dec in decs.items():
            dec.decode_batch(warm[:200])  # wake the workers and refill the caches
            c0 = time.process_time()
            r = dec.decode_batch(block)
            cpu[t] += time.process_time() - c0
            raw[f"T{t}_decode_ns"].append(r.t_decode_ns)
            raw[f"T{t}_gap_ns"].append(r.t_gap_ns)
        time.sleep(0.004)  # idle fastgap workers spin for 2 ms: let them sleep before the baseline
        e = fastgap.exact_gap_batch(pipe.index, block)
        raw["exact_ns"].append(e.t_exact_ns)
        raw["exact_mstar_ns"].append(e.t_mstar_ns)
        raw["exact_comp_ns"].append(e.t_comp_ns)
    raw = {k: np.concatenate(v).astype(np.int64) for k, v in raw.items()}
    out = raw_dir(pipe.config_hash())
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(raw), out / "latency.parquet", compression="zstd")

    rows = []

    def add(what, t, ns, core_us=None):
        rows.append({"config": cid, "quantity": what, "threads": t, **latency_summary(ns),
                     "cpu_us_per_shot": core_us if core_us is not None else ""})

    add("t_exact", 1, raw["exact_ns"], float(raw["exact_ns"].mean() / 1e3))
    add("t_exact: decode in the class of M*", 1, raw["exact_mstar_ns"])
    add("t_exact: decode in the other class", 1, raw["exact_comp_ns"])
    ratios = []
    for t in threads:
        d, g = raw[f"T{t}_decode_ns"], raw[f"T{t}_gap_ns"]
        add("t_decode", t, d)
        add("t_gap", t, g)
        add("t_decode + t_gap", t, d + g, 1e6 * cpu[t] / shots)
        ratios.append({
            "config": cid, "threads": t,
            "speedup_median": float(np.median(raw["exact_ns"]) / np.median(d + g)),
            "speedup_mean": float(raw["exact_ns"].mean() / (d + g).mean()),
            "speedup_p99": float(np.quantile(raw["exact_ns"], .99) / np.quantile(d + g, .99)),
            "gap_over_decode_median": float(np.median(g) / np.median(d)),
            "gap_over_decode_mean": float(g.mean() / d.mean()),
            "exact_overhead_over_gap_median": float(np.median(raw["exact_ns"] - d) / np.median(g)),
        })
    abl = []
    for s, k in ABLATION:
        idx = pipe.build_index(s, k)
        dec = fastgap.GapDecoder(idx)
        dec.decode_batch(warm)
        g = dec.decode_batch(dets[:ablation_shots]).t_gap_ns / 1e3
        abl.append({"config": cid, "strategy": s, "K": k, "landmarks": len(idx.landmarks),
                    "index_bytes": idx.potential_bytes, "t_gap_median_us": float(np.median(g)),
                    "t_gap_p99_us": float(np.quantile(g, .99)), "headline": (s, k) == HEADLINE})
    return rows, ratios, abl


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--shots", type=int, default=30_000)
    ap.add_argument("--ablation-shots", type=int, default=10_000)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    args = ap.parse_args()
    load = os.getloadavg()
    rows, ratios, abl = [], [], []
    for cid in args.configs:
        t0 = time.time()
        a, b, c = measure(cid, args.shots, args.threads, args.ablation_shots)
        rows, ratios, abl = rows + a, ratios + b, abl + c
        print(f"{cid}: {time.time() - t0:.0f} s", flush=True)
    out = RESULTS / "msc"
    write_csv(out / "latency.csv", rows)
    write_csv(out / "latency_ratios.csv", ratios)
    write_csv(out / "ablation_latency.csv", abl)
    write_json(out / "latency_run.json", {"machine": machine(), "load_average_before": load,
                                          "load_average_after": os.getloadavg(), "shots": args.shots,
                                          "threads": args.threads})


if __name__ == "__main__":
    main()
