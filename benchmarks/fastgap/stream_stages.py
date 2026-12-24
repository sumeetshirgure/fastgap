"""Single-thread time of every stage of the streaming decoder (CLAUDE.md §10.8, step 1).

    python benchmarks/fastgap/stream_stages.py --distance 17 --p 1e-3 --out benchmarks/fastgap/results/stream_d17_p1e-3.json

Decodes `--shots` towers of `--blocks` blocks with no gap workers, so nothing runs in parallel, and
reports mean, median and p99 per block or per window of the primary decode P_b, the fusion F_b
(record update included), the snapshot export and the window search G_b. The first and the last two
blocks are left out: they are not typical of a long tower. Also times ordinary fastgap on a memory
of 2 B rounds, with and without the filter that drops the other check type (§10.5).
"""

import argparse
import json
import platform

import numpy as np
import stim

import fastgap


def circuit(d, p, rounds):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=d, rounds=rounds, after_clifford_depolarization=p,
        before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)


def stats(ns):
    us = np.asarray(ns, dtype=np.float64) / 1000
    return {"n": len(us), "mean_us": round(us.mean(), 3), "median_us": round(np.median(us), 3),
            "p99_us": round(np.percentile(us, 99), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distance", type=int, default=17)
    ap.add_argument("--p", type=float, default=1e-3)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--shots", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--workers", type=int, nargs="*", default=[4], help="also time whole towers with this many gap workers")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    args = ap.parse_args()

    idx = fastgap.StreamIndex.from_generator(lambda r: circuit(args.distance, args.p, r), args.distance)
    b = idx.block_rounds
    out = {"config": idx.config, "p": args.p, "shots": args.shots, "blocks": args.blocks, "machine": platform.machine()}

    rounds = b * args.blocks
    shots = circuit(args.distance, args.p, rounds).compile_detector_sampler(seed=args.seed).sample(
        args.shots + args.warmup, bit_packed=True)
    dec = fastgap.StreamDecoder(idx, num_gap_workers=0)
    offsets = idx.layer_offsets(rounds)
    cols = {k: [] for k in ("P_b primary decode", "F_b fusion", "window export", "G_b window search", "defects per window")}
    reach, reruns = [], []
    for i, shot in enumerate(shots):
        row = np.unpackbits(shot, bitorder="little")
        r = dec.decode(row[:offsets[-1]], rounds)
        if i < args.warmup:
            continue
        blocks, windows = dec.block_stats()[1:-2], dec.windows()[1:-2]
        cols["P_b primary decode"] += [s["t_decode_ns"] for s in blocks]
        cols["F_b fusion"] += [s["t_fuse_ns"] for s in blocks]
        cols["window export"] += [s["t_export_ns"] for s in blocks]
        cols["G_b window search"] += [w.t_gap_ns for w in windows]
        cols["defects per window"] += [w.num_defects for w in windows]
        reach += [s["reach"] for s in blocks]
        reruns.append(r.num_reruns)
    defects = cols.pop("defects per window")
    out["stages"] = {k: stats(v) for k, v in cols.items()}
    out["defects_per_window"] = float(np.mean(defects))
    out["fusion_reach"] = {str(k): int(n) for k, n in zip(*np.unique(reach, return_counts=True))}
    out["window_reruns_per_tower"] = float(np.mean(reruns))

    # One ordinary fastgap decode of 2 B rounds, with and without the filter.
    dem = circuit(args.distance, args.p, 2 * b).detector_error_model(decompose_errors=True)
    single = fastgap.GapDecoder(fastgap.GapIndex.from_dem(dem))
    dets = dem.compile_sampler(seed=args.seed).sample(3000, bit_packed=True)[0]
    results = {}
    for name, on in (("with filter", True), ("without filter", False)):
        for _ in range(2):  # the first pass is warm-up
            results[name] = single._core.decode_batch(np.ascontiguousarray(dets), check=False, filter_component=on)
        out["stages"][f"2B-round memory, gap, {name}"] = stats(results[name]["t_gap_ns"])
    assert np.array_equal(results["with filter"]["gap_lb"], results["without filter"]["gap_lb"])

    out["latency_after_last_round_offline"] = {}
    for workers in [0] + args.workers:
        dec = fastgap.StreamDecoder(idx, num_gap_workers=workers)
        dec.decode_batch(shots[:args.warmup], rounds)
        out["latency_after_last_round_offline"][f"{workers} gap workers"] = stats(
            dec.decode_batch(shots[args.warmup:], rounds).t_finish_ns)

    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
