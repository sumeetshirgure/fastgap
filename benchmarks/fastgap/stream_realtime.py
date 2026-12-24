"""Real-time run of the streaming decoder: rounds arrive at a fixed rate and the decoder has to keep up.

    python benchmarks/fastgap/stream_realtime.py --blocks 50 --out benchmarks/fastgap/results/stream_realtime_50blocks_p1e-3.json

Setups: `pipeline` is 1 decode core + 1 fusion core + 2 gap cores; `one_matcher` is 1 core that decodes
and fuses + 3 gap cores. Reported per setup:
- latency: from the arrival of the last round to the final value of the tower;
- load: mean work per block of each stage, divided by the time in which its cores receive a block;
- lag growth: how much later a stage finishes a block (or window) with every block, from a line fitted
  through the median lag at each height. A setup keeps up if no stage's lag grows by more than 1% of
  the block period per block.
Every shot is compared with a sequential decode without time pressure.
"""

import argparse
import json

import numpy as np

import fastgap
from fastgap import _cpp_fastgap
from stream_stages import circuit

SETUPS = {"pipeline": (2, True), "one_matcher": (3, False)}


def pct(us):
    return {"mean": round(float(np.mean(us)), 2), "median": round(float(np.median(us)), 2),
            "p99": round(float(np.percentile(us, 99)), 2), "max": round(float(np.max(us)), 2)}


def run(idx, setup, shots, warmup, rounds, round_ns):
    workers, fusion_core = SETUPS[setup]
    b, n = idx.block_rounds, idx.num_detectors(rounds)
    period = b * round_ns / 1000
    want = fastgap.StreamDecoder(idx, 0).decode_batch(shots, rounds)
    dec = fastgap.StreamDecoder(idx, workers, fusion_core=fusion_core)
    blocks, windows, latency, wrong = [], [], [], 0
    for i, shot in enumerate(shots):
        r = dec.decode(np.unpackbits(shot, bitorder="little")[:n], rounds, round_ns=round_ns)
        wrong += (r.gap_win_int, r.weight_int) != (want.gap_win_int[i], want.weight_int[i])
        wrong += not np.array_equal(r.prediction, want.prediction[i])
        if i < warmup:
            continue
        latency.append(r.t_finish_ns / 1000)
        blocks.append([[s[k] / 1000 for k in ("t_decode_ns", "t_fuse_ns", "t_export_ns", "decode_lag_ns", "fuse_lag_ns")]
                       for s in dec.block_stats()])
        windows.append([[w.t_gap_ns / 1000, w.lag_ns / 1000] for w in dec.windows()])
    # Leave out the ends of the tower: the first blocks export nothing, and the last one is special.
    blocks, windows = np.array(blocks)[:, 2:-1], np.array(windows)[:, 1:-2]
    decode, fuse, export = (blocks[:, :, k] for k in range(3))
    lags = {"decode": blocks[:, :, 3], "fusion": blocks[:, :, 4], "gap": windows[:, :, 1]}
    growth = {k: float(np.polyfit(np.arange(v.shape[1]), np.median(v, axis=0), 1)[0]) for k, v in lags.items()}
    core = (fuse + export).mean() / period
    load = {"decode": decode.mean() / period, "fusion": core} if fusion_core else {"matcher": decode.mean() / period + core}
    load["gap"] = windows[:, :, 0].mean() / period / workers
    return {
        "keeps_up": max(growth.values()) <= 0.01 * period,
        "latency_us": pct(latency),
        "load": {k: round(float(v), 3) for k, v in load.items()},
        "lag_growth_us_per_block": {k: round(v, 3) for k, v in growth.items()},
        "stage_us": {"decode": pct(decode), "fusion": pct(fuse), "export": pct(export), "gap": pct(windows[:, :, 0])},
        "shots": len(latency), "wrong_results": int(wrong),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distances", type=int, nargs="+", default=[11, 13, 15])
    ap.add_argument("--p", type=float, default=1e-3)
    ap.add_argument("--round-ns", type=int, default=1000)
    ap.add_argument("--blocks", type=int, default=50)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    args = ap.parse_args()
    _cpp_fastgap.pin_current_thread(0)  # macOS: only asks for a fast core
    out = {"p": args.p, "round_ns": args.round_ns, "blocks": args.blocks, "results": []}
    for d in args.distances:
        idx = fastgap.StreamIndex.from_generator(lambda r: circuit(d, args.p, r), d)
        rounds = args.blocks * idx.block_rounds
        shots = circuit(d, args.p, rounds).compile_detector_sampler(seed=args.seed).sample(
            args.shots + args.warmup, bit_packed=True)
        for setup in SETUPS:
            r = {"distance": d, "block_rounds": idx.block_rounds, "rounds": rounds, "setup": setup,
                 **run(idx, setup, shots, args.warmup, rounds, args.round_ns)}
            out["results"].append(r)
            print(f"d={d} B={idx.block_rounds} R={rounds} {setup:12s} {'keeps up' if r['keeps_up'] else 'FALLS BEHIND'}\n"
                  f"   latency {r['latency_us']}\n   load {r['load']}  lag growth {r['lag_growth_us_per_block']}\n"
                  f"   stages {({k: (v['mean'], v['p99']) for k, v in r['stage_us'].items()})} wrong={r['wrong_results']}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
