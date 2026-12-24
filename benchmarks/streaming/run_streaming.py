"""Real-time benchmark of the streaming pipeline: 1 decode core + 1 fusion core + 2 gap cores.

    python benchmarks/streaming/run_streaming.py

Reproduces `results.json`. Run it on an otherwise idle machine with at least four fast cores.

Memory X of the rotated surface code with uniform circuit noise `p`. The rounds of every shot arrive at a
fixed rate (one per µs by default) and the decoder has to keep up. For every distance, `p` and length:
- latency: from the arrival of the last round to the final correction and `gap_win` of the shot;
- stages: time per block (decode, fusion, export) or per window (gap), without the ends of the memory;
- load: mean work per block of a core, divided by the time in which a block arrives;
- lag growth: how much later a stage finishes with every further block, from a line fitted through
  the median lag at each block. The pipeline keeps up if no stage falls behind by more than 1% of the
  block period per block. This describes the typical shot;
- late shots: shots with a latency above ten block periods. Each is decoded again three times. If it is
  not late again, the delay came from the machine (a core interrupted or slowed down), not from the shot.

Checks: every shot must give exactly the result of a decode without time pressure or fusion core, and on
the first `--check-shots` shots the weight must equal that of PyMatching on the whole memory.
Only summaries are written, no per-shot data.
"""

import argparse
import ctypes
import datetime
import json
import os
import platform
import subprocess

import numpy as np
import pymatching
import stim

import fastgap

GAP_WORKERS = 2
LATE_PERIODS, REPLAYS = 10, 3
CHUNK = 500  # shots sampled at a time, to bound the memory


def circuit(d, p, rounds):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=d, rounds=rounds, after_clifford_depolarization=p,
        before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)


def ask_for_fast_core():
    """macOS: gives the calling thread, which decodes, the priority that the decoder's own threads ask for."""
    if platform.system() != "Darwin":
        return False
    user_interactive = 0x21
    return ctypes.CDLL(None).pthread_set_qos_class_self_np(user_interactive, 0) == 0


def summary(us, tail=99.9):
    us = np.asarray(us, dtype=np.float64)
    out = {"mean": us.mean(), "median": np.median(us), "p99": np.percentile(us, 99)}
    if tail:
        out["p99.9"] = np.percentile(us, tail)
        out["max"] = us.max()
    return {k: round(float(v), 2) for k, v in out.items()}


def output_of(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(idx, p, blocks, shots, args):
    d, b = idx.distance, idx.block_rounds
    rounds, n = blocks * b, idx.num_detectors(blocks * b)
    period = b * args.round_ns / 1000
    circ = circuit(d, p, rounds)
    sampler = circ.compile_detector_sampler(seed=args.seed)
    reference = fastgap.StreamDecoder(idx, num_gap_workers=4)
    dec = fastgap.StreamDecoder(idx, num_gap_workers=GAP_WORKERS, fusion_core=True)
    matching = pymatching.Matching.from_detector_error_model(circ.detector_error_model(decompose_errors=True))

    warm = sampler.sample(args.warmup, bit_packed=True)
    for row in warm:
        dec.decode(np.unpackbits(row, bitorder="little")[:n], rounds, round_ns=args.round_ns)

    late = late_again = 0
    latency, gaps, defects, block_us, window_us = [], [], [], [], []
    mismatches = weight_errors = logical_errors = checked = 0
    for first in range(0, shots, CHUNK):
        dets, obs = sampler.sample(min(CHUNK, shots - first), separate_observables=True, bit_packed=True)
        want = reference.decode_batch(dets, rounds)
        for i, row in enumerate(dets):
            bits = np.unpackbits(row, bitorder="little")[:n]
            r = dec.decode(bits, rounds, round_ns=args.round_ns)
            stats, windows = dec.block_stats(), dec.windows()
            mismatches += ((r.gap_win_int, r.weight_int) != (want.gap_win_int[i], want.weight_int[i])
                           or not np.array_equal(r.prediction, want.prediction[i]))
            logical_errors += int(np.ravel(r.prediction)[0] != (obs[i, 0] & 1))
            if checked < args.check_shots:
                checked += 1
                w = matching.decode(bits, return_weight=True)[1]
                weight_errors += abs(w - r.weight) > 1e-6 * max(1.0, w)
            latency.append(r.t_finish_ns / 1000)
            if latency[-1] > LATE_PERIODS * period:
                late += 1
                again = [dec.decode(bits, rounds, round_ns=args.round_ns).t_finish_ns / 1000 for _ in range(REPLAYS)]
                late_again += min(again) > LATE_PERIODS * period
            gaps.append(r.gap_win_db)
            defects.append(r.num_defects)
            # The ends are left out: the first blocks export nothing, and the last one is special.
            block_us.append(np.array([(s["t_decode_ns"], s["t_fuse_ns"], s["t_export_ns"], s["decode_lag_ns"],
                                       s["fuse_lag_ns"]) for s in stats[2:-1]], dtype=np.float32) / 1000)
            window_us.append(np.array([(w.t_gap_ns, w.lag_ns) for w in windows[1:-2]], dtype=np.float32) / 1000)

    block_us, window_us = np.array(block_us), np.array(window_us)
    decode, fuse, export = (block_us[:, :, k] for k in range(3))
    gap = window_us[:, :, 0]
    lags = {"decode": block_us[:, :, 3], "fusion": block_us[:, :, 4], "gap": window_us[:, :, 1]}
    growth = {k: float(np.polyfit(np.arange(v.shape[1]), np.median(v, axis=0), 1)[0]) for k, v in lags.items()}
    load = {"decode": decode.mean() / period, "fusion": (fuse.mean() + export.mean()) / period,
            "gap": gap.mean() / period / GAP_WORKERS}
    return {
        "distance": d, "p": p, "block_rounds": b, "blocks": blocks, "rounds": rounds, "shots": shots,
        "keeps_up": max(growth.values()) <= 0.01 * period,
        "latency_us": summary(latency),
        "late_shots": late, "late_in_every_replay": int(late_again),
        "load": {k: round(float(v), 3) for k, v in load.items()},
        "stage_us": {k: summary(v, None) for k, v in (("decode", decode), ("fusion", fuse), ("export", export), ("gap", gap))},
        "lag_growth_us_per_block": {k: round(v, 4) for k, v in growth.items()},
        "gap_win_db": {f"p{q}" if q != 50 else "median": round(float(np.percentile(gaps, q)), 2) for q in (1, 10, 50, 90)},
        "mean_defects": round(float(np.mean(defects)), 1),
        "logical_errors": logical_errors,
        "mismatches_with_offline_decoder": int(mismatches),
        "weights_checked_with_pymatching": checked, "wrong_weights": int(weight_errors),
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distances", type=int, nargs="+", default=[9, 11, 13])
    ap.add_argument("--p", type=float, nargs="+", default=[5e-4, 1e-3])
    ap.add_argument("--blocks", type=int, nargs="+", default=[200, 1000], help="lengths of the memory in blocks")
    ap.add_argument("--shots", type=int, nargs="+", default=[10000, 2000], help="shots for each length")
    ap.add_argument("--warmup", type=int, default=50, help="decoded before each setting, not counted")
    ap.add_argument("--check-shots", type=int, default=200)
    ap.add_argument("--round-ns", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(here, "results.json"))
    args = ap.parse_args()
    if len(args.shots) != len(args.blocks):
        ap.error("--shots needs one number for each of --blocks")

    fast_core = ask_for_fast_core()
    cpu = output_of("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor() or platform.machine()
    out = {
        "date": datetime.date.today().isoformat(), "commit": output_of("git", "rev-parse", "HEAD"),
        "cpu": cpu, "os": f"{platform.system()} {platform.release()}",
        "versions": {"python": platform.python_version(), "stim": stim.__version__, "numpy": np.__version__},
        "circuit": "surface_code:rotated_memory_x, uniform circuit noise p",
        "pipeline": {"decode_cores": 1, "fusion_cores": 1, "gap_cores": GAP_WORKERS},
        "round_ns": args.round_ns, "decode_thread_user_interactive": fast_core, "seed": args.seed, "warmup_shots": args.warmup, "indices": [], "results": [],
    }
    for d in args.distances:
        for p in args.p:
            idx = fastgap.StreamIndex.from_generator(lambda r: circuit(d, p, r), d)
            out["indices"].append({"distance": d, "p": p, "block_rounds": idx.block_rounds, "eta": idx.eta,
                                   "d_lr": round(idx.d_lr, 4), "w_perp": round(idx.w_perp, 4)})
            for blocks, shots in zip(args.blocks, args.shots):
                r = run(idx, p, blocks, shots, args)
                out["results"].append(r)
                lat = r["latency_us"]
                print(f"d={d} p={p:g} B={r['block_rounds']} rounds={r['rounds']} {'keeps up' if r['keeps_up'] else 'FALLS BEHIND'}"
                      f" latency {lat} late {r['late_shots']} ({r['late_in_every_replay']} always) load {r['load']} growth {r['lag_growth_us_per_block']}"
                      f" decode {r['stage_us']['decode']['mean']} errors {r['logical_errors']}/{shots}"
                      f" mismatches {r['mismatches_with_offline_decoder']} wrong weights {r['wrong_weights']}", flush=True)
                with open(args.out, "w") as f:
                    json.dump(out, f, indent=2)
                    f.write("\n")


if __name__ == "__main__":
    main()
