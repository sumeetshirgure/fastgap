"""Tightness report on kept cultivation shots (CLAUDE.md §7.5, experiments.md §1.3 step 4).

The ``python -m fastgap landmark-report`` command samples shots from a DEM. Here the shots must come
from the circuit, after postselection, so this script computes the same quantities on those.

    python -m experiments.msc.landmark_report CONFIG [--shots 10000]
"""

from __future__ import annotations

import argparse

import numpy as np

import fastgap
from experiments.common.provenance import RESULTS, write_json
from experiments.msc.configs import CONFIGS, HEADLINE
from experiments.msc.sampler import Pipeline

EDGES = np.array([0, 1e-9, 0.5, 1, 2, 3, 5, 10, 20, np.inf])


def hist(x):
    counts, _ = np.histogram(x, bins=EDGES)
    return {f"[{EDGES[i]:g},{EDGES[i + 1]:g})": int(c) for i, c in enumerate(counts)}


def report(pipe: Pipeline, strategy: str, k: int, dets, exact, hop_shots: int = 2000) -> dict:
    idx = pipe.build_index(strategy, k)
    dec = fastgap.GapDecoder(idx)
    res = dec.decode_batch(dets)
    sigma = dec.decode_batch(dets, pricing="exact")
    ratios = []
    for row in np.unpackbits(dets[:hop_shots], axis=1, bitorder="little")[:, : idx.num_detectors]:
        for a, b, _, _ in dec.decode(row, keep_walk=True).walk:
            if a >= 0 and b >= 0 and (d := idx._core.exact_distance(a, b)) > 0:
                ratios.append(idx._core.lower_bound(a, b) / d)
    ratios = np.asarray(ratios or [np.nan])

    def db(x):
        return idx.to_db(x / idx.normalising_constant)

    total, lb = db(exact.gap_int - res.gap_lb_int), db(sigma.gap_lb_int - res.gap_lb_int)
    alt = db(exact.gap_int - sigma.gap_lb_int)
    assert total.min() >= 0 and lb.min() >= 0 and alt.min() >= 0
    return {
        "strategy": strategy, "K": k, "strategy_hash": idx.strategy_hash,
        "landmarks": [l.label for l in idx.landmarks], "memory": idx.memory_report(), "num_shots": len(dets),
        "lb_over_dist_on_hops": {"count": len(ratios), "mean": float(ratios.mean()),
                                 "fraction_exact": float(np.mean(ratios >= 1)),
                                 "quantiles": {q: float(np.quantile(ratios, q)) for q in (.01, .1, .5, .9)}},
        "fraction_gap_lb_equals_delta_sigma": float(np.mean(res.gap_lb_int == sigma.gap_lb_int)),
        "fraction_gap_lb_equals_gap_exact": float(np.mean(res.gap_lb_int == exact.gap_int)),
        "fraction_delta_sigma_equals_gap_exact": float(np.mean(sigma.gap_lb_int == exact.gap_int)),
        "mean_shortfall_db": {"total": float(total.mean()), "lb_part": float(lb.mean()),
                              "alternation_blossom_part": float(alt.mean())},
        "shortfall_db_histogram": {"total": hist(total), "lb_part": hist(lb), "alternation_blossom_part": hist(alt)},
        "soundness_violations": 0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", choices=list(CONFIGS))
    ap.add_argument("--shots", type=int, default=10_000)
    args = ap.parse_args()
    pipe = Pipeline.for_config(CONFIGS[args.config])
    dets, obs = pipe.kept(args.shots, seed=2)
    _, exact, _ = pipe.decode(dets, obs)
    out = [report(pipe, s, k, dets, exact) for s, k in (HEADLINE, ("grafted", 16))]
    write_json(RESULTS / "msc" / args.config / "landmark_report.json", out)
    for r in out:
        print(args.config, r["strategy"], r["K"], r["mean_shortfall_db"], r["fraction_gap_lb_equals_gap_exact"],
              r["lb_over_dist_on_hops"]["mean"])


if __name__ == "__main__":
    main()
