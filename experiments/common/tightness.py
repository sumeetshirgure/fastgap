"""Landmark report for cuboids (CLAUDE.md §7.5), the same quantities for T <= 2B and for windowed towers.

  - on the cuboid itself: how often the value equals the one with exact distances (which isolates the
    landmark part) and the exact gap, and histograms of the shortfalls;
  - LB / dist on the hops of the returned walks. These need the walk, which windowed searches do not
    return, so for a tower they come from a stand-alone memory of one window (2B rounds, same noise).
"""

from __future__ import annotations

import numpy as np

import fastgap
from experiments.common.cuboid import DB, STRATEGY, TowerPipeline, memory_circuit

EDGES = np.array([-np.inf, -1e-9, 1e-9, 0.5, 1, 2, 3, 5, 10, 20, np.inf])


def _hist(x):
    c, _ = np.histogram(x, bins=EDGES)
    return {("<0" if i == 0 else "0" if i == 1 else f"({max(EDGES[i], 0):.3g},{EDGES[i + 1]:g}]"): int(v)
            for i, v in enumerate(c)}


def hop_ratios(circuit, shots: int, seed: int) -> dict:
    idx = fastgap.GapIndex.from_dem(circuit.detector_error_model(decompose_errors=True), strategy=STRATEGY)
    dec, ratios = fastgap.GapDecoder(idx), []
    for row in circuit.compile_detector_sampler(seed=seed).sample(shots):
        for a, b, _, _ in dec.decode(row.astype(np.uint8), keep_walk=True).walk:
            if a >= 0 and b >= 0 and (d := idx._core.exact_distance(a, b)) > 0:
                ratios.append(idx._core.lower_bound(a, b) / d)
    r = np.array(ratios or [np.nan])
    return {"count": len(ratios), "mean": float(r.mean()), "fraction_exact": float(np.mean(r >= 1)),
            "quantiles": {q: float(np.quantile(r, q)) for q in (.01, .1, .5, .9)}}


def report(cfg, shots: int, hop_shots: int = 2000, seed: int = 999) -> dict:
    pipe = TowerPipeline(cfg)
    nc = pipe.info["normalising_constant"]
    dets = pipe.sampler_of(seed).sample(shots, bit_packed=True)
    (_, _, lb, exact, ndef), _ = pipe.decode(dets)
    sigma = pipe.decoder.decode_batch(dets, pricing="exact").gap_win_int
    assert np.all(lb <= sigma)
    total, land, alt = ((x - y) / nc * DB for x, y in ((exact, lb), (sigma, lb), (exact, sigma)))
    B = pipe.info["block_rounds"]
    window = memory_circuit(cfg.d, min(cfg.rounds, 2 * B), cfg.p)
    return {
        "config": cfg.id, "shots": shots, "windowed": pipe.info["windowed"], "strategy": STRATEGY,
        "block_rounds": B, "eta": pipe.info["eta"], "d_lr_db": pipe.info["d_lr"] * DB, "w_perp_db": pipe.info["w_perp"] * DB,
        "mean_defects": float(np.mean(ndef)),
        "fraction_equal_to_exact_distances": float(np.mean(lb == sigma)),
        "fraction_equal_to_gap_exact": float(np.mean(lb == exact)),
        "fraction_exact_distances_equal_gap_exact": float(np.mean(sigma == exact)),
        "fraction_above_gap_exact": float(np.mean(lb > exact)),
        "mean_gap_exact_db": float(np.mean(exact) / nc * DB),
        "mean_shortfall_db": {"total": float(total.mean()), "landmark_part": float(land.mean()), "other_part": float(alt.mean())},
        "shortfall_db_histogram": {"total": _hist(total), "landmark_part": _hist(land), "other_part": _hist(alt)},
        "lb_over_dist_on_hops": {"rounds": min(cfg.rounds, 2 * B), **hop_ratios(window, hop_shots, seed)},
    }
