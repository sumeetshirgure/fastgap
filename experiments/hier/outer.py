"""E3 stage 2: calibration and outer BP trials (experiments.md §3.4, §3.5).

    python -m experiments.hier.outer [--kind ...] [--d ...] [--threads N]
    python -m experiments.hier.outer --ablation      # iteration limit
    python -m experiments.hier.outer --convergence   # number of stage-1 records

One JSON file per point in raw/hier/outer/, reused when nothing about the point changed. All estimators
see the same outer errors in every trial, so their differences are paired.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from experiments.common.cuboid import DB, load
from experiments.common.provenance import RAW, sha, write_json
from experiments.hier import calibration as cal
from experiments.hier.bp import SOURCE, run_trials
from experiments.hier.configs import CONVERGENCE, KINDS, SHOTS, configs

ESTIMATORS = ("hard", "exact", "fastgap")
COLUMNS = {"exact": "gap_exact_int", "fastgap": "gap_lb_int"}
ITERATIONS = 100
#: Trials come in batches of BATCH. A point stops at MAX_TRIALS, or as soon as it has MIN_TRIALS and
#: every estimator either failed often enough or never succeeds.
BATCH, MIN_TRIALS, MAX_TRIALS, ENOUGH = 10_000, 100_000, 500_000, 400


def priors(cfg, shots=None):
    """Calibrates on the first half of the chunks, returns (fail, priors, info) of the second half."""
    n = None if shots is None else shots // cfg.chunk_shots
    if n == 0 or n == 1:  # fewer records than two chunks: split inside the first chunk
        chunks, stats, info = load(cfg, max_chunks=1)
        rec = {k: v[:shots] for k, v in chunks[0].items()}
        half = shots // 2
    else:
        chunks, stats, info = load(cfg, max_chunks=n)
        rec = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        half = cfg.chunk_shots * (len(chunks) // 2)
    db = DB / info["index"]["normalising_constant"]
    fail, pi = rec["fail"], 1 / (1 + np.exp(np.minimum(rec["gap_exact_int"] * (db / DB), 700)))
    a, b = slice(None, half), slice(half, None)
    out, tables = [np.full(len(fail) - half, fail[a].mean())], {}
    for e, col in COLUMNS.items():
        v = rec[col] * db
        edges, prior, empirical = cal.fit(v[a], fail[a], pi[a])
        out.append(cal.apply(v[b], edges, prior))
        tables[e] = {"upper_edge_db": edges.tolist(), "prior": prior.tolist(), "empirical": empirical.tolist()}
    out = np.array(out)
    meta = {
        "records": len(fail), "p_in": float(fail[b].mean()), "p_in_calibration": float(fail[a].mean()),
        "p_in_rb": float(pi[b].mean()), "bits": [cal.information(p, fail[b]) for p in out],
        "fraction_equal": float(np.mean(rec["gap_exact_int"] == rec["gap_lb_int"])),
        "above_exact": int(np.sum(rec["gap_lb_int"] > rec["gap_exact_int"])),
        "violations": sum(s["inequality_violations"] for s in stats),
        "calibration": tables, "index": info["index"], "config": info["config"], "fastgap": info["fastgap"],
    }
    return fail[b], out, meta


def simulate(fail, prior, pool, seed: int, max_iter=ITERATIONS, max_trials=MAX_TRIALS, min_trials=MIN_TRIALS):
    """Sums batches with fixed seeds; the stopping rule looks at whole rounds of batches only."""
    total, start = None, 0
    while start < max_trials:
        count = min(MIN_TRIALS if start == 0 else 3 * MIN_TRIALS, max_trials - start)
        for r in pool.map(lambda i: run_trials(fail, prior, BATCH, seed * 10**6 + i, max_iter),
                          range(start // BATCH, (start + count) // BATCH)):
            total = r if total is None else {k: total[k] + r[k] for k in r}
        start += count
        ok = total["good"].sum(axis=1)
        if start >= min_trials and np.all((start - ok >= ENOUGH) & ((ok >= ENOUGH) | (ok == 0))):
            break
    return total


def summarise(t) -> dict:
    n = t["trials"]
    return {"trials": n, "failures": (n - t["good"].sum(axis=1)).tolist(), "logical_errors": t["bad"].sum(axis=1).tolist(),
            "joint": t["joint"].tolist(), "outer_p_in": t["inner_fails"] / (n * 1054),
            "last_iteration": [int(np.flatnonzero(g + b).max(initial=0)) for g, b in zip(t["good"], t["bad"])]}


def point(cfg, i, key, pool):
    path = RAW / "hier" / "outer" / f"{cfg.id}.json"
    chunks = SHOTS[key][0] // cfg.chunk_shots
    want = sha([cfg.id, cfg.seed, chunks, SOURCE.read_text(), ITERATIONS, BATCH, MIN_TRIALS, MAX_TRIALS, ENOUGH,
                cal.BIN_DB, cal.MIN_SHOTS, cal.MIN_FAILS])
    if path.exists() and json.loads(path.read_text())["key"] == want:
        return
    fail, prior, meta = priors(cfg, SHOTS[key][0])
    assert meta["records"] == SHOTS[key][0], cfg.id
    out = summarise(simulate(fail, prior, pool, cfg.seed))
    write_json(path, {"key": want, "kind": key[0], "d": cfg.d, "T": cfg.rounds, "p": cfg.p, **meta, **out})
    print(cfg.id, f"p_in={meta['p_in']:.4f}", "p_L", [f"{x / out['trials']:.2e}" for x in out["failures"]], out["trials"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", nargs="+", choices=KINDS, default=KINDS)
    ap.add_argument("--d", nargs="+", type=int)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--convergence", action="store_true")
    a = ap.parse_args()
    with ThreadPoolExecutor(a.threads) as pool:
        if a.ablation:
            return ablation(pool)
        if a.convergence:
            return convergence(pool)
        for key in SHOTS:
            if key[0] in a.kind and (a.d is None or key[1] in a.d):
                for i, cfg in enumerate(configs(*key)):
                    point(cfg, i, key, pool)


LIMITS = (5, 10, 20, 30, 50, 100, 200, 400)


def ablation(pool, trials=100_000):
    """One run at the largest limit gives every smaller one: BP is the same up to where it stops."""
    rows = []
    for key, i in ((("d", 5), 2), (("d", 5), 5), (("d", 5), 6), (("10d", 7), 2), (("10d", 7), 5), (("10d", 7), 6)):
        cfg = configs(*key)[i]
        fail, prior, meta = priors(cfg, SHOTS[key][0])
        t = simulate(fail, prior, pool, 7, max(LIMITS), trials, trials)
        for limit in LIMITS:
            rows.append({"id": cfg.id, "kind": key[0], "d": cfg.d, "p_in": meta["p_in"], "limit": limit, "trials": trials,
                         "failures": (trials - t["good"][:, :limit + 1].sum(axis=1)).tolist()})
        print(rows[-1], flush=True)
    write_json(RAW / "hier" / "outer-ablation.json", rows)


def convergence(pool, trials=200_000):
    key, i, sizes = CONVERGENCE
    rows = []
    for size in sizes:
        cfg = configs(*key)[i]
        fail, prior, meta = priors(cfg, size)
        assert meta["records"] == size
        out = summarise(simulate(fail, prior, pool, 11, ITERATIONS, trials, trials))
        rows.append({"id": cfg.id, **{k: meta[k] for k in ("records", "p_in", "bits")}, **out})
        print(rows[-1], flush=True)
    write_json(RAW / "hier" / "outer-convergence.json", rows)


if __name__ == "__main__":
    main()
