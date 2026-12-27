"""E2 stage 2 and results (experiments.md §2.3-§2.5).

    python -m experiments.yoke.analyze        # writes results/yoke/*.csv and the plots

Point estimates use the exact integer values, ties included. The bootstrap resamples blocks of chunks
and uses 0.02 dB bins, because it needs the per-block distributions.
"""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from experiments.common.cuboid import DB, load, raw_dir
from experiments.common.provenance import RESULTS, write_json
from experiments.common.stats import wilson
from experiments.yoke.configs import MAIN, SHORT
from experiments.yoke.outer import NS, hard_misblame, logical_error_rate, misblame_given_failure, monte_carlo, pi_fail

OUT = RESULTS / "yoke"
COLUMNS = {"exact": "gap_exact_int", "fastgap": "gap_lb_int"}
TAILS = ("direct", "rb")
BIN_DB, MAX_DB, BLOCKS, BOOTS = 0.02, 400.0, 100, 400


# ---------------------------------------------------------------- per-configuration distributions

def _reduce_chunk(cfg, nc, name):
    """{estimator: (distinct values, shots, fails, summed pi)} and binned masses of one chunk."""
    import pyarrow.parquet as pq
    t = pq.read_table(raw_dir(cfg) / f"{name}.parquet", columns=["fail", *COLUMNS.values()])
    fail = t["fail"].to_numpy()
    pi = pi_fail(t["gap_exact_int"].to_numpy() / nc)
    full, binned = {}, {}
    for est, col in COLUMNS.items():
        g = t[col].to_numpy()
        v, inv = np.unique(g, return_inverse=True)
        full[est] = (v, *(np.bincount(inv, w, len(v)) for w in (None, fail, pi)))
        size = int(MAX_DB / BIN_DB)
        b = np.minimum((v / nc * DB / BIN_DB).astype(np.int64), size - 1)
        binned[est] = np.array([np.bincount(b, w, size) for w in full[est][1:]], dtype=np.float32)
    return full, binned


def _merge(parts):
    v = np.concatenate([p[0] for p in parts])
    u, inv = np.unique(v, return_inverse=True)
    return (u, *(np.bincount(inv, np.concatenate([p[i] for p in parts]), len(u)) for i in (1, 2, 3)))


def distributions(cfg, pool, max_chunks=None):
    names = [p.stem for p in sorted(raw_dir(cfg).glob("chunk-*.json"))][:max_chunks]
    info = json.loads((raw_dir(cfg) / "config.json").read_text())
    nc = info["index"]["normalising_constant"]
    stats = [json.loads((raw_dir(cfg) / f"{n}.json").read_text()) for n in names]
    pending = {e: [] for e in COLUMNS}
    blocks = {e: np.zeros((min(BLOCKS, len(names)), 3, int(MAX_DB / BIN_DB))) for e in COLUMNS}
    for i, (full, binned) in enumerate(pool.map(partial(_reduce_chunk, cfg, nc), names)):
        for e in COLUMNS:
            pending[e].append(full[e])
            blocks[e][i % len(blocks[e])] += binned[e]
            if len(pending[e]) == 40:
                pending[e] = [_merge(pending[e])]
    return {e: _merge(p) for e, p in pending.items()}, blocks, stats, info


def masses(dist, tail):
    """(P1, q) up to the common factor 1/shots."""
    shots, fails, pi = dist
    one = fails if tail == "direct" else pi
    return one, shots - one


def evaluate(dist, tail):
    """p_f and misblame(n) from (shots, fails, pi) per sorted value."""
    p1, q = masses(dist, tail)
    p_f = p1.sum() / dist[0].sum()
    if p1.sum() == 0:
        return 0.0, np.full(len(NS), np.nan)
    return p_f, np.array([misblame_given_failure(p1, q, n) for n in NS])


def rates(p_f, mis):
    return np.array([logical_error_rate(p_f, m, n) for m, n in zip(mis, NS)])


# ---------------------------------------------------------------- fits

def fit_rate(ds, logp, weight, n=None):
    """log p = log A - d log lambda (+ 2 log n in the joint fit). Returns (log A, log lambda)."""
    ds = np.asarray(ds, dtype=float)
    if n is not None:  # logp[d, n]
        logp = (logp - 2 * np.log(np.asarray(n))).ravel()
        weight, ds = weight.ravel(), np.repeat(ds, len(n))
    ok = np.isfinite(logp) & (weight > 0)
    a = np.column_stack([np.ones(ok.sum()), -ds[ok]]) * weight[ok, None]
    return np.linalg.lstsq(a, logp[ok] * weight[ok], rcond=None)[0]


def quantiles(x):
    x = x[np.isfinite(x)]
    return (np.nan, np.nan) if len(x) < BOOTS / 2 else tuple(np.quantile(x, (0.025, 0.975)))


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def analyse(setname, configs, pool):
    """Everything for one set of cuboids. boot[...] arrays have the bootstrap index first."""
    ds, point, boot, checks = [], {}, {}, []
    for d, cfg in configs.items():
        if not list(raw_dir(cfg).glob("chunk-*.json")):
            continue
        full, blocks, stats, info = distributions(cfg, pool)
        idx, ds = info["index"], [*ds, d]
        # exact and fastgap share the resamples, so their ratios are paired
        draws = np.random.default_rng(d).multinomial(len(blocks["exact"]), np.full(len(blocks["exact"]), 1 / len(blocks["exact"])), BOOTS)
        for e in COLUMNS:
            for tail in TAILS:
                p_f, mis = evaluate(full[e][1:], tail)
                point[e, tail, d] = p_f, mis, rates(p_f, mis)
                reps = [evaluate(np.tensordot(w, blocks[e], 1), tail) for w in draws]
                boot[e, tail, d] = (np.array([r[0] for r in reps]), np.array([r[1] for r in reps]),
                                    np.array([rates(*r) for r in reps]))
        shots = sum(s["shots"] for s in stats)
        excess = [x / idx["normalising_constant"] * DB for s in stats for x in s["excess_ints"]]
        checks.append({"set": setname, "d": d, "T": cfg.rounds, "shots": shots, "fails": sum(s["fails"] for s in stats),
                       "sum_pi": float(full["exact"][3].sum()), "windowed": idx["windowed"], "B": idx["block_rounds"], "eta": idx["eta"],
                       "d_lr_db": idx["d_lr"] * DB, "w_perp_db": idx["w_perp"] * DB,
                       "fraction_equal": sum(s["equal"] for s in stats) / shots,
                       "above_exact": sum(s["excess_count"] for s in stats), "max_excess_db": max(excess, default=0.0),
                       "inequality_violations": sum(s["inequality_violations"] for s in stats),
                       "method": idx.get("method", "stream"),
                       "two_decode_fallback": sum(s.get("two_decode_fallback", 0) for s in stats),
                       "cross_checked": sum(s.get("cross_checked", 0) for s in stats)})
        write_json(OUT / cfg.id / "config.json", info)
        joint_histogram(cfg, full, idx["normalising_constant"])
        print(checks[-1], flush=True)

    rows = []
    for d, c in zip(ds, checks):
        for e in (*COLUMNS, "hard"):
            for tail in TAILS:
                src = "exact" if e == "hard" else e
                p_f, mis, p_l = point[src, tail, d]
                b_f, b_mis, b_l = boot[src, tail, d]
                if e == "hard":
                    mis = np.array([hard_misblame(n) for n in NS])
                    p_l, b_mis = rates(p_f, mis), np.tile(mis, (BOOTS, 1))
                    b_l = np.array([rates(x, mis) for x in b_f])
                    point[e, tail, d], boot[e, tail, d] = (p_f, mis, p_l), (b_f, b_mis, b_l)
                f_lo, f_hi = wilson(c["fails"], c["shots"]) if tail == "direct" else quantiles(b_f)
                for i, n in enumerate(NS):
                    (m_lo, m_hi), (l_lo, l_hi) = quantiles(b_mis[:, i]), quantiles(b_l[:, i])
                    rows.append({"d": d, "T": c["T"], "n": n, "estimator": e, "tail": tail, "p_f": float(p_f),
                                 "resolved": resolved(c, tail), "p_f_lo": float(f_lo), "p_f_hi": float(f_hi), "misblame": float(mis[i]),
                                 "misblame_lo": float(m_lo), "misblame_hi": float(m_hi), "p_L": float(p_l[i]),
                                 "p_L_lo": float(l_lo), "p_L_hi": float(l_hi)})
    write_csv(f"rates_{setname}.csv", rows)

    ratio = []
    for d in ds:
        for tail in TAILS:
            (_, me, le), (_, mf, lf) = point["exact", tail, d], point["fastgap", tail, d]
            be, bf = boot["exact", tail, d], boot["fastgap", tail, d]
            for i, n in enumerate(NS):
                with np.errstate(all="ignore"):
                    ql, qm = quantiles(bf[2][:, i] / be[2][:, i]), quantiles(bf[1][:, i] / be[1][:, i])
                    ratio.append({"d": d, "n": n, "tail": tail, "p_L_ratio": float(lf[i] / le[i]), "p_L_ratio_lo": float(ql[0]),
                                  "p_L_ratio_hi": float(ql[1]), "misblame_ratio": float(mf[i] / me[i]),
                                  "misblame_ratio_lo": float(qm[0]), "misblame_ratio_hi": float(qm[1])})
    write_csv(f"ratios_{setname}.csv", ratio)
    write_csv(f"checks_{setname}.csv", checks)
    fits(setname, ds, point, boot, checks)
    return ds, point, boot, checks


def joint_histogram(cfg, full, nc, width=1.0):
    """Marginal histograms in 1 dB bins: shots, fails and summed pi, for both estimators."""
    rows = []
    for e, (v, shots, fails, pi) in full.items():
        b = (v / nc * DB / width).astype(int)
        for i in np.unique(b):
            k = b == i
            rows.append({"estimator": e, "bin_db": i * width, "shots": int(shots[k].sum()), "fails": int(fails[k].sum()),
                         "sum_pi": float(pi[k].sum())})
    (OUT / cfg.id).mkdir(parents=True, exist_ok=True)
    write_csv(f"{cfg.id}/gap_histograms.csv", rows)


def resolved(check, tail):
    """Enough data for fits and plots. The Rao-Blackwell weights are dominated by shots with a gap near
    0, which are as rare as failures. If sum(pi) is small, such shots are probably missing: the estimate
    is then usually far too low, and the bootstrap cannot see it."""
    return check["fails"] >= 30 if tail == "direct" else check["sum_pi"] >= 30


def fits(setname, ds, point, boot, checks):
    """Fits over the distances that are `resolved`."""
    out = []
    for tail in TAILS:
        use = [d for d, c in zip(ds, checks) if resolved(c, tail)]
        if len(use) < 2:
            continue
        ests = (*COLUMNS, "hard")

        def stack(src, e, k):
            return np.stack([src[e, tail, d][k] for d in use], axis=-1 if k == 0 else -2)

        with np.errstate(all="ignore"):
            lp = {e: np.log(np.stack([point[e, tail, d][2] for d in use])) for e in ests}  # [d, n]
            blp = {e: np.log(np.stack([boot[e, tail, d][2] for d in use], axis=1)) for e in ests}  # [b, d, n]
            lf, blf = np.log([point["exact", tail, d][0] for d in use]), np.log(np.stack([boot["exact", tail, d][0] for d in use], axis=1))
            # One set of weights for all estimators, so that their difference is not a weighting artefact.
            wl, wf = 1 / np.nanstd(blp["exact"], axis=0), 1 / np.nanstd(blf, axis=0)
        inner = fit_rate(use, lf, wf)
        b_inner = np.array([fit_rate(use, x, wf) for x in blf])
        res = {}
        for e in ests:
            for i, n in enumerate((*NS, "joint")):
                pick = (lambda a, i=i, n=n: (a, wl, NS) if n == "joint" else (a[:, i], wl[:, i], None))
                res[e, n] = fit_rate(use, *pick(lp[e])), np.array([fit_rate(use, *pick(x)) for x in blp[e]])
        for e in ests:
            for n in (*NS, "joint"):
                (a, l), b = res[e, n]
                (a0, l0), b0 = res["exact", n]
                row = {"tail": tail, "distances": " ".join(map(str, use)), "n": n, "estimator": e}
                for key, val, reps in (
                        ("lambda", np.exp(l), np.exp(b[:, 1])), ("A", np.exp(a), np.exp(b[:, 0])),
                        ("lambda_over_exact", np.exp(l - l0), np.exp(b[:, 1] - b0[:, 1])),
                        ("A_over_exact", np.exp(a - a0), np.exp(b[:, 0] - b0[:, 0])),
                        ("slope_ratio", l / inner[1], b[:, 1] / b_inner[:, 1])):
                    lo, hi = quantiles(reps)
                    row |= {key: float(val), f"{key}_lo": float(lo), f"{key}_hi": float(hi)}
                out.append(row)
        lo, hi = quantiles(np.exp(b_inner[:, 1]))
        out.append({**{k: "" for k in out[0]}, "tail": tail, "distances": " ".join(map(str, use)), "n": 1, "estimator": "inner",
                    "lambda": float(np.exp(inner[1])), "lambda_lo": float(lo), "lambda_hi": float(hi), "A": float(np.exp(inner[0]))})
    if out:
        write_csv(f"fits_{setname}.csv", out)


def validation(pool, trials=4_000_000):
    """The semi-analytic formula against direct outer Monte Carlo on the same records (§2.3)."""
    cfg, rows = MAIN[5], []
    chunks, _, _ = load(cfg, max_chunks=20)
    fail = np.concatenate([c["fail"] for c in chunks])
    full, *_ = distributions(cfg, pool, 20)
    for e, col in COLUMNS.items():
        value = np.concatenate([c[col] for c in chunks])
        p_f, mis = evaluate(full[e][1:], "direct")
        for n in (2, 4, 8, 16):
            k = trials * (4 if n < 8 else 1)
            bad, single, wrong = monte_carlo(fail, value, n, k, np.random.default_rng(n))
            m = mis[NS.index(n)]
            p = logical_error_rate(p_f, m, n)
            lo, hi = wilson(bad, k)
            mlo, mhi = wilson(wrong, single)
            rows.append({"d": 5, "n": n, "estimator": e, "trials": k, "p_L_formula": p, "p_L_mc": bad / k, "p_L_mc_lo": lo,
                         "p_L_mc_hi": hi, "z": float((bad / k - p) / np.sqrt(p / k)), "misblame_formula": m,
                         "misblame_mc": wrong / single, "misblame_mc_lo": mlo, "misblame_mc_hi": mhi})
    write_csv("validation.csv", rows)


# ---------------------------------------------------------------- plots

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {"exact": ("#2a78d6", "o", "exact gap"), "fastgap": ("#eb6834", "s", "fastgap"), "hard": ("#898781", "^", "hard (random blame)")}


def plots(setname, ds, point, boot, checks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True})

    def draw(ax, e, i, what):
        color, marker, label = STYLE[e]
        x = np.array(ds) + {"exact": -0.12, "fastgap": 0.12, "hard": 0}[e]
        for tail, face in (("rb", color), ("direct", "white")):
            y = np.array([point[e, tail, d][what][i] for d in ds])
            q = np.array([quantiles(boot[e, tail, d][what][:, i]) for d in ds])
            ok = np.isfinite(y) & (y > 0) & np.array([resolved(c, tail) for c in checks])
            if not ok.any():
                continue
            err = np.maximum([y[ok] - q[ok, 0], q[ok, 1] - y[ok]], 0) if e != "hard" or what == 2 else None
            ax.errorbar(x[ok], y[ok], yerr=err, color=color, marker=marker, ms=7, mfc=face, mec=color if tail == "direct" else "white",
                        lw=2 if tail == "rb" else 0, elinewidth=1.2, label=label if tail == "rb" else None, zorder=3 + (tail == "direct"))
        ax.set_yscale("log")
        ax.set_xticks(ds)
        ax.set_xlabel("inner distance d")

    ns = (2, 8, 64)
    ds = [d for d, c in zip(ds, checks) if resolved(c, "rb") or resolved(c, "direct")]
    checks = [c for c in checks if c["d"] in ds]
    for what, name, ylabel in ((2, "p_L", "outer logical error rate p_L"), (1, "misblame", "P(wrong patch blamed | one failure)")):
        fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, constrained_layout=True)
        for ax, n in zip(axes, ns):
            for e in ("hard", "exact", "fastgap"):
                draw(ax, e, NS.index(n), what)
            if what == 2:
                ax.plot(ds, [point["exact", "rb", d][0] for d in ds], color=MUTED, lw=1.2, ls="--", label="one bare patch, p_f", zorder=2)
            ax.set_title(f"n = {n} patches", loc="left", fontsize=10)
        axes[0].set_ylabel(ylabel)
        h, l = axes[0].get_legend_handles_labels()
        h.append(plt.Line2D([], [], color=MUTED, marker="o", mfc="white", lw=0, ms=7))
        fig.legend(h, [*l, "open markers: direct counts"], loc="outside upper center", ncol=5, frameon=False)
        fig.savefig(OUT / f"{name}_{setname}.png", dpi=160)
        plt.close(fig)


def main():
    todo = sys.argv[1:] or ["main", "short", "validation"]
    with ProcessPoolExecutor(4) as pool:
        if "validation" in todo:
            validation(pool)
        for name, configs in (("main", MAIN), ("short", SHORT)):
            if name in todo:
                r = analyse(name, configs, pool)
                plots(name, *r)


if __name__ == "__main__":
    main()
