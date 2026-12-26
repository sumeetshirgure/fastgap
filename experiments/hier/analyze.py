"""E3 results (experiments.md §3.6, §3.7).  python -m experiments.hier.analyze

Reads the per-point JSON files of outer.py and writes results/hier/*.csv and the plots.

Thresholds. In all of them Phi^-1(p_L) is taken as a function of p_in (a finite-length BP waterfall is
close to a Gaussian CDF there).
  - level thresholds: p_in where p_L = 0.5, 0.1 or 0.01, interpolated linearly between measured points;
  - pseudothreshold: p_in where p_L = 1 - (1 - p_in)^140. Near p_in = 0.1 this asks for a success
    probability of 1e-6 and less, so it is an EXTRAPOLATION of a straight line through the measured
    points with FIT_WINDOW[0] < p_L and a success probability above FIT_WINDOW[1].
The bootstrap redraws the outer trials (jointly for the three estimators), not the inner records.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from experiments.common.provenance import RAW, RESULTS, write_json
from experiments.common.stats import wilson
from experiments.hier.configs import KINDS, SHOTS, configs
from experiments.hier.outer import ESTIMATORS

OUT = RESULTS / "hier"
LEVELS = (0.5, 0.1, 0.01)
K = 140
FIT_WINDOW = (0.05, 2e-4)
#: p_in windows for the exponent. Each curve has two regimes: a shallow one that BP trapping sets cause
#: ("low") and the waterfall above it. The windows are the same for `exact` and `fastgap`.
ALPHA_WINDOWS = {"hard": {"low": (0.005, 0.045), "waterfall": (0.035, 0.06)},
                 "exact": {"low": (0.035, 0.07), "waterfall": (0.07, 0.1)},
                 "fastgap": {"low": (0.035, 0.07), "waterfall": (0.07, 0.1)}}
BOOTS = 1000


def reference(p):
    return -np.expm1(K * np.log1p(-p))


def read_points(key):
    out = []
    for cfg in configs(*key):
        path = RAW / "hier" / "outer" / f"{cfg.id}.json"
        if path.exists():
            out.append(json.loads(path.read_text()))
    return sorted(out, key=lambda r: r["p_in"])


def failures_from_joint(joint):
    masks = np.arange(joint.shape[-1])
    return np.stack([(joint * (masks >> k & 1)).sum(axis=-1) for k in range(len(ESTIMATORS))], axis=-1)


def level_threshold(p_in, p_l, level):
    """First upward crossing of `level`."""
    y = norm.ppf(np.clip(p_l, 1e-12, 1 - 1e-12))
    z = norm.ppf(level)
    for i in range(len(y) - 1):
        if y[i] < z <= y[i + 1]:
            return p_in[i] + (z - y[i]) / (y[i + 1] - y[i]) * (p_in[i + 1] - p_in[i])
    return np.nan


def waterfall_fit(p_in, p_l, trials):
    ok = (p_l > FIT_WINDOW[0]) & (1 - p_l > FIT_WINDOW[1])
    if ok.sum() < 2:
        return None
    y = norm.ppf(p_l[ok])
    weight = norm.pdf(y) * np.sqrt(trials[ok] / (p_l[ok] * (1 - p_l[ok])))
    return np.polyfit(p_in[ok], y, 1, w=weight)


def pseudothreshold(p_in, p_l, trials):
    fit = waterfall_fit(p_in, p_l, trials)
    if fit is None:
        return np.nan

    def f(p):  # log success of the code minus log success of 140 bare blocks
        return norm.logsf(np.polyval(fit, p)) - K * np.log1p(-p)
    grid = np.linspace(0.03, 0.4, 200)
    v = f(grid)
    i = np.flatnonzero((v[:-1] > 0) & (v[1:] <= 0))
    return brentq(f, grid[i[0]], grid[i[0] + 1]) if len(i) else np.nan


def exponent(p_in, p_l, trials, window):
    ok = (p_in > window[0]) & (p_in < window[1]) & (p_l > 0)
    if ok.sum() < 2:
        return np.nan, 0
    w = np.sqrt(p_l[ok] * trials[ok] / np.maximum(1 - p_l[ok], 1e-9))
    return np.polyfit(np.log(p_in[ok]), np.log(p_l[ok]), 1, w=w)[0], int(ok.sum())


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def interval(x):
    x = x[np.isfinite(x)]
    return (np.nan, np.nan) if len(x) < BOOTS / 2 else tuple(map(float, np.quantile(x, (0.025, 0.975))))


def analyse(key):
    pts = read_points(key)
    p_in = np.array([r["p_in"] for r in pts])
    trials = np.array([r["trials"] for r in pts])
    joint = np.array([r["joint"] for r in pts])
    p_l = failures_from_joint(joint) / trials[:, None]
    assert np.array_equal(failures_from_joint(joint), [r["failures"] for r in pts])
    rng = np.random.default_rng(key[1])
    reps = np.stack([failures_from_joint(rng.multinomial(n, j / n, BOOTS)) / n for n, j in zip(trials, joint)], axis=1)

    points = []
    for i, r in enumerate(pts):
        row = {"kind": key[0], "d": r["d"], "T": r["T"], "p": r["p"], "records": r["records"], "B": r["index"]["block_rounds"],
               "eta": r["index"]["eta"], "windowed": r["index"]["windowed"], "p_in": r["p_in"], "trials": r["trials"],
               "fraction_equal": r["fraction_equal"], "above_exact": r["above_exact"], "violations": r["violations"]}
        for k, e in enumerate(ESTIMATORS):
            lo, hi = wilson(r["failures"][k], r["trials"])
            row |= {f"p_L_{e}": float(p_l[i, k]), f"p_L_{e}_lo": float(lo), f"p_L_{e}_hi": float(hi),
                    f"logical_errors_{e}": r["logical_errors"][k], f"bits_{e}": r["bits"][k]}
        d = reps[:, i, 2] - reps[:, i, 1]
        row |= {"diff_fastgap_exact": float(p_l[i, 2] - p_l[i, 1]), "diff_lo": interval(d)[0], "diff_hi": interval(d)[1]}
        points.append(row)

    rows = []
    for name, f in [(f"p_L={v:g}", lambda y, v=v: level_threshold(p_in, y, v)) for v in LEVELS] + [
            ("pseudothreshold (extrapolated)", lambda y: pseudothreshold(p_in, y, trials))]:
        val = [f(p_l[:, k]) for k in range(3)]
        b = np.array([[f(reps[j, :, k]) for k in range(3)] for j in range(BOOTS)])
        row = {"kind": key[0], "d": key[1], "T": pts[0]["T"], "threshold": name}
        for k, e in enumerate(ESTIMATORS):
            row |= {e: float(val[k]), f"{e}_lo": interval(b[:, k])[0], f"{e}_hi": interval(b[:, k])[1]}
        kept = (val[2] - val[0]) / (val[1] - val[0])
        lo, hi = interval((b[:, 2] - b[:, 0]) / (b[:, 1] - b[:, 0]))
        rows.append(row | {"gain_kept": float(kept), "gain_kept_lo": lo, "gain_kept_hi": hi})

    alphas = []
    for k, e in enumerate(ESTIMATORS):
        for regime, window in ALPHA_WINDOWS[e].items():
            a, n = exponent(p_in, p_l[:, k], trials, window)
            lo, hi = interval(np.array([exponent(p_in, x[:, k], trials, window)[0] for x in reps]))
            alphas.append({"kind": key[0], "d": key[1], "T": pts[0]["T"], "estimator": e, "regime": regime, "alpha": float(a),
                           "alpha_lo": lo, "alpha_hi": hi, "points": n, "p_in_window": f"{window[0]}..{window[1]}"})
    write_json(OUT / "configs" / f"{key[0]}-d{key[1]}.json",
               [{k: r[k] for k in ("p", "p_in", "config", "fastgap", "index", "calibration")} for r in pts])
    return points, rows, alphas


INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {"hard": ("#898781", "^", "hard information"), "exact": ("#2a78d6", "o", "exact gap"), "fastgap": ("#eb6834", "s", "fastgap")}
TITLES = {"d": "T = d", "10d": "T = 10d", "derived": "T derived (912d + 8)"}


def plot(points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True})
    for kind in KINDS:
        ds = sorted({r["d"] for r in points if r["kind"] == kind})
        if not ds:
            continue
        fig, axes = plt.subplots(1, len(ds), figsize=(max(3.1 * len(ds), 6.4), 3.9), sharey=True, squeeze=False, constrained_layout=True)
        for ax, d in zip(axes[0], ds):
            rows = [r for r in points if r["kind"] == kind and r["d"] == d]
            x = np.array([r["p_in"] for r in rows])
            for e in ESTIMATORS:
                color, marker, label = STYLE[e]
                y, lo, hi = (np.array([r[f"p_L_{e}{s}"] for r in rows]) for s in ("", "_lo", "_hi"))
                ok = y > 0
                ax.errorbar(x[ok], y[ok], yerr=[(y - lo)[ok], (hi - y)[ok]], color=color, marker=marker, lw=2, elinewidth=1.1,
                            ms=8 if e == "exact" else 6, mec="white", mew=0.8, label=label)
            g = np.geomspace(0.01, 0.25, 100)
            ax.plot(g, reference(g), color=MUTED, lw=1.2, ls="--", label="140 bare blocks, 1 − (1 − p_in)^140")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.009, 0.25)
            ax.set_ylim(1e-6, 1.6)
            ax.set_xticks([0.01, 0.03, 0.1, 0.2], ["0.01", "0.03", "0.1", "0.2"])
            ax.minorticks_off()
            ax.set_title(f"d = {d}, {TITLES[kind]}", loc="left", fontsize=10)
            ax.set_xlabel("inner failure rate p_in")
        axes[0, 0].set_ylabel("outer logical error rate p_L")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4 if len(ds) > 2 else 2, frameon=False)
        fig.savefig(OUT / f"p_L_{kind}.png", dpi=160)
        plt.close(fig)


def record_scatter():
    """Effect of the number of inner records, from outer.py --replicates. p_L is moved to p_in = 0.0857 with
    the local slope; a shift of ln p_L divided by the slope is a relative shift of the threshold."""
    rows = json.loads((RAW / "hier" / "outer-replicates.json").read_text())
    slope, ref, hard = 14.0, 0.0857, 0.0455  # hard: threshold between p_L = 0.1 and 0.01
    out = []
    for key in dict.fromkeys((r["id"], r["records"]) for r in rows):
        sel = [r for r in rows if (r["id"], r["records"]) == key]
        e, f = (np.array([np.log(r[f"p_L_{n}"]) - slope * np.log(r["outer_p_in"] / ref) for r in sel]) for n in ("exact", "fastgap"))
        out.append({"id": key[0], "records": key[1], "subsets": len(sel), "p_L_exact": float(np.exp(e.mean())),
                    "p_L_fastgap": float(np.exp(f.mean())), "sd_ln_p_L_exact": float(e.std(ddof=1)),
                    "sd_ln_ratio": float((f - e).std(ddof=1)), "sd_threshold_relative": float(e.std(ddof=1) / slope),
                    "sd_gain_kept": float((f - e).std(ddof=1) / slope * ref / (ref - hard))})
    write_csv("record_scatter.csv", out)


def main():
    points, thresholds, alphas = [], [], []
    keys = [key for key in SHOTS if len(read_points(key)) >= 4]
    with ProcessPoolExecutor(4) as pool:
        for a, b, c in pool.map(analyse, keys):
            points, thresholds, alphas = points + a, thresholds + b, alphas + c
    write_csv("points.csv", points)
    write_csv("thresholds.csv", thresholds)
    write_csv("exponents.csv", alphas)
    for name in ("convergence", "ablation", "extrapolation"):
        path = RAW / "hier" / f"outer-{name}.json"
        if path.exists():
            rows = json.loads(path.read_text())
            write_csv(f"{name}.csv", [{**{k: v for k, v in r.items() if not isinstance(v, list)},
                                       **{f"p_L_{e}": r["failures"][k] / r["trials"] for k, e in enumerate(ESTIMATORS)},
                                       **({f"bits_{e}": r["bits"][k] for k, e in enumerate(ESTIMATORS)} if "bits" in r else {})}
                                      for r in rows])
    if (RAW / "hier" / "outer-replicates.json").exists():
        record_scatter()
    plot(points)


if __name__ == "__main__":
    main()
