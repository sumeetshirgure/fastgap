"""E1 analysis: turns the chunk counts into the tracked tables, plots and summary.md.

    python -m experiments.msc.analyze

Definitions (experiments.md §1.4). Gaps are rounded to integer dB as in the published sampler and a
shot is kept when its bin is >= tau. "Attempts" A = shots sampled / shots kept. For the iso-fidelity
comparison the threshold may be randomised inside one bin (keep that bin with probability q), so a
target error rate can be met exactly instead of at the next integer dB.
"""

from __future__ import annotations

import csv
import json
from collections import Counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from experiments.common.provenance import RESULTS, git_commit  # noqa: E402
from experiments.common.stats import wilson  # noqa: E402
from experiments.msc.configs import CONFIGS, CULTIV, HEADLINE, Config  # noqa: E402
from experiments.msc.latency import write_csv  # noqa: E402
from experiments.msc.sampler import raw_dir  # noqa: E402

OUT = RESULTS / "msc"
G = 400  # dB bins
# Attempts per kept state near the paper's lowest-error end-to-end points (its Fig. 2: 80%, 99% and
# 90% discarded). For C3 the exact curve itself ends at 4.4 attempts (78% discarded), so use 4.
PAPER_ATTEMPTS = {"C3-1e-3": 4, "C5-1e-3": 100, "C5-5e-4": 10}
TARGETS = {"C3-1e-3": [1e-4, 1e-5, 3e-6], "C5-1e-3": [1e-6, 1e-7, 1e-8], "C5-5e-4": [1e-7, 1e-8, 1e-9]}
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def tail(x):
    """tail[t] = sum of x over bins >= t."""
    return np.cumsum(np.asarray(x, dtype=float)[::-1])[::-1]


def load(cid: str):
    chash = json.loads((OUT / cid / "index_config.json").read_text())["config"]
    tot, unc, abl, abl_shots = Counter(), Counter(), {}, 0
    joint = np.zeros((2, G, G))
    files = sorted(raw_dir(chash).glob("chunk-*.json"))

    def add(target, counts):
        for k, v in counts.items():
            e, l = k[1:].split(":")
            target[int(k[0] == "E"), int(e), int(l)] += v

    for f in files:
        d = json.loads(f.read_text())
        tot.update({k: d[k] for k in ("shots", "kept", "errors", "violations", "ub_violations", "equal_int", "ties",
                                      "walk_simple", "blossom_shots", "defects")})
        unc.update({int(k): v for k, v in d["uncertain"].items()})
        add(joint, d["joint"])
        if d["ablation"]:
            abl_shots += d["shots"]
            for name, counts in d["ablation"].items():
                add(abl.setdefault(name, np.zeros((2, G, G))), counts)
    return dict(tot, chunks=len(files)), joint, unc, abl, abl_shots


def load_published(cfg: Config):
    if not cfg.published:
        return None
    with open(CULTIV / "assets" / "stats.csv") as f:
        for r in csv.DictReader(f, skipinitialspace=True):
            if r["decoder"].strip() != "desaturation":
                continue
            m = json.loads(r["json_metadata"])
            if (m["c"], m["d1"], m["d2"], m["p"]) == (cfg.circuit_type, cfg.d1, cfg.d2, cfg.p):
                h = np.zeros((2, G))
                for k, v in json.loads(r["custom_counts"]).items():
                    h[int(k[0] == "E"), int(k[1:])] += v
                return {"shots": int(r["shots"]), "discards": int(r["discards"]), "errors": int(r["errors"]), "hist": h}
    raise LookupError(cfg.id)


# ---------------------------------------------------------------------------- iso-fidelity


def attempts_at(eps, kept_bins, err_bins):
    """Fewest attempts that reach error rate <= eps with a (randomised) threshold. The inputs are
    per-bin rates per sampled shot."""
    K, E = tail(kept_bins), tail(err_bins)
    best = 0.0
    for t in range(G):
        k1, e1 = (K[t + 1], E[t + 1]) if t + 1 < G else (0.0, 0.0)
        kb, eb = kept_bins[t], err_bins[t]
        if kb <= 0 and eb <= 0:
            continue
        if K[t] > 0 and E[t] <= eps * K[t]:
            q = 1.0
        elif eb > eps * kb and e1 <= eps * k1:
            q = (eps * k1 - e1) / (eb - eps * kb)
        else:
            continue
        best = max(best, k1 + q * kb)
        if q == 1.0:
            break  # lower thresholds were tried first, so this keeps the most
    return 1 / best if best > 0 else np.inf


def estimators(joint, shots, pub):
    """Per-bin rates (kept, errors) for the exact gap and two error models for the lower bound.

    bound: errors(lb >= tau) <= errors(exact >= tau), rigorous.
    model: P(fail | exact, lb) = P(fail | exact), with P(fail | exact) from stats.csv. Wherever our
    own errors can test it, this overestimates the errors of the lower bound (model_check.csv).
    """
    N = joint.sum(axis=0) / shots
    pk = pub["hist"].sum(axis=0)
    p_err = np.divide(pub["hist"][1], pk, out=np.zeros(G), where=pk > 0)
    e_exact = pub["hist"][1] / pub["shots"]
    return {"exact": (N.sum(axis=1), e_exact), "bound": (N.sum(axis=0), e_exact), "model": (N.sum(axis=0), p_err @ N)}


def eps_at_attempts(attempts, kept_bins, err_bins):
    K, E = tail(kept_bins), tail(err_bins)
    t = int(np.max(np.flatnonzero(K >= 1 / attempts)))
    k1, e1 = K[t + 1], E[t + 1]
    q = (1 / attempts - k1) / kept_bins[t]
    return (e1 + q * err_bins[t]) * attempts


def iso_rows(cid, joint, shots, pub, boots=200, only_paper=False):
    if pub is None:
        return []
    rng = np.random.default_rng(0)
    est = estimators(joint, shots, pub)
    targets = [("paper point", eps_at_attempts(PAPER_ATTEMPTS[cid], *est["exact"]))]
    if not only_paper:
        targets = [(f"{e:.0e}", e) for e in TARGETS[cid]] + targets
    reps = []
    for _ in range(boots):
        ph = np.stack([pub["hist"][0], rng.poisson(pub["hist"][1])]).astype(float)
        reps.append(estimators(rng.poisson(joint).astype(float), shots, dict(pub, hist=ph)))
    K, E = tail(est["exact"][0]), tail(pub["hist"][1])
    rows = []
    for label, eps in targets:
        a = {n: attempts_at(eps, *est[n]) for n in est}
        row = {"config": cid, "target": label, "eps": eps, "A_exact": a["exact"],
               "published_errors_kept": int(E[int(np.argmin(np.abs(1 / np.maximum(K, 1e-30) - a["exact"])))])}
        for n in ("bound", "model"):
            r = [attempts_at(eps, *x[n]) / attempts_at(eps, *x["exact"]) for x in reps]
            r = np.array([v for v in r if np.isfinite(v)] or [np.nan])
            row.update({f"A_lb_{n}": a[n], f"ratio_{n}": a[n] / a["exact"], f"ratio_{n}_lo": float(np.quantile(r, .025)),
                        f"ratio_{n}_hi": float(np.quantile(r, .975)), f"extra_{n}": a[n] - a["exact"]})
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------- tables


def validation_row(cid, tot, joint, pub):
    own = joint.sum(axis=2)
    row = {"config": cid, "shots": tot["shots"], "kept": tot["kept"], "survival": tot["kept"] / tot["shots"],
           "errors": tot["errors"], "error_rate_kept": tot["errors"] / tot["kept"], "violations": tot["violations"]}
    if pub is None:
        return row | {k: "" for k in ("pub_survival", "z_survival", "pub_error_rate_kept", "z_error_rate", "max_cdf_diff", "ks_1pct_critical")}
    pk = pub["shots"] - pub["discards"]
    s, e = pk / pub["shots"], pub["errors"] / pk

    def z(k, n, p, pn):
        return float((k / n - p) / np.sqrt(p * (1 - p) * (1 / n + 1 / pn)))

    a, b = own.sum(axis=0) / tot["kept"], pub["hist"].sum(axis=0) / pk
    return row | {"pub_survival": s, "z_survival": z(tot["kept"], tot["shots"], s, pub["shots"]),
                  "pub_error_rate_kept": e, "z_error_rate": z(tot["errors"], tot["kept"], e, pk),
                  "max_cdf_diff": float(np.abs(np.cumsum(a - b)).max()), "ks_1pct_critical": 1.63 / np.sqrt(tot["kept"])}


def curve_rows(cid, tot, joint, unc, pub):
    N, S = joint.sum(axis=0), tot["shots"]
    ke, kl = tail(N.sum(axis=1)), tail(N.sum(axis=0))
    ee, el = tail(joint[1].sum(axis=1)), tail(joint[1].sum(axis=0))
    est = estimators(joint, S, pub) if pub else None
    rows = []
    for t in range(int(np.max(np.flatnonzero(N.sum(axis=1)))) + 1):
        if kl[t] < 100:
            break
        lo, hi = wilson(el[t], kl[t])
        r = {"config": cid, "tau_db": t, "keep_exact": ke[t] / S, "keep_lb": kl[t] / S, "A_exact": S / ke[t],
             "A_lb": S / kl[t], "A_ratio": ke[t] / kl[t], "errors_exact": int(ee[t]), "errors_lb": int(el[t]),
             "eps_exact_direct": ee[t] / ke[t], "eps_lb_direct": el[t] / kl[t], "eps_lb_lo": lo, "eps_lb_hi": hi,
             "uncertain_fraction_of_kept": unc.get(t, 0) / tot["kept"]}
        for n in ("exact", "bound", "model"):
            r[f"eps_{n}_published"] = tail(est[n][1])[t] / tail(est[n][0])[t] if est else ""
        rows.append(r)
    return rows


def fixed_keep_rows(cid, curves):
    base = curves[0]["keep_exact"]
    out = []
    for frac in (.9, .7, .5, .3, .1):
        c = min(curves, key=lambda r: abs(r["keep_exact"] / base - frac))
        if out and out[-1]["tau_db"] == c["tau_db"]:
            continue  # the exact gap has a large mass at its maximum, so small fractions do not exist
        out.append({"config": cid, "gap_stage_keep": c["keep_exact"] / base, "tau_db": c["tau_db"], "A_exact": c["A_exact"],
                    "A_lb": c["A_lb"], "A_ratio": c["A_ratio"], "uncertain_fraction": c["uncertain_fraction_of_kept"]})
    return out


def tightness_row(cid, tot, joint):
    N = joint.sum(axis=0)
    e, l = np.indices(N.shape)
    diff, w = (e - l).ravel(), N.ravel() / N.sum()
    h = np.bincount(diff[w > 0], weights=w[w > 0], minlength=G)
    c = np.cumsum(h)
    return {"config": cid, "equal_int": tot["equal_int"] / tot["kept"], "mean_db": float((diff * w).sum()),
            "p90_db": int(np.argmax(c >= .9)), "p99_db": int(np.argmax(c >= .99)), "within_1db": float(c[1]),
            "walk_simple": tot["walk_simple"] / tot["kept"], "blossom_shots": tot["blossom_shots"] / tot["kept"],
            "mean_defects": tot["defects"] / tot["kept"]}, [
        {"config": cid, "shortfall_db": i, "fraction": float(v)} for i, v in enumerate(h) if v > 0]


def direct_rows(cid, tot, joint, pub):
    """Iso-fidelity from our own errors only: the error rate of the lower bound at tau, and the
    attempts the exact gap needs for that same rate. The upper Wilson end gives the largest ratio."""
    if pub is None:
        return []
    est, S = estimators(joint, tot["shots"], pub), tot["shots"]
    K, El, Ee = tail(joint.sum(axis=(0, 1))), tail(joint[1].sum(axis=0)), tail(joint[1].sum(axis=1))
    rows = []
    for t in range(10, 61, 10):
        if El[t] < 10:
            break
        lo, hi = wilson(El[t], K[t])
        a = {n: attempts_at(e, *est["exact"]) for n, e in (("mid", El[t] / K[t]), ("lo", lo), ("hi", hi))}
        if not np.isfinite(list(a.values())).all():
            break  # the interval reaches below the lowest rate the exact gap attains
        rows.append({"config": cid, "tau_db": t, "errors_exact": int(Ee[t]), "errors_lb": int(El[t]), "eps_lb": El[t] / K[t],
                     "eps_lo": lo, "eps_hi": hi, "A_lb": S / K[t], "A_exact_same_eps": a["mid"],
                     "ratio": S / K[t] / a["mid"], "ratio_lo": S / K[t] / a["lo"], "ratio_hi": S / K[t] / a["hi"]})
    return rows


def model_check_rows(cid, joint, pub):
    """Tests the model's assumption on our own errors: observed errors with lb >= tau against the
    number predicted from our own P(fail | exact), so the published statistics play no part."""
    if pub is None:
        return []
    obs = tail(joint[1].sum(axis=0))
    pred = tail(estimators(joint, 1, {"hist": joint.sum(axis=2), "shots": 1})["model"][1])
    return [{"config": cid, "tau_db": t, "observed_errors_lb": int(obs[t]), "predicted_errors_lb": float(pred[t]),
             "z": float((obs[t] - pred[t]) / np.sqrt(max(pred[t], 1e-9)))} for t in range(0, 61, 10) if pred[t] > 1]


def ablation_rows(cid, abl, shots, pub, lat):
    rows = []
    for name, j in abl.items():
        s, k = name.split("/")
        N = j.sum(axis=0)
        ke, kl = tail(N.sum(axis=1)), tail(N.sum(axis=0))
        t = int(np.argmin(np.abs(ke / ke[0] - .5)))
        e, l = np.indices(N.shape)
        iso = iso_rows(cid, j, shots, pub, boots=50, only_paper=True)
        x = lat.get((cid, s, k), {})
        rows.append({"config": cid, "strategy": s, "K": int(k), "landmarks": x.get("landmarks", ""),
                     "kept": int(N.sum()), "mean_shortfall_db": float(((e - l) * N).sum() / N.sum()),
                     "equal_bin": float(np.trace(N) / N.sum()), "ratio_at_half_keep": ke[t] / kl[t] if kl[t] else np.inf,
                     "ratio_paper_model": iso[0]["ratio_model"] if iso else "",
                     "ratio_paper_bound": iso[0]["ratio_bound"] if iso else "",
                     "index_kB": int(x["index_bytes"]) / 1e3 if x else "",
                     "t_gap_median_us": float(x["t_gap_median_us"]) if x else "",
                     "t_gap_p99_us": float(x["t_gap_p99_us"]) if x else "", "headline": (s, int(k)) == HEADLINE})
    return rows


# ---------------------------------------------------------------------------- plots


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color="#e6e6e6", lw=.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def plain_log(axis):
    axis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def plots(cid, curves, pub):
    c = {k: np.array([r[k] if r[k] != "" else np.nan for r in curves], dtype=float) for k in curves[0] if k != "config"}
    fig, axes = plt.subplots(1, 2 if pub else 1, figsize=(10 if pub else 5.4, 3.9), squeeze=False)
    ax = axes[0, 0]
    ax.plot(c["tau_db"], c["A_exact"], color=BLUE, lw=2, label="exact gap (two decodes)")
    ax.plot(c["tau_db"], c["A_lb"], color=ORANGE, lw=2, label="fastgap lower bound")
    ax.set_yscale("log")
    plain_log(ax.yaxis)
    style(ax, f"{cid}: attempts against threshold", "gap threshold τ (dB)", "attempts per kept state")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    if pub:
        ax = axes[0, 1]
        ax.plot(c["A_exact"], c["eps_exact_published"], color=BLUE, lw=2, label="exact gap (errors: stats.csv)")
        ax.plot(c["A_lb"], c["eps_model_published"], color=ORANGE, lw=2, label="fastgap, independence estimate")
        ax.plot(c["A_lb"], c["eps_bound_published"], color=ORANGE, lw=1.5, ls="--", label="fastgap, rigorous upper bound")
        ok = c["errors_lb"] >= 20
        ok &= np.arange(len(ok)) % 6 == 0
        y = c["eps_lb_direct"][ok]
        ax.errorbar(c["A_lb"][ok], y, yerr=[y - c["eps_lb_lo"][ok], c["eps_lb_hi"][ok] - y], fmt="o", ms=5,
                    color=ORANGE, mec="white", lw=1, label="fastgap, our own errors (95%)")
        ax.set_xscale("log")
        plain_log(ax.xaxis)
        ax.set_yscale("log")
        style(ax, f"{cid}: error rate against attempts", "attempts per kept state", "logical error per kept state")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / cid / "curves.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------- summary


def md(rows, cols):
    """cols: (header, key or function, format)."""
    out = ["| " + " | ".join(h for h, _, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for _, k, f in cols:
            v = k(r) if callable(k) else r[k]
            cells.append("–" if v == "" else "not reached" if isinstance(v, float) and np.isinf(v) else (f.format(v) if f else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def read_csv(name):
    p = OUT / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def main():
    lat = {(r["config"], r["strategy"], r["K"]): r for r in read_csv("ablation_latency.csv")}
    T = {k: [] for k in ("validation", "curves", "fixed", "tight", "hist", "iso", "direct", "model", "ablation")}
    for cid, cfg in CONFIGS.items():
        if not (OUT / cid / "index_config.json").exists():
            continue
        tot, joint, unc, abl, abl_shots = load(cid)
        if not tot.get("kept"):
            continue
        assert tot["violations"] == 0 and tot["ub_violations"] == 0
        pub = load_published(cfg)
        f, e, l = np.nonzero(joint)
        with open(OUT / cid / "joint_counts.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["fail", "gap_exact_db", "gap_lb_db", "count"])
            w.writerows(zip(f.tolist(), e.tolist(), l.tolist(), joint[f, e, l].astype(int).tolist()))
        T["validation"].append(validation_row(cid, tot, joint, pub))
        curves = curve_rows(cid, tot, joint, unc, pub)
        T["curves"] += curves
        T["fixed"] += fixed_keep_rows(cid, curves)
        t, h = tightness_row(cid, tot, joint)
        T["tight"].append(t)
        T["hist"] += h
        T["iso"] += iso_rows(cid, joint, tot["shots"], pub)
        T["direct"] += direct_rows(cid, tot, joint, pub)
        T["model"] += model_check_rows(cid, joint, pub)
        T["ablation"] += ablation_rows(cid, abl, abl_shots, pub, lat)
        plots(cid, curves, pub)
        print(cid, tot, flush=True)
    names = {"validation": "validation", "curves": "discard_curves", "fixed": "fixed_threshold", "tight": "tightness",
             "hist": "shortfall_histogram", "iso": "iso_fidelity", "direct": "iso_fidelity_direct", "model": "model_check", "ablation": "ablation"}
    for k, n in names.items():
        write_csv(OUT / f"{n}.csv", T[k])

    L = read_csv("latency.csv")

    def lat_cell(q, t="1"):
        def f(r):
            x = next(x for x in L if (x["config"], x["quantity"], x["threads"]) == (r["config"], q, t))
            return " / ".join(f"{float(x[c]):.3g}" for c in ("median_us", "p99_us", "p99.9_us"))
        return f

    ratios = read_csv("latency_ratios.csv")
    one = [r for r in ratios if r["threads"] == "1"]
    ci = lambda n: lambda r: "not reached" if not np.isfinite(r[f"ratio_{n}"]) else f"{r[f'ratio_{n}']:.3f} ({r[f'ratio_{n}_lo']:.3f}–{r[f'ratio_{n}_hi']:.3f})"  # noqa: E731
    cpu = lambda r: float(next(x for x in L if (x["config"], x["quantity"], x["threads"]) ==  # noqa: E731
                               (r["config"], "t_decode + t_gap", r["threads"]))["cpu_us_per_shot"])
    num = lambda k: lambda r: float(r[k])  # noqa: E731
    # Waiting cost: every shot that passes postselection holds the full patch until the keep/discard
    # decision, at 1 us per round.
    wait = []
    for r in T["iso"]:
        if r["target"] != "paper point":
            continue
        q, surv = {3: 454, 5: 463}[CONFIGS[r["config"]].d1], T["validation"][[v["config"] for v in T["validation"]].index(r["config"])]["survival"]
        mean = {x["quantity"]: float(x["mean_us"]) for x in L if x["config"] == r["config"] and x["threads"] == "1"}
        for name, t, a in (("two decodes, exact gap", mean["t_exact"], r["A_exact"]), ("fastgap", mean["t_decode + t_gap"], r["A_lb_model"])):
            wait.append({"config": r["config"], "method": name, "mean_latency_us": t, "attempts": a,
                         "waiting_qubit_rounds_per_kept_state": q * t * surv * a})
    write_csv(OUT / "waiting_cost.csv", wait)
    infos = [json.loads((OUT / r["config"] / "index_config.json").read_text()) for r in T["validation"]]
    tables = {
        "configs": md(infos, [("config", "id", "")] + [(f"`{k}`", k, "") for k in ("d1", "d2", "r1", "r2", "p")]
                      + [("circuit type", lambda r: f"`{r['circuit_type']}`", "")]),
        "wait": md(wait, [("config", "config", ""), ("method", "method", ""), ("mean latency (µs = rounds)", "mean_latency_us", "{:.1f}"),
                          ("attempts", "attempts", "{:.2f}"), ("waiting qubit·rounds per kept state", "waiting_qubit_rounds_per_kept_state", "{:,.0f}")]),
        "latency": md(one, [("config", "config", ""), ("one decode", lat_cell("t_decode"), ""), ("gap work", lat_cell("t_gap"), ""),
                            ("**decode + gap**", lat_cell("t_decode + t_gap"), ""), ("**two forced decodes**", lat_cell("t_exact"), ""),
                            ("speed-up, median", num("speedup_median"), "{:.1f}×"), ("speed-up, p99", num("speedup_p99"), "{:.1f}×")]),
        "threads": md(ratios, [("config", "config", ""), ("threads", "threads", ""),
                               ("decode + gap (µs)", lambda r: lat_cell("t_decode + t_gap", r["threads"])(r), ""),
                               ("gap / decode, median", num("gap_over_decode_median"), "{:.2f}"),
                               ("core-µs per shot", cpu, "{:.0f}")]),
        "validation": md(T["validation"], [("config", "config", ""), ("shots", "shots", "{:,}"), ("kept", "kept", "{:,}"),
                                           ("survival", "survival", "{:.4%}"), ("published", "pub_survival", "{:.4%}"), ("z", "z_survival", "{:+.1f}"),
                                           ("error rate among kept", "error_rate_kept", "{:.3e}"), ("published", "pub_error_rate_kept", "{:.3e}"),
                                           ("z", "z_error_rate", "{:+.1f}"), ("gap CDF, max difference", "max_cdf_diff", "{:.1e}"),
                                           ("1% critical value", "ks_1pct_critical", "{:.1e}")]),
        "iso": md(T["iso"], [("config", "config", ""), ("target", "target", ""), ("ε", "eps", "{:.2g}"), ("published errors above τ", "published_errors_kept", "{:,}"),
                             ("attempts, exact", "A_exact", "{:.2f}"), ("attempts, fastgap (estimate)", "A_lb_model", "{:.2f}"),
                             ("**relative retry rate, estimate**", ci("model"), ""), ("**rigorous upper bound**", ci("bound"), "")]),
        "direct": md(T["direct"], [("config", "config", ""), ("τ (dB)", "tau_db", ""), ("errors kept, exact", "errors_exact", "{:,}"),
                                   ("errors kept, fastgap", "errors_lb", "{:,}"), ("ε, fastgap", lambda r: f"{r['eps_lb']:.1e} ({r['eps_lo']:.1e}–{r['eps_hi']:.1e})", ""),
                                   ("attempts, fastgap", "A_lb", "{:.2f}"), ("attempts, exact gap at the same ε", "A_exact_same_eps", "{:.2f}"),
                                   ("**ratio**", lambda r: f"{r['ratio']:.3f} ({r['ratio_lo']:.3f}–{r['ratio_hi']:.3f})", "")]),
        "fixed": md(T["fixed"], [("config", "config", ""), ("kept by exact gap", "gap_stage_keep", "{:.0%}"), ("τ (dB)", "tau_db", ""),
                                 ("attempts, exact", "A_exact", "{:.2f}"), ("attempts, fastgap", "A_lb", "{:.2f}"), ("ratio", "A_ratio", "{:.3f}"),
                                 ("uncertain", "uncertain_fraction", "{:.1%}")]),
        "tight": md(T["tight"], [("config", "config", ""), ("defects per shot", "mean_defects", "{:.0f}"), ("exactly equal", "equal_int", "{:.1%}"),
                                 ("within 1 dB bin", "within_1db", "{:.1%}"), ("mean shortfall (dB)", "mean_db", "{:.2f}"), ("p90", "p90_db", ""),
                                 ("p99", "p99_db", ""), ("shots with blossoms", "blossom_shots", "{:.1%}"), ("simple walk", "walk_simple", "{:.2%}")]),
        "model": md(T["model"], [("config", "config", ""), ("τ (dB)", "tau_db", ""), ("observed", "observed_errors_lb", "{:,}"),
                                 ("predicted", "predicted_errors_lb", "{:,.1f}"), ("z", "z", "{:+.1f}")]),
        "ablation": md(T["ablation"], [("config", "config", ""), ("strategy", "strategy", ""), ("K", "K", ""), ("landmarks placed", "landmarks", ""),
                                       ("mean shortfall (dB)", "mean_shortfall_db", "{:.2f}"), ("ratio at 50% keep", "ratio_at_half_keep", "{:.3f}"),
                                       ("retry at paper point, est.", "ratio_paper_model", "{:.3f}"), ("bound", "ratio_paper_bound", "{:.3f}"),
                                       ("index (kB)", "index_kB", "{:.0f}"), ("gap median (µs)", "t_gap_median_us", "{:.1f}"), ("p99", "t_gap_p99_us", "{:.1f}")]),
        "diagnosis": md([r for c in CONFIGS for r in read_csv(f"{c}/failure_diagnosis.csv")],
                        [("config", "config", ""), ("shots", lambda r: "failing" if r["failing"] == "1" else "correct", ""),
                         ("number", num("shots"), "{:,.0f}"), ("defects in the graft", lambda r: f"{r['graft_defects']} ± {r['graft_defects_se']}", ""),
                         ("shortfall, landmarks (dB)", lambda r: f"{r['shortfall_landmarks_db']} ± {r['shortfall_landmarks_se']}", ""),
                         ("shortfall, exact distances (dB)", num("shortfall_exact_distances_db"), "{:.2f}")]),
        "cultivation_commit": git_commit(CULTIV),
    }
    tpl = OUT.parents[1] / "msc" / "summary_template.md"
    if tpl.exists():
        text = tpl.read_text()
        for k, v in tables.items():
            text = text.replace("{{" + k + "}}", v)
        assert "{{" not in text, "unfilled placeholder"
        (OUT / "summary.md").write_text(text)
    else:
        for k, v in tables.items():
            print(f"\n## {k}\n{v}")


if __name__ == "__main__":
    main()
