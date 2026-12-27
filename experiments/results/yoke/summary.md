# E2. Iceberg (1D yoke) outer code: does the distance doubling survive a lower-bound gap?

Plan: `experiments.md` §2. Code: `experiments/yoke/`, `experiments/common/cuboid.py`.
Sampled 2026-12-25.

## Result

- **The doubling of the exponent survives.** For n = 2 patches and T = 10d, `log λ / log λ_i` is
  2.03 [2.01, 2.06] with fastgap and 2.06 [2.04, 2.08] with the exact gap. Theory predicts about 2.
- **There is a small, measurable cost, and it grows with d.** The outer error rate with fastgap is
  5% higher at d = 5, 10% at d = 7, 19% at d = 9 and 26% [15%, 32%] at d = 11 (n = 2, direct counts).
  Equivalently, the fitted λ is 2.5% smaller. At d = 11 this costs as much as lowering d by 0.11.
- **Soft information matters far more than the choice of gap.** At d = 9 and n = 8, blaming a random
  patch gives p_L = 1.7e-4. The exact gap gives 1.6e-7 and fastgap 1.9e-7.
- **The per-shot inequality `gap_win ≤ 2W^c − η d_LR` held on all 268 million windowed shots**, with
  η = 1 at every d.
- d = 13 is not resolved: 3e6 shots contain no failure. It is excluded from every fit.

## What was simulated

- **Inner level.** Rotated surface-code Z memory from `stim.Circuit.generated`, all four noise
  arguments p = 1e-3, T = 10d rounds, one observable. T = d is a sensitivity run.
- **Outer level.** The `[[n, n−2, 2]]` code with one perfect check. If it fires, the patch with the
  smallest soft value is flipped. Ties are broken at random. Evaluated semi-analytically (§2.3).
- **Estimators.** `exact` ranks by the exact gap, `fastgap` by fastgap's value, `hard` blames a random
  patch. All use the same shots.

Scope, for every number below:

- Patches are i.i.d. There are no junction, hook or inter-patch correlations.
- The outer level is code capacity: one perfect syndrome, no outer measurement errors.
- The exact baseline is **uncorrelated** matching.
- Do not compare these numbers with published ones. Gidney et al. used correlated matching and noisy
  yoke measurements.
- For T = 10d, fastgap's value is the windowed `gap_win`, which is **not** a certified lower bound. The
  argument that it preserves the distance (CLAUDE.md §10.4) has not been reviewed, so these results
  are measurements, not illustrations of a theorem. For T = d the value is the certified `gap_lb`.

## Inner samples and per-shot checks

| d | T | shots | failures | p_f [95%] | B | fastgap = exact | above exact (largest) |
|---|---|---|---|---|---|---|---|
| 5 | 50 | 1e8 | 140 962 | 1.410e-3 [1.402, 1.417] | 5 | 86.2% | 369 (39 dB) |
| 7 | 70 | 1e8 | 19 850 | 1.985e-4 [1.958, 2.013] | 7 | 49.2% | 128 (40 dB) |
| 9 | 90 | 5e7 | 1 223 | 2.45e-5 [2.31, 2.59] | 10 | 31.4% | 3 (25 dB) |
| 11 | 110 | 1.5e7 | 37 | 2.5e-6 [1.8, 3.4] | 12 | 20.3% | 2 (8 dB) |
| 13 | 130 | 3e6 | 0 | < 1.3e-6 | 14 | 13.9% | 0 |
| 5 | 5 | 1e8 | 13 140 | 1.314e-4 [1.292, 1.337] | – | 98.5% | 0 (certified) |
| 7 | 7 | 1e8 | 1 739 | 1.74e-5 [1.66, 1.82] | – | 88.1% | 0 (certified) |
| 9 | 9 | 5e7 | 108 | 2.2e-6 [1.8, 2.6] | – | 64.3% | 0 (certified) |

- Violations of `gap_win ≤ 2W^c − η d_LR`: 0. Violations of `gap_lb ≤ gap_exact` for T = d: 0.
- `gap_win > gap_exact` is allowed for windowed values: a walk through three or more blocks is missed.
  Such shots were kept.

## Fits: p_L = A n² λ^(−d), T = 10d

Direct failure counts, d = 5, 7, 9, 11. 95% bootstrap intervals; ratios are paired.

| n | λ exact | λ fastgap | λ_fastgap / λ_exact | A_fastgap / A_exact | slope ratio, exact | slope ratio, fastgap |
|---|---|---|---|---|---|---|
| 2 | 7.65 | 7.46 | 0.975 [0.970, 0.981] | 0.92 [0.90, 0.95] | 2.06 [2.04, 2.08] | 2.03 [2.01, 2.06] |
| 8 | 7.26 | 7.07 | 0.974 [0.969, 0.978] | 0.91 [0.89, 0.93] | 2.01 [1.99, 2.02] | 1.98 [1.96, 2.00] |
| 64 | 5.82 | 5.64 | 0.969 [0.966, 0.972] | 0.86 [0.85, 0.87] | 1.78 [1.77, 1.79] | 1.75 [1.74, 1.76] |
| joint | 6.66 | 6.47 | 0.972 [0.968, 0.975] | 0.89 [0.87, 0.90] | 1.92 [1.90, 1.93] | 1.89 [1.87, 1.91] |

The slope ratio is `log λ / log λ_i`, with the inner fit λ_i = 2.69 [2.67, 2.71].

- **A below 1 does not mean fastgap is better.** A is the fit extrapolated to d = 0. Within the
  measured range fastgap is always slightly worse.
- **The low slope at n = 64 is not caused by fastgap**; the exact gap shows it too. At d = 5 the wrong
  patch is blamed in 24% of single failures, so `p_L ∝ n²` no longer holds. The joint fit has the same
  problem, so use the rows for small n.
- The fit is weighted by precision, so d = 5 and 7 dominate it.

T = d (d = 5, 7, 9) gives the same picture with the certified bound: at n = 2, λ ratio 0.985
[0.975, 0.999] and slope ratios 2.13 (exact) and 2.11 (fastgap).

![p_L against d](p_L_main.png)

Points are shifted sideways to keep them apart.

## Cost of using fastgap

p_L(fastgap) / p_L(exact), direct counts, T = 10d:

| d | n = 2 | n = 8 | n = 64 |
|---|---|---|---|
| 5 | 1.049 [1.046, 1.051] | 1.039 [1.037, 1.041] | 1.010 [1.009, 1.010] |
| 7 | 1.101 [1.086, 1.116] | 1.094 [1.083, 1.106] | 1.075 [1.069, 1.082] |
| 9 | 1.19 [1.12, 1.24] | 1.18 [1.12, 1.23] | 1.15 [1.11, 1.18] |
| 11 | 1.26 [1.15, 1.32] | 1.26 [1.15, 1.32] | 1.26 [1.15, 1.32] |

Nearly all of the shortfall `gap_exact − gap_win` comes from landmark pricing: 5.29 of 5.30 dB on
average at d = 9. With exact distances the value would equal the exact gap on 99% or more of the
shots. Better landmarks or larger tables are therefore the way to reduce this cost.

## Misblame rate

Probability that the wrong patch is blamed, given exactly one failure (direct counts, T = 10d):

| d | n | exact | fastgap | hard |
|---|---|---|---|---|
| 5 | 2 | 8.22e-3 | 8.65e-3 | 0.50 |
| 5 | 8 | 5.01e-2 | 5.23e-2 | 0.875 |
| 7 | 2 | 1.03e-3 | 1.15e-3 | 0.50 |
| 7 | 8 | 6.89e-3 | 7.61e-3 | 0.875 |
| 9 | 2 | 1.09e-4 | 1.32e-4 | 0.50 |
| 9 | 8 | 7.6e-4 | 9.1e-4 | 0.875 |
| 11 | 2 | 1.0e-5 | 1.3e-5 | 0.50 |
| 11 | 8 | 7.3e-5 | 9.4e-5 | 0.875 |

![Misblame rate against d](misblame_main.png)

## Direct counts against the Rao–Blackwell estimate

- The Rao–Blackwell weights `1/(1 + e^Δ)` **underestimate absolute rates**: p_f by 10–15% and p_L by a
  factor of up to 1.7 where failures are plentiful. This is expected, because Δ compares only the
  lightest matching of each class.
- Both estimators are affected alike, so the conclusions agree: at n = 2 the λ ratio is 0.972 and the
  slope ratios are 2.08 (exact) and 2.06 (fastgap).
- Its narrow intervals cover sampling noise only, not this bias. The tables above therefore use direct
  counts.
- It does not rescue d = 13. The weights sum to 0.09 expected failures there, so the shots that matter
  were probably never drawn, and its bootstrap intervals cannot show that. Such rows have
  `resolved = False` in `rates_main.csv` and are used in no fit or plot.

## Validation of the outer formula

Direct outer Monte Carlo on the same records (d = 5, n = 2, 4, 8, 16, 4e6–1.6e7 trials) agrees with the
formula for both estimators. The largest deviation is 2.2 standard errors in 8 correlated comparisons.
See `validation.csv`.

## Deviations from the plan

- Shots: 1e8 for d = 5 and 7, but 5e7, 1.5e7 and 3e6 for d = 9, 11 and 13 at T = 10d, and 5e7 for d = 9
  at T = d.
- Records leave out timings (not needed), `gap_ub`, blossom counts and walk flags. dB values follow
  from the integers.
- d = 5 and all T = d runs used the streaming decoder and the two-decode baseline. The others used
  `TowerDecoder` with the certified exact gap (`NOTES.md`). A two-decode check on the first 20 shots of
  every chunk agreed on all 23 000 shots, and no shot needed the fallback.
- The bootstrap resamples 100 blocks of chunks and uses 0.02 dB bins. Point estimates use exact integers.

## Files

`rates_*.csv` (p_f, misblame and p_L for every d, n and estimator), `ratios_*.csv`, `fits_*.csv`,
`checks_*.csv`, `validation.csv`, and per configuration `config.json`, `gap_histograms.csv` and, for
T = 10d, `landmark_report.json`. `main` is T = 10d and `short` is T = d.
