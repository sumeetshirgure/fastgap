# E3. Surface code inside a lifted-product code: how much soft information does fastgap keep?

Plan: `experiments.md` §3. Code and construction choices: `experiments/hier/` and its `README.md`.
Sampled 2026-12-25.

## Result

- **fastgap keeps 92–100% of the exact gap's gain over hard information.** Gain means how far the
  tolerable inner failure rate p_in rises, measured at outer error rates p_L of 50%, 10% and 1%. The
  range covers all 13 combinations of distance and window.
- **The share falls slowly with d**: from 98–100% at d = 5 to 92–97% at d = 13. For the derived window
  it is 98–99% at d = 5, 94–96% at d = 7 and 93–95% at d = 9.
- **Soft information itself matters much more.** At p_L = 10% it raises the tolerable p_in from 0.053 to
  0.081–0.094.
- **At a fixed p_in the cost is visible.** Near p_in = 0.085, p_L with fastgap is 1.01 to 1.5 times p_L
  with the exact gap, and the factor tends to grow with d.
- **No violation of `gap_win ≤ 2W^c − η d_LR` in 33.5 million windowed shots, and none of
  `gap_lb ≤ gap_exact` in 45 million single-window shots.**
- The plan's pseudothreshold cannot be measured here and is given only as an extrapolation. For `hard`
  that extrapolation is about 3% too high (see below).

## What was simulated

- **Inner level.** Rotated surface-code Z memory with circuit-level noise. Three window lengths: T = d
  and T = 10d at uniform strength p, and the derived window at mixed strength.
- **Outer level.** The `[[1054, 140]]` lifted-product code, one perfect syndrome, sum-product BP with at
  most 100 iterations. A trial fails if BP misses the syndrome or leaves a logical error.
- **Estimators.** They differ only in the prior given to BP: `hard` uses the mean failure rate for every
  block, `exact` and `fastgap` use the failure rate given their own soft value, each with its own
  calibration. All three decode the same outer errors.

Scope, for every number below:

- Blocks are i.i.d. There are no junction, hook or inter-block correlations, for example from
  transversal CNOTs between tiles.
- The outer level is code capacity: no outer measurement errors and no outer rounds.
- The exact baseline is **uncorrelated** matching.
- Do not compare these numbers with published ones. Meister et al. used a phenomenological inner code and
  100 noisy outer rounds.
- The result is empirical. BP is not a minimum-weight decoder, so no distance argument applies. For
  T = 10d and the derived window the value is `gap_win`, which is not a certified lower bound, and the
  argument of CLAUDE.md §10.4 has not been reviewed.

### The derived window

One outer syndrome cycle, following §3.3 of the plan:

- 1054 data tiles and 465 Z-check ancilla tiles make 1519 tiles, so the grid side is L = 39.
- The Tanner graph of `H_Z` has maximum degree 8, so 8 CNOT layers are enough.
- Each layer needs a permutation of depth 3(L − 1) = 114 tile SWAPs, d rounds each. That gives
  8 · 114 · d = 912d rounds at strength p/10.
- Each layer adds one interaction round at full strength p (an assumption).
- **T = 912d + 8**: 4568, 6392 and 8216 rounds at d = 5, 7 and 9.

## Thresholds

Inner failure rate at which p_L reaches the given level, interpolated between measured points. "Kept" is
`(fastgap − hard) / (exact − hard)`. `hard` is the same everywhere: 0.066 at 50%, 0.053 at 10% and 0.039
at 1%.

| T | d | records per point | exact, 50% | fastgap, 50% | kept, 50% | exact, 10% | fastgap, 10% | kept, 10% | exact, 1% | fastgap, 1% | kept, 1% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d | 5 | 1e6 | 0.1063 | 0.1061 | 99.6% | 0.0929 | 0.0927 | 99.5% | 0.0789 | 0.0786 | 99.3% |
| d | 7 | 1e6 | 0.1075 | 0.1068 | 98.4% | 0.0941 | 0.0936 | 98.7% | 0.0797 | 0.0789 | 98.2% |
| d | 9 | 1e6 | 0.1075 | 0.1063 | 97.0% | 0.0941 | 0.0931 | 97.5% | 0.0799 | 0.0786 | 96.8% |
| d | 11 | 1e6 | 0.1071 | 0.1060 | 97.2% | 0.0936 | 0.0924 | 96.8% | 0.0791 | 0.0784 | 98.3% |
| d | 13 | 5e5 | 0.1061 | 0.1045 | 96.0% | 0.0930 | 0.0916 | 96.4% | 0.0779 | 0.0768 | 97.0% |
| 10d | 5 | 1e6 | 0.1016 | 0.1010 | 98.4% | 0.0880 | 0.0874 | 98.5% | 0.0735 | 0.0734 | 99.9% |
| 10d | 7 | 1e6 | 0.1035 | 0.1020 | 95.9% | 0.0899 | 0.0886 | 96.5% | 0.0758 | 0.0743 | 96.1% |
| 10d | 9 | 5e5 | 0.1042 | 0.1021 | 94.3% | 0.0898 | 0.0880 | 95.1% | 0.0751 | 0.0731 | 94.4% |
| 10d | 11 | 2e5 | 0.1030 | 0.1010 | 94.6% | 0.0894 | 0.0875 | 94.5% | 0.0753 | 0.0732 | 94.2% |
| 10d | 13 | 1e5 | 0.1019 | 0.0990 | 91.8% | 0.0879 | 0.0855 | 93.1% | 0.0744 | 0.0729 | 95.9% |
| 912d + 8 | 5 | 4e5 | 0.0955 | 0.0950 | 98.2% | 0.0814 | 0.0807 | 97.6% | 0.0639 | 0.0637 | 99.3% |
| 912d + 8 | 7 | 1e5 | 0.0985 | 0.0972 | 96.1% | 0.0852 | 0.0838 | 95.6% | 0.0711 | 0.0692 | 94.1% |
| 912d + 8 | 9 | 5e4 | 0.0995 | 0.0976 | 94.2% | 0.0873 | 0.0847 | 92.6% | 0.0726 | 0.0710 | 95.1% |

**Uncertainty of "kept"** (95%): about ±0.01 with 5e5 records or more, ±0.02 with fewer. Differences of
one or two points between neighbouring rows are not resolved. The intervals in `thresholds.csv` are
narrower, because they contain the outer trials only.

**Do not compare absolute thresholds between rows with different record counts.** Fewer records make the
calibration worse and lower the thresholds of both soft estimators (next section).

![T derived](p_L_derived.png)

![T = d](p_L_d.png)

![T = 10d](p_L_10d.png)

Points without a failure are not drawn. At the lowest p_in the soft estimators have at most 5 failures in
500 000 trials.

## Effect of the number of inner records

One point (d = 5, T = 5, p_in = 0.086) with more records:

| records | p_L exact | p_L fastgap |
|---|---|---|
| 1e5 | 0.0360 | 0.0356 |
| 1e6 | 0.0291 | 0.0300 |
| 1e7 | 0.0231 | 0.0243 |

So p_L is **not converged** at 1e6 records, although the comparison of the estimators is much more
stable. Ten disjoint subsets per row show this (`record_scatter.csv`, p_L moved to p_in = 0.0857):

| point | records | p_L exact | p_L fastgap | sd of a threshold | sd of "kept" |
|---|---|---|---|---|---|
| d = 5, T = 5 | 5e4 | 0.037 | 0.037 | 1.2% | 0.006 |
| | 1e5 | 0.035 | 0.035 | 0.6% | 0.005 |
| | 1e6 | 0.027 | 0.028 | 0.5% | 0.003 |
| d = 9, T = 9 | 5e4 | 0.037 | 0.042 | 1.0% | 0.009 |
| | 1e5 | 0.034 | 0.039 | 1.2% | 0.006 |
| d = 9, T = 90 | 5e4 | 0.063 | 0.083 | 1.4% | 0.011 |

- Relative to 1e7 records, the exact-gap threshold at this point is lower by about 1.2% with 1e6 records,
  2.8% with 1e5 and 3.3% with 5e4.
- A likely cause is the calibration of high-confidence bins. With few records these hold too few
  failures and fall back on `E[1/(1 + e^Δ)]`, which E2 found to be too small.

## Pseudothreshold (extrapolated)

The plan defines it by p_L = 1 − (1 − p_in)^140. At p_in ≈ 0.11 to 0.18 the right-hand side differs from 1
by 1e-7 or less, so the definition compares success probabilities that are far too small to sample. The
values come from a straight line through Φ⁻¹(p_L) against p_in, using points with p_L > 0.05 and a success
probability above 2e-4.

| T | d | hard | exact | fastgap | kept |
|---|---|---|---|---|---|
| d | 5 | 0.117 | 0.176 | 0.176 | 1.01 |
| d | 7 | 0.117 | 0.178 | 0.175 | 0.96 |
| d | 9 | 0.117 | 0.177 | 0.173 | 0.94 |
| d | 11 | 0.117 | 0.179 | 0.176 | 0.96 |
| d | 13 | 0.117 | 0.175 | 0.171 | 0.93 |
| 10d | 5 | 0.117 | 0.169 | 0.168 | 0.98 |
| 10d | 7 | 0.117 | 0.170 | 0.169 | 0.97 |
| 10d | 9 | 0.117 | 0.181 | 0.176 | 0.93 |
| 10d | 11 | 0.117 | 0.169 | 0.165 | 0.93 |
| 10d | 13 | 0.116 | 0.181 | 0.184 | 1.04 |
| 912d + 8 | 5 | 0.116 | 0.164 | 0.162 | 0.97 |
| 912d + 8 | 7 | 0.116 | 0.170 | 0.165 | 0.90 |
| 912d + 8 | 9 | 0.116 | 0.171 | 0.165 | 0.89 |

**The extrapolation is biased.** For `hard`, rare successes were counted directly (`extrapolation.csv`):

| p_in | trials | successes | measured success rate | extrapolated |
|---|---|---|---|---|
| 0.095 | 1e6 | 604 | 6.0e-4 | 0.8e-3 to 1.1e-3 |
| 0.100 | 2e6 | 168 | 8.4e-5 | 1.1e-4 to 1.6e-4 |
| 0.105 | 4e6 | 23 | 5.8e-6 | 1.2e-5 to 1.8e-5 |

Fitting these counts moves the `hard` value from 0.117 to 0.113. The soft values are extrapolated further
and could not be checked. Values of "kept" above 1 in this table are artefacts of the fit. Use the measured
levels above.

## Exponent α, p_L ∝ p_in^α

The curves have two slopes: a shallow part at low p_in, then the steep waterfall. The plan asks for one
exponent above any BP floor; both parts are given, with fixed p_in windows, the same for `exact` and
`fastgap`.

| T | d | hard, 0.005–0.045 | exact, 0.035–0.07 | fastgap, 0.035–0.07 | hard, 0.035–0.06 | exact, 0.07–0.1 | fastgap, 0.07–0.1 |
|---|---|---|---|---|---|---|---|
| d | 5 | 4.5 | 6.6 | 6.0 | 7.6 | 14.5 | 14.6 |
| d | 7 | 4.6 | 5.3 | 5.4 | 7.5 | 14.2 | 14.0 |
| d | 9 | 4.3 | 5.2 | 5.2 | 7.5 | 14.3 | 14.0 |
| d | 11 | 4.2 | 5.3 | 5.3 | 7.5 | 13.9 | 14.2 |
| d | 13 | 4.8 | 5.4 | 5.2 | 7.4 | 13.5 | 13.7 |
| 10d | 5 | 4.2 | 6.3 | 6.3 | 7.5 | 12.8 | 12.8 |
| 10d | 7 | 4.1 | 6.3 | 6.7 | 7.6 | 13.4 | 13.2 |
| 10d | 9 | 4.3 | 6.2 | 6.2 | 7.6 | 12.9 | 12.4 |
| 10d | 11 | 4.2 | 5.1 | 5.5 | 7.5 | 12.1 | 11.7 |
| 10d | 13 | 4.3 | 4.9 | 5.7 | 7.7 | 14.8 | 14.9 |
| 912d + 8 | 5 | 4.7 | 7.8 | 7.6 | 7.8 | 10.4 | 10.1 |
| 912d + 8 | 7 | 4.5 | 6.2 | 6.8 | 7.7 | 11.8 | 11.0 |
| 912d + 8 | 9 | 4.4 | 6.4 | 7.1 | 7.8 | 12.9 | 14.0 |

- fastgap and the exact gap have similar exponents in both parts, with no consistent sign to the
  difference.
- Each fit has only 2 or 3 points, so treat α as a local slope. The scatter from the inner records is not
  in the intervals of `exponents.csv`.
- Almost every failure is BP not reaching the syndrome. Below p_in = 0.09, converged but wrong decodes are
  408 of 5.2 million failures for `hard` and 12 of 133 000 for `fastgap`.

## BP iterations

Limits from 5 to 400 at six points (`ablation.csv`). More iterations help everyone, and the result is not
converged at 100: at d = 5, T = 5, p_in = 0.086, p_L of the exact gap goes from 0.028 at 100 to 0.017 at
400, and fastgap from 0.028 to 0.017. fastgap stays close to the exact gap at every limit.

## Per-shot checks

| T | d | B | shots | fastgap = exact | above exact | violations |
|---|---|---|---|---|---|---|
| d | 5 | – | 1e7 | 74–86% | 0 (certified) | 0 |
| d | 7 | – | 1e7 | 54–59% | 0 (certified) | 0 |
| d | 9 | – | 1e7 | 40–50% | 0 (certified) | 0 |
| d | 11 | – | 1e7 | 32–43% | 0 (certified) | 0 |
| d | 13 | – | 5e6 | 27–38% | 0 (certified) | 0 |
| 10d | 5 | 5 | 1e7 | 68–74% | 1925 | 0 |
| 10d | 7 | 7, 8 | 1e7 | 49–61% | 852 | 0 |
| 10d | 9 | 10 | 5e6 | 39–53% | 527 | 0 |
| 10d | 11 | 12 | 2e6 | 32–46% | 264 | 0 |
| 10d | 13 | 14 | 1e6 | 28–41% | 130 | 0 |
| 912d + 8 | 5 | 4 | 4e6 | 69–82% | 326 | 0 |
| 912d + 8 | 7 | 5, 6 | 1e6 | 54–65% | 151 | 0 |
| 912d + 8 | 9 | 7 | 5e5 | 43–52% | 43 | 0 |

- `gap_win > gap_exact` is allowed for windowed values (a walk through three or more blocks is missed).
  Those shots were kept. For T = d the value is certified, and none occurred.
- η = 1 at every point.
- The tightness reports (`landmark_reports/`) show why values differ: most of the shortfall comes from the
  landmark distance estimates. With exact distances the search equals the exact gap on 78% (d = 13, T = d)
  to more than 99% (d = 5) of the shots.

## Deviations from the plan

- **Records per point**: 1e6 as planned for d = 5 to 11 at T = d and d = 5, 7 at T = 10d; fewer elsewhere
  (see the threshold table).
- **Derived window**: only d = 5, 7 and 9. d = 11 and 13 were estimated to need 11–18 GB of memory.
- **Lowest p_in**: about 0.01, except 0.015 (d = 5) and 0.007 (d = 7) in the derived window.
- **Outer trials**: 1e5 to 5e5 per point. A point stops early when every estimator has at least 400
  failures and either 400 successes or none.
- Records leave out timings (not needed), `gap_ub`, blossom counts and walk flags.
- The exact gap comes from the certified single-decode method of `TowerDecoder` (`NOTES.md`), with two
  decodes on the 5 067 shots where it could not certify the value. Two decodes were also run on
  92 786 other shots, the first ones of every chunk, and agreed on all of them.
- `r = 1` for the derived window (optional in the plan) was not run.

## Files

`points.csv` (every point), `thresholds.csv`, `exponents.csv`, `convergence.csv`, `record_scatter.csv`,
`ablation.csv`, `extrapolation.csv`, `configs/` (index settings and calibration tables),
`landmark_reports/`.
