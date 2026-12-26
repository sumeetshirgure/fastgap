# E3 construction choices

"MPP" is Meister, Pattison and Preskill, arXiv:2405.07433. "Plan" is `experiments.md`.

## Outer code (`qclp.py`)

| Choice | Value | Source |
|---|---|---|
| Base matrix | 3 × 5 over F2[x]/(x³¹ − 1), exponents (1 2 4 8 16 / 5 10 20 9 18 / 25 19 7 14 28) | MPP Eq. C3 |
| Check matrices | `H_Z = [ρ(A ⊗ I₅) ǀ ρ(I₃ ⊗ A*)]`; `A*` transposes and inverts exponents | MPP Eq. C2 |
| `H_X` | the matching lifted product, fixed by `H_X H_Zᵀ = 0` | ours; checked |
| Lift convention | `x^a` maps basis vector `s` to `s + a mod 31` | ours; the other sign gives an equivalent code |

Checked by `hier_test.py`:

- n = 1054 and k = 140 by GF(2) rank (rank H_X = rank H_Z = 457, so 8 of the 465 rows are redundant);
- `H_X H_Zᵀ = 0`;
- every row of `H_Z` has weight 8 (columns have weight 3 or 5);
- 140 independent Z logicals.

The distance is **at most 20**: random information sets, 4 seeds × 1200 trials, each found weight 20.
This is an upper bound. It agrees with the "about 20" of the plan.

## Inner window (`window.py`)

| Choice | Value | Source |
|---|---|---|
| Tiles | 1054 data + 465 Z-check ancillas = 1519, so the grid side is L = 39 | plan §3.3 |
| CNOT layers | 8 = maximum degree of the `H_Z` Tanner graph (König) | plan §3.3; computed from the matrix |
| SWAP phase | 8 · 3(L − 1) · d = 912d rounds at p/r | plan §3.3; permutation depth from arXiv:2303.04798, Cor. 3.2 |
| r | 10 | plan §3.3 |
| Interaction | one round at full p per CNOT layer, 8 in all | plan §3.3, an assumption |
| `T_derived` | 912d + 8: 4568 rounds at d = 5, 6392 at d = 7, 8216 at d = 9 | |
| Position of the interaction round | in the middle of its layer's 114d SWAP rounds | **ours**. The outer cycle is periodic, so where the window is cut is a convention |
| Time boundaries | initial reset, first round and final readout at p/r | **ours** |
| Reference for `B_min` | d SWAP rounds, one interaction round, d SWAP rounds | plan §3.3 |

"A round at strength x" means that all four noise arguments of
`stim.Circuit.generated("surface_code:rotated_memory_z")` equal x.

## Soft values and calibration (`calibration.py`)

- Records are split by chunk: the first half calibrates, the second half is sampled.
- Bins are 0.5 dB wide. Neighbours are merged until a bin has 200 shots.
- A bin with 50 or more failures uses its empirical failure rate. Any other bin uses
  `E[1 / (1 + e^Δ) | bin]`, with the exact gap Δ.
- The rule is the same for both estimators, and each has its own table.
- `hard` uses the failure rate of the calibration half for every block.

## Outer decoder (`bp.cc`, `bp.py`)

- Flooding sum-product BP on `H_Z`, double precision, at most 100 iterations. It stops as soon as the
  hard decision reproduces the syndrome, which is also checked before the first iteration.
- A trial fails if BP does not reach the syndrome, or if the residual anticommutes with a Z logical.
- There is no OSD or other post-processing.
- Tests compare the posteriors with exact marginals on a tree.

## Stopping rule for outer trials (`outer.py`)

100 000 trials per point. If an estimator has fewer than 400 failures, or between 1 and 399 successes,
the point continues to at most 500 000. All estimators decode the same outer errors.

## Checks beyond the main runs (`outer.py`)

- `--convergence`: one point with 1e5, 1e6 and 1e7 inner records.
- `--replicates`: some points on disjoint subsets of their records. This measures the scatter that the
  finite set of inner records causes, which the bootstrap of `analyze.py` leaves out.
- `--ablation`: BP iteration limits from 5 to 400.
- `--extrapolation`: direct counts of rare `hard` successes, to test the extrapolated pseudothreshold.
