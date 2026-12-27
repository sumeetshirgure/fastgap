[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25663204.svg)](https://doi.org/10.5281/zenodo.25663204)


# fastgap

This fork adds **fastgap**, a Python package shipped in the same distribution as `pymatching`.
It decodes each shot with the ordinary sparse-blossom decode and returns a
**certified lower bound on the complementary gap** `Δ = W^c − W*` (the weight difference between
the best matching in the other logical class and the minimum-weight matching). The bound comes
from the decoder's own final dual state. fastgap never runs a second decode and never sweeps the
empty spacetime volume.

Why: the complementary gap is the standard per-shot confidence signal for post-selection in magic-state cultivation
and decoder confidence in yoked surface code and other code concatenation schemes.
The usual way to compute it is to decode a second time, forced into the other logical class.
That second decode costs as much as the first, or more, and grows with the spacetime volume.
fastgap replaces it with a small search over the defects alone.
The search is sound by construction: `gap_lb ≤ Δ` on every shot, checked against the exact
two-decode baseline on 10⁵ shots per test configuration. Predictions and
`W*` stay bit-identical to upstream PyMatching.

```python
import stim, fastgap

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=7, rounds=7,
                                 after_clifford_depolarization=1e-3)
dem = circuit.detector_error_model(decompose_errors=True)

idx = fastgap.GapIndex.from_dem(dem, observable=0, strategy="auto", num_landmarks=16)
idx.save("rmx_d7.idx")                      # cache the index per DEM
dec = fastgap.GapDecoder(idx, num_threads=4)  # 4 threads share each shot's gap search

shots = circuit.compile_detector_sampler().sample(10_000, bit_packed=True)
res = dec.decode_batch(shots, threshold=None, upper_bound=True)
res.prediction    # identical to pymatching.Matching.decode_batch
res.weight        # W*, identical to upstream
res.gap_lb        # certified lower bound on the gap (nats); res.gap_lb_db in dB
res.gap_ub        # upper bound when the returned walk is simple, else inf

prediction, w_star, gap = fastgap.exact_gap_batch(idx, shots)   # exact two-decode baseline
assert (res.gap_lb_int <= fastgap.exact_gap_batch(idx, shots).gap_int).all()
```

For post-selection at threshold `τ`, pass `threshold=τ`: the search stops as soon as the bound
reaches `τ` (`censored=True`), and `res.classify(τ)` sorts shots into keep, discard and uncertain.

How it works:

1. Observable `k` is gauge-fixed onto the boundary, which splits the boundary into sides `L` and `R`.
2. The radii `y_v`, `y_S` are read before shattering the blossoms.
3. A dense Dijkstra runs over alternating "hop-relay-hop-relay" walks from `L` to `R`,
    priced by reduced costs `σ(u,v) = dist(u,v) − ρ_u − ρ_v + 2β(u,v)`.
    Each hop distance is a lower bound taken from landmark potentials.
4. `num_threads = T` threads cooperate on *each* shot to lower its latency; shots are decoded one
   after another. The calling thread runs the Dijkstra, and the other `T − 1` threads price, in
   advance, the rows of the states it is about to settle. Results are bit-identical for every
   `T`. Use at most the size of the fastest core cluster (e.g. 4–5 on an Apple M5 Pro).

### Gap-computation latency

The baseline runs two PyMatching decodes with the observable as an extra detector, toggled off and
on. Both methods run one ordinary decode, which gives the prediction (min weight matching).
The baseline then pays a second, complementary-class decode for the gap, while fastgap pays its gap search,
(without `gap_ub`). The table compares only those two costs:
speed-up = baseline complementary decode / fastgap gap stage.

Setup: rotated surface-code memory X, `d` rounds, uniform circuit noise `p`, 2×10⁴ shots per DEM,
compute-only per-shot timers (median / p99), Apple M5 Pro. There were 0 soundness violations.

| DEM | mean defects | baseline gap (complementary decode) | fastgap gap, T=1 | fastgap gap, T=4 | speed-up T=1 (med / p99) | speed-up T=4 (med / p99) |
|---|---|---|---|---|---|---|
| d=5, p=5e-3 | 8.4 | 6.92 / 14.0 µs | 0.62 / 1.7 µs | 0.62 / 2.3 µs | 11.1× / 8.2× | 11.1× / 6.0× |
| d=7, p=5e-3 | 25.3 | 23.92 / 42.9 µs | 1.67 / 4.0 µs | 2.42 / 4.9 µs | 14.3× / 10.7× | 9.9× / 8.8× |
| d=5, p=1e-3 | 1.8 | 3.50 / 9.5 µs | 0.12 / 0.8 µs | 0.12 / 0.7 µs | 28.0× / 12.6× | 28.0× / 13.3× |
| d=9, p=1e-3 | 12.0 | 37.62 / 60.7 µs | 0.83 / 2.2 µs | 0.92 / 3.0 µs | 45.1× / 27.0× | 41.1× / 20.0× |
| d=13, p=1e-3 | 38.3 | 154.46 / 226.9 µs | 3.04 / 6.7 µs | 3.62 / 6.8 µs | 50.8× / 33.8× | 42.6× / 33.6× |
| d=15, p=1e-3 | 59.6 | 286.17 / 421.0 µs | 5.58 / 11.5 µs | 5.46 / 10.2 µs | 51.3× / 36.5× | 52.4× / 41.2× |
| d=17, p=1e-3 | 87.8 | 518.92 / 787.9 µs | 10.12 / 19.6 µs | 8.54 / 15.5 µs | 51.3× / 40.1× | 60.7× / 51.0× |

The shared ordinary decode costs about the same in both methods (e.g. 7.8 µs for fastgap vs
8.4 µs for the baseline at d=17), so it is left out. Raw per-shot CSVs and summaries are in
`benchmarks/fastgap/results/`; more detail is in `NOTES.md`.

### Long memories (streaming)

Memories with many more rounds than the distance are decoded block by block, as the rounds arrive:

```python
def memory(rounds):
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=rounds,
                                  after_clifford_depolarization=5e-3,
                                  before_measure_flip_probability=5e-3)

idx = fastgap.StreamIndex.from_generator(memory, distance=5)  # one index for every height
idx.config                                    # B, eta, d_LR, w_perp, ...
dec = fastgap.StreamDecoder(idx, num_gap_workers=4)

shots = memory(200).compile_detector_sampler().sample(1000, bit_packed=True)
res = dec.decode_batch(shots, rounds=200)
res.prediction, res.weight    # W* equals that of PyMatching on the whole memory
res.gap_win                   # windowed gap (nats)
res.certified                 # True only if one window covered the memory (at most 2B rounds)
```

To feed rounds as they arrive, call `dec.begin()`, `dec.push_round(syndrome)` for every round, and
`dec.finish(syndrome)` with the detectors closed by the final readout. For real-time use, try
`StreamDecoder(idx, num_gap_workers=2, fusion_core=True)`, which uses four cores.

**`gap_win` is not a certified lower bound** when `certified` is false: the gap is searched in windows
of `2B` rounds, and a walk that needs more is missed. On every shot
`gap_win ≤ 2W^c − η·d_LR`, where `W^c` is the weight of the best complementary matching. The default
`B` is the smallest one with `η = 1`. The proof (`CLAUDE.md` §10.4) has not been reviewed; the
tests check the inequality on every shot. All bulk rounds must have the same noise.

#### Real-time results

Four cores of an Apple M5 Pro: one decodes blocks, one fuses them, and two search the windows for the gap
(`StreamDecoder(idx, num_gap_workers=2, fusion_core=True)`). One round arrives every µs. Latency runs from
the last round to the final correction and `gap_win`. Load is the share of the time in which a core is busy.

| d | p | rounds | shots | latency (median / p99 / p99.9) | load: decode / fusion / gap | late shots |
|---|---|---|---|---|---|---|
| 9 | 5e-4 | 1,800 | 10,000 | 9.9 / 25.4 / 142 µs | 15 / 38 / 5% | 14 |
| 9 | 5e-4 | 9,000 | 2,000 | 13.6 / 33.8 / 188 µs | 19 / 46 / 5% | 3 |
| 9 | 1e-3 | 2,000 | 10,000 | 13.3 / 27.2 / 176 µs | 29 / 41 / 8% | 18 |
| 9 | 1e-3 | 10,000 | 2,000 | 16.8 / 50.5 / 234 µs | 35 / 48 / 8% | 9 |
| 11 | 5e-4 | 2,400 | 10,000 | 13.9 / 26.2 / 106 µs | 25 / 41 / 7% | 9 |
| 11 | 5e-4 | 12,000 | 2,000 | 17.2 / 28.0 / 151 µs | 28 / 48 / 7% | 3 |
| 11 | 1e-3 | 2,400 | 10,000 | 22.0 / 35.1 / 121 µs | 47 / 52 / 13% | 11 |
| 11 | 1e-3 | 12,000 | 2,000 | 25.4 / 41.8 / 198 µs | 53 / 58 / 14% | 5 |
| 13 | 5e-4 | 2,800 | 10,000 | 20.7 / 34.1 / 96 µs | 36 / 51 / 10% | 6 |
| 13 | 5e-4 | 14,000 | 2,000 | 24.2 / 40.0 / 138 µs | 39 / 58 / 10% | 2 |
| 13 | 1e-3 | 2,800 | 10,000 | 35.5 / 76.9 / 375 µs | 72 / 66 / 23% | 31 |
| 13 | 1e-3 | 14,000 | 2,000 | 38.7 / 100.3 / 2,288 µs | 77 / 71 / 23% | 14 |

- **The pipeline keeps up at every setting**: in the typical shot the delay does not build up from block to
  block. The median latency is 3–4 µs higher in the memories that are five times longer.
- All 72,000 shots gave exactly the results of the decoder without time pressure. On 2,400 of them `W*` was
  also compared with PyMatching on the whole memory, with no differences.
- Late shots took longer than ten block periods (90–140 µs), at worst 32 ms. None was late in all three
  replays, which points to interruptions by the machine rather than to the shot. macOS cannot reserve cores.
- At p = 1e-3, d = 15 falls behind on long memories (3,200 rounds; see `NOTES.md`).

`gap_win` is not certified for these lengths, see above. The script and the full summary, with stage times
and gap percentiles, are in `benchmarks/streaming/`.

Landmark placement is pluggable (`fastgap.landmarks`). It changes only how tight the bound is,
never whether it is valid.

Command line:

```
python -m fastgap build-index --dem X.dem --strategy auto --out X.idx
python -m fastgap bench --dem X.dem --idx X.idx --shots 100000 --threads 4 --out X.csv --e2e
python -m fastgap landmark-report --dem X.dem --idx X.idx --shots 10000
```

Supported in v1: graphlike DEMs with boundaries, non-negative weights, and one observable per
index. Not supported: correlated matching, and codes with a logical that never touches a
boundary (toric codes raise `fastgap.BoundarylessLogicalError`). The design document is
`CLAUDE.md`. Implementation notes and measured results are in `NOTES.md`, and benchmarks are in
`benchmarks/fastgap/`.

## Attribution

Cooked with Claude Opus 5.5. Paper for `fastgap` is coming soon.

Please also cite the following as our method is based on it.

```
@article{Higgott2025sparseblossom,
  doi = {10.22331/q-2025-01-20-1600},
  url = {https://doi.org/10.22331/q-2025-01-20-1600},
  title = {Sparse {B}lossom: correcting a million errors per core second with minimum-weight matching},
  author = {Higgott, Oscar and Gidney, Craig},
  journal = {{Quantum}},
  issn = {2521-327X},
  publisher = {{Verein zur F{\"{o}}rderung des Open Access Publizierens in den Quantenwissenschaften}},
  volume = {9},
  pages = {1600},
  month = jan,
  year = {2025}
}
```
