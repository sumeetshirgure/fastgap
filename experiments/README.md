# fastgap application experiments

| Path | Tracked by git | What |
|---|---|---|
| `common/` | yes | provenance, per-shot records, statistics |
| `msc/` | yes | E1, magic state cultivation |
| `yoke/` | yes | E2, iceberg (1D yoke) outer code |
| `hier/` | yes | E3, hierarchical code: surface code inside a lifted-product code (`hier/README.md` lists the construction choices) |
| `results/<exp>/` | yes | `summary.md`, small CSV tables, joint gap histograms, index configs, plots |
| `raw/<exp>/<config-hash>/` | **no** | per-shot records (Parquet) and per-chunk counts |

External repositories go in `extern/`, next to this git repository (set `FASTGAP_EXTERN` to use
another place).

## Reproducing E1

From the repository root:

```bash
git clone https://github.com/Strilanc/magic-state-cultivation ../extern/magic-state-cultivation
git -C ../extern/magic-state-cultivation checkout 871e68ff6df2f75190b1bfd6351459d1b5a037e3
python -m venv .venv && .venv/bin/pip install -e . stim sinter pyarrow scipy networkx matplotlib pytest pygltflib chromobius
.venv/bin/python -m pytest experiments/msc
.venv/bin/python -m experiments.msc.landmark_report C3-1e-3   # and the other three configurations
.venv/bin/python -m experiments.msc.latency                   # quiet machine, about 2 minutes
.venv/bin/python -m experiments.msc.collect                   # resumable
.venv/bin/python -m experiments.msc.diagnose_failures C5-1e-3 --chunks 24   # also C3-1e-3 (12), C5-5e-4 (60)
.venv/bin/python -m experiments.msc.analyze                   # writes results/msc/
```

Circuits are generated on first use. Chunk `c` of a configuration always uses the same Stim seed
(`msc/configs.py`). Stim only promises identical samples for the same Stim version and CPU
architecture.

## Reproducing E2 and E3

Same environment. All steps are resumable, and latency is not measured, so any cores will do.

```bash
.venv/bin/python -m pytest experiments/yoke experiments/hier
.venv/bin/python -m experiments.yoke.collect --set short --shots 5=1e8 7=1e8 9=5e7
.venv/bin/python -m experiments.yoke.collect --set main --shots 5=1e8 7=1e8 9=5e7 11=1.5e7 13=3e6
.venv/bin/python -m experiments.yoke.landmark_report 5 7 9 11 13
.venv/bin/python -m experiments.yoke.analyze                  # writes results/yoke/

.venv/bin/python -m experiments.hier.collect                  # inner records; T_derived needs 4 GB at d = 7, 10 GB at d = 9
.venv/bin/python -m experiments.hier.collect --convergence
.venv/bin/python -m experiments.hier.outer                    # calibration and BP trials
.venv/bin/python -m experiments.hier.outer --convergence
.venv/bin/python -m experiments.hier.outer --ablation
.venv/bin/python -m experiments.hier.outer --replicates       # scatter from the inner records
.venv/bin/python -m experiments.hier.outer --extrapolation    # rare successes, about 30 min
.venv/bin/python -m experiments.hier.landmark_report d 5 7 9 11 13    # also 10d and derived
.venv/bin/python -m experiments.hier.analyze                  # writes results/hier/
```

`common/cuboid.py` samples the inner level of both experiments.
