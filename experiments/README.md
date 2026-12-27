# fastgap application experiments

| Path | Tracked by git | What |
|---|---|---|
| `common/` | yes | provenance, per-shot records, statistics |
| `msc/` | yes | E1, magic state cultivation |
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
