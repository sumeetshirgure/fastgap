# Streaming benchmark

Real-time run of the streaming pipeline (1 decode core + 1 fusion core + 2 gap cores) at d = 9, 11, 13 and
p = 5e-4, 1e-3, with memories of 200 and 1,000 blocks. The results are summarised in the main `README.md`.

| file | contents |
|---|---|
| `run_streaming.py` | runs the experiment and writes `results.json`; what is measured is described at its top |
| `results.json` | machine, versions, index constants, and one summary per setting; no per-shot data |

```
python benchmarks/streaming/run_streaming.py
```

This takes about 20 minutes and needs `fastgap`, `stim` and `numpy`. Leave the machine otherwise idle.
