"""Tightness report, once per (d, T) (experiments.md §3.4), at the 6th rate of `configs.P`
(p_in about 0.085).  python -m experiments.hier.landmark_report KIND D [...]"""

import sys

from experiments.common.provenance import RESULTS, write_json
from experiments.common.tightness import report
from experiments.hier.configs import configs

SHOTS = {"d": 5000, "10d": 2000, "derived": 300}

if __name__ == "__main__":
    kind = sys.argv[1]
    for d in map(int, sys.argv[2:]):
        cfg = configs(kind, d)[5]
        r = report(cfg, SHOTS[kind], hop_shots=500)
        write_json(RESULTS / "hier" / "landmark_reports" / f"{cfg.id}.json", r)
        print(cfg.id, {k: round(v, 4) for k, v in r.items() if k.startswith("fraction")}, r["lb_over_dist_on_hops"]["mean"], flush=True)
