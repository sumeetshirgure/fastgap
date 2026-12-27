"""Tightness report, once per d (experiments.md §2.2).  python -m experiments.yoke.landmark_report D [...]"""

import sys

from experiments.common.provenance import RESULTS, write_json
from experiments.common.tightness import report
from experiments.yoke.configs import MAIN

SHOTS = {5: 10000, 7: 10000, 9: 10000, 11: 5000, 13: 2000}

if __name__ == "__main__":
    for d in map(int, sys.argv[1:]):
        cfg = MAIN[d]
        r = report(cfg, SHOTS[d])
        write_json(RESULTS / "yoke" / cfg.id / "landmark_report.json", r)
        print(cfg.id, {k: v for k, v in r.items() if k.startswith(("fraction", "mean"))}, r["lb_over_dist_on_hops"])
