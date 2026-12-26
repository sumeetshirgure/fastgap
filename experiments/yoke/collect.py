"""E2 stage 1: inner records.  python -m experiments.yoke.collect --set main --shots 5=100000000 7=..."""

import argparse

from experiments.common.cuboid import collect
from experiments.yoke.configs import MAIN, SHORT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", choices=("main", "short"), default="main")
    ap.add_argument("--shots", nargs="+", required=True, help="d=shots ...")
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    configs = MAIN if a.set == "main" else SHORT
    collect([(configs[int(d)], int(float(n))) for d, n in (s.split("=") for s in a.shots)], a.procs)


if __name__ == "__main__":
    main()
