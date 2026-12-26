"""E3 stage 1: inner records.  python -m experiments.hier.collect [--kind d 10d derived] [--d 5 7 ...] [--procs N]"""

import argparse

from experiments.common.cuboid import collect, collect_threaded
from experiments.hier.configs import CONVERGENCE, KINDS, SHOTS, configs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", nargs="+", choices=KINDS, default=KINDS)
    ap.add_argument("--d", nargs="+", type=int)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--convergence", action="store_true", help="extend the convergence point instead")
    a = ap.parse_args()
    if a.convergence:
        key, i, sizes = CONVERGENCE
        return collect([(configs(*key)[i], max(sizes))], a.procs)
    keys = [k for k in SHOTS if k[0] in a.kind and (a.d is None or k[1] in a.d)]
    collect([(c, SHOTS[k][0]) for k in keys if k[0] != "derived" for c in configs(*k)], a.procs)
    collect_threaded([(c, SHOTS[k][0]) for k in keys if k[0] == "derived" for c in configs(*k)], a.procs)


if __name__ == "__main__":
    main()
