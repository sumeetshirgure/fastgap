"""Physical error rates that give the wanted inner failure rates (experiments.md §3.4: "adjust the
range after a pilot"). Plain MWPM decoding, no gaps; logit(p_in) is fitted as a quadratic in log p.

    python -m experiments.hier.find_p KIND D      # KIND: d, 10d or derived; the output goes into configs.py
"""

import sys
import time

import numpy as np
import pymatching

from experiments.common.cuboid import Cuboid
from experiments.hier.window import Derived, geometry

TARGETS = (0.01, 0.04, 0.055, 0.065, 0.075, 0.085, 0.095, 0.105, 0.12, 0.2)
GRID = {"d": (0.0052, 0.0065, 0.008, 0.0095, 0.011, 0.013), "10d": (0.0032, 0.0038, 0.0044, 0.005, 0.0056, 0.0062),
        "derived": (0.008, 0.0095, 0.011, 0.0125, 0.0145, 0.0165)}


def main(kind: str, d: int, seconds: float = 8.0):
    rounds = {"d": d, "10d": 10 * d, "derived": geometry(d)["T_derived"]}[kind]
    scale = {("derived", 5): 0.75, ("10d", 5): 0.8}.get((kind, d), 1.0)
    x, y, w = [], [], []
    for p in np.array(GRID[kind]) * scale:
        circuit = (Derived if kind == "derived" else Cuboid)("hier", d, p, rounds, 0, 0).circuit()
        m = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
        sampler, k, n, t0 = circuit.compile_detector_sampler(seed=5), 0, 0, time.time()
        while time.time() - t0 < seconds:
            dets, obs = sampler.sample(500, separate_observables=True, bit_packed=True)
            k += int((m.decode_batch(dets, bit_packed_shots=True)[:, 0] != (obs[:, 0] & 1)).sum())
            n += 500
        f = (k + 0.5) / (n + 1)
        x.append(np.log(p)), y.append(np.log(f / (1 - f))), w.append(np.sqrt(k + 0.5))
        print(f"  p={p:.5f} p_in={f:.4f} ({n} shots)")
    fit = np.polyfit(x, y, 2, w=w)
    grid = np.linspace(min(x) - 0.3, max(x) + 0.3, 20001)
    v = np.polyval(fit, grid)
    print(kind, d, tuple(float(f"{np.exp(grid[np.argmin(np.abs(v - np.log(t / (1 - t))))]):.3g}") for t in TARGETS), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
