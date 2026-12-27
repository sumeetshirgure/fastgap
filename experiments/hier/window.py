"""The derived inner window of E3 (experiments.md §3.3): N_layers cycles of tile SWAPs at strength p/r
around one full-strength interaction round each."""

from __future__ import annotations

import math
from dataclasses import dataclass

import stim

from experiments.common.cuboid import Cuboid, memory_circuit
from experiments.hier.qclp import check_matrices, edge_colouring_layers

R_RATIO = 10


def geometry(d: int) -> dict:
    """T_derived = T_swap + T_int from the constructed outer code."""
    _, hz = check_matrices()
    tiles = hz.shape[1] + hz.shape[0]
    side = math.isqrt(tiles - 1) + 1
    layers = edge_colouring_layers()
    per_layer = 3 * (side - 1) * d
    return {"tiles": tiles, "grid_side": side, "cnot_layers": layers, "swap_rounds_per_layer": per_layer,
            "T_swap": layers * per_layer, "T_int": layers, "T_derived": layers * (per_layer + 1)}


def _parts(d: int, p: float):
    c = memory_circuit(d, 9, p)
    i = next(i for i, op in enumerate(c) if isinstance(op, stim.CircuitRepeatBlock))
    return c[:i], c[i].body_copy(), c[i + 1:]


def mixed_circuit(d: int, p: float, before: int, cycles: int, r: float = R_RATIO) -> stim.Circuit:
    """`cycles` repetitions of [`before` SWAP rounds, 1 interaction round, `before` SWAP rounds].

    The interaction round sits in the middle of each cycle. The outer syndrome cycle is periodic, so
    where the window is cut is a convention; this one keeps the time boundaries inside SWAP phases.
    The initial reset, the first round and the final readout have strength p/r."""
    head, quiet, tail = _parts(d, p / r)
    loud = _parts(d, p)[1]
    out = head  # contains the first round
    for c in range(cycles):
        first = before - 1 if c == 0 else 2 * before
        if first:
            out.append(stim.CircuitRepeatBlock(first, quiet))
        out += loud
    out.append(stim.CircuitRepeatBlock(before, quiet))
    return out + tail


@dataclass(frozen=True)
class Derived(Cuboid):
    """A cuboid of T_derived rounds; `p` is the strength of the interaction rounds."""

    @property
    def id(self) -> str:
        return f"d{self.d}-Tderived-p{self.p:g}"

    def circuit(self):
        g = geometry(self.d)
        assert self.rounds == g["T_derived"] and g["swap_rounds_per_layer"] % 2 == 0
        return mixed_circuit(self.d, self.p, g["swap_rounds_per_layer"] // 2, g["cnot_layers"])

    def reference(self):
        """Both kinds of round: d SWAP rounds, one interaction round, d SWAP rounds."""
        return mixed_circuit(self.d, self.p, self.d, 1)

    def describe(self):
        return {**geometry(self.d), "r": R_RATIO, "swap_strength": self.p / R_RATIO, "circuit": (
            "surface_code:rotated_memory_z rounds at p/r, one round at p in the middle of each of the CNOT layers")}
