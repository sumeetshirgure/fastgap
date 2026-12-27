"""Offline windowed gaps for towers whose noise varies from round to round.

:class:`fastgap.StreamDecoder` needs the same noise in every bulk round. :class:`TowerDecoder` does
not: it takes the DEM of one complete tower, decodes it at once, and searches the same windows of two
consecutive blocks on that final dual state (CLAUDE.md §10.1). It is not a streaming decoder and
holds the whole tower in memory.

As in streaming, ``gap_win`` of a tower with more than one window is **not** a certified lower bound
on the gap. With ``eta`` from :func:`choose_block_rounds`, every shot satisfies
``gap_win <= 2 W^c - eta * d_LR`` (CLAUDE.md §10.4; that argument is not peer reviewed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np

from fastgap import _cpp_fastgap
from fastgap.decoder import _prediction_bits, pack_shots
from fastgap.index import GapIndex
from fastgap.landmarks import LandmarkStrategy
from fastgap.stream import _layers_from_coordinates


class PaddingError(ValueError):
    """A window's slice of the tower is too short: some distance in it is longer than in the tower."""


def _layers(dem):
    times = {c[2] for c in dem.get_detector_coordinates().values() if len(c) > 2}
    return _layers_from_coordinates(dem, len(times) - 1)


@dataclass
class BlockChoice:
    """``B_min`` and what it was computed from (CLAUDE.md §10.4), in internal units."""

    block_rounds: int
    eta_times_d_int: int
    d_lr_int: int
    crossing_costs_int: List[int]
    normalising_constant: float

    @property
    def eta(self) -> float:
        return self.eta_times_d_int / self.d_lr_int


def choose_block_rounds(reference_dem, distance: int, observable: int = 0) -> BlockChoice:
    """The smallest ``B <= 2d`` with ``eta(B) = 1``, or ``2d`` if there is none. The reference DEM
    must contain every kind of round that occurs in the tower."""
    core = _cpp_fastgap.GapIndexCore.create_from_dem(str(reference_dem), int(observable))
    layer_of, _ = _layers(reference_dem)
    cap = 2 * int(distance)
    m = _cpp_fastgap.crossing_costs(core, layer_of, int(distance))
    m = _cpp_fastgap.extend_crossing_costs(m, 2 * cap + 1)
    d_lr = int(core.d_lr)
    b = next((b for b in range(2, cap + 1) if _cpp_fastgap.eta_numerator(m, d_lr, b) >= d_lr), cap)
    return BlockChoice(b, int(_cpp_fastgap.eta_numerator(m, d_lr, b)), d_lr, [int(x) for x in m],
                       core.normalising_constant)


@dataclass
class TowerResult:
    """Arrays with one entry per shot; ``*_int`` in internal units, the others in nats."""

    prediction: np.ndarray
    weight: np.ndarray
    gap_win: np.ndarray
    weight_int: np.ndarray
    gap_win_int: np.ndarray
    num_defects: np.ndarray
    #: The exact gap with ``certify_gap=True``, or -1 where only the two-decode baseline can tell.
    gap_exact_int: np.ndarray


class TowerDecoder:
    """Args:
        dem: the whole tower; detectors need coordinates ``(x, y, t)`` and are numbered by round.
        block_rounds: ``B``. Windows are pairs of consecutive blocks.
        halo_layers: rounds around a window in which mates of its defects count as ordinary
            defects; mates further out only keep their boundary distances. Default ``B // 2``.
        padding: rounds beyond the halo that a window's index covers. Default: ``B``, doubled
            until the distances in every window equal those of the tower.
        check: verify the dual invariants of every window. Slow; meant for tests.
    """

    def __init__(self, dem, block_rounds: int, observable: int = 0, strategy: Union[str, LandmarkStrategy] = "faces_corners",
                 num_landmarks: int = 16, halo_layers: Optional[int] = None, padding: Optional[int] = None,
                 validate: bool = True, check: bool = False):
        layer_of, space = _layers(dem)
        self.tower = GapIndex.from_dem(dem, observable=observable, strategy="boundary_only")
        self.check = bool(check)
        self.rounds = int(layer_of[-1])
        self.block_rounds = b = int(block_rounds)
        if b < 1:
            raise ValueError("block_rounds must be positive")
        halo = b // 2 if halo_layers is None else int(halo_layers)
        starts = np.searchsorted(layer_of, np.arange(self.rounds + 2))
        num_blocks = max(1, -(-self.rounds // b))
        core = self.tower._core
        pads = [b, 2 * b, 4 * b, 8 * b] if padding is None else [int(padding)]
        for pad in pads:
            try:
                self._build(core, layer_of, space, starts, num_blocks, halo, pad, strategy, num_landmarks, observable,
                            validate)
                break
            except PaddingError:
                if pad == pads[-1]:
                    raise
        self.halo_layers, self.padding = halo, pad

    def _build(self, core, layer_of, space, starts, num_blocks, halo, pad, strategy, num_landmarks, observable, validate):
        b = self.block_rounds
        self.windows, self.indices, known = [], [], {}
        h_l, h_r = core.h_l, core.h_r

        def nodes(lo, hi):  # layers lo..hi, clipped to the tower
            return int(starts[max(lo, 0)]), int(starts[min(hi, self.rounds) + 1])

        for w in range(max(1, num_blocks - 1)):
            lo, hi = w * b, (self.rounds if w + 2 >= num_blocks else (w + 2) * b - 1)
            (begin, end), (z0, z1) = nodes(lo, hi), nodes(lo - halo, hi + halo)
            s0, s1 = nodes(lo - halo - pad, hi + halo + pad)
            part = _cpp_fastgap.slice_index(core, s0, s1)
            key = (part.fingerprint, begin - s0, end - s0, z0 - s0, z1 - s0)
            if not (np.array_equal(part.h_l[z0 - s0:z1 - s0], h_l[z0:z1]) and np.array_equal(
                    part.h_r[z0 - s0:z1 - s0], h_r[z0:z1])):
                raise PaddingError("the padding is too small for exact boundary distances; increase padding")
            if key not in known:
                if validate:
                    p0, p1 = nodes(lo - halo - 2 * pad, hi + halo + 2 * pad)
                    self._check_padding(part, _cpp_fastgap.slice_index(core, p0, p1), s0 - p0, z0 - s0, z1 - s0,
                                        nodes(lo - halo, lo - halo)[1] - s0 if lo > halo else None,
                                        nodes(hi + halo, hi + halo)[0] - s0 if hi + halo < self.rounds else None)
                coords = {x - s0: [*space[x], float(layer_of[x])] for x in range(begin, end)}
                GapIndex(part)._place_landmarks(strategy, coords, {"observable": observable}, num_landmarks)
                known[key] = len(self.indices)
                self.indices.append(part)
            self.windows.append((begin, end, z0, z1, s0, known[key]))
        self._layers = ([int(x) for x in starts], self._w_perp(core, layer_of))
        self._core = self._make_core()

    def clone(self) -> "TowerDecoder":
        """A decoder for another thread. It shares the (immutable) indices with this one."""
        out = object.__new__(TowerDecoder)
        out.__dict__.update(self.__dict__)
        out._core = self._make_core()
        return out

    def _make_core(self):
        return _cpp_fastgap.TowerDecoderCore(self.tower._core, self.windows, self.indices, *self._layers)

    @staticmethod
    def _w_perp(core, layer_of) -> int:
        g = core.graph_arrays()
        u = np.repeat(np.arange(core.num_nodes), np.diff(g["offsets"].astype(np.int64)))
        dt = np.abs(layer_of[u].astype(np.int64) - layer_of[g["neighbors"]].astype(np.int64))
        return int(np.min(g["weights"][dt > 0] // dt[dt > 0]))

    @staticmethod
    def _check_padding(part, big, shift, z0, z1, low_end, high_begin) -> None:
        """Distances inside the zone must not change with twice the padding. A path that leaves the
        zone does so through its outermost layers, so distances from those are enough."""
        sources = ([] if low_end is None else list(range(z0, low_end))) + (
            [] if high_begin is None else list(range(high_begin, z1)))
        for x in sources:
            if not np.array_equal(part.dijkstra([(x, 0)])[z0:z1], big.dijkstra([(x + shift, 0)])[z0 + shift:z1 + shift]):
                raise PaddingError("the padding is too small to isolate a window; increase padding")

    @property
    def d_lr_int(self) -> int:
        return int(self.tower._core.d_lr)

    @property
    def normalising_constant(self) -> float:
        return self.tower.normalising_constant

    def decode_batch(self, shots, *, bit_packed_shots: bool = True, pricing: str = "index",
                     certify_gap: bool = False) -> TowerResult:
        """``certify_gap`` also computes the exact gap of the whole tower without a second decode:
        from the final dual state, a lower bound (exact reduced costs) and the cost of the walk that
        attains it. Where they differ, ``gap_exact_int`` is -1."""
        packed = pack_shots(shots, self.tower.num_detectors, bit_packed_shots)
        r = self._core.decode_batch(packed, pricing=pricing, check=self.check, certify_gap=bool(certify_gap))
        nc = self.normalising_constant
        return TowerResult(
            prediction=_prediction_bits(r["prediction_mask"], self.tower.num_observables), weight=r["w_star"] / nc,
            gap_win=r["gap_win"] / nc, weight_int=r["w_star"], gap_win_int=r["gap_win"], num_defects=r["num_defects"],
            gap_exact_int=r["gap_exact"])
