"""Streaming decoding of long memories, R >> d (CLAUDE.md §10).

The tower is cut into blocks of ``B`` rounds. Blocks are decoded as they arrive and fused with sparse
blossom into one global minimum-weight matching, while the gap is searched in windows of two
consecutive blocks. The result is ``gap_win = min(d_LR, min over windows)``.

``gap_win`` is **not** a certified lower bound on the gap once a tower has more than two blocks: the
best walk may need more than one window. What the choice of ``B`` buys instead is, on every shot,
``gap_win <= 2 W^c - eta * d_LR`` (CLAUDE.md §10.4; that argument is not peer reviewed). A tower of
one or two blocks has a single window, whose value is the usual certified bound.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from fastgap import _cpp_fastgap
from fastgap.decoder import _prediction_bits, _threshold_int, pack_shots
from fastgap.index import GapIndex
from fastgap.landmarks import FPS, LandmarkStrategy, resolve

logger = logging.getLogger("fastgap")

_VARIANTS = ("bottom", "bulk", "top")
_FORMAT_VERSION = 1
_TIME_AXIS = 2  # stim convention: detector coordinates are (x, y, t)


def _as_dem(dem_or_circuit):
    if hasattr(dem_or_circuit, "detector_error_model"):
        return dem_or_circuit.detector_error_model(decompose_errors=True)
    return dem_or_circuit


def _layers_from_coordinates(dem, rounds: int):
    """(round of every detector, spatial coordinates of every detector)."""
    coords = dem.get_detector_coordinates()
    n = dem.num_detectors
    rows = [coords.get(d, []) for d in range(n)]
    if any(len(c) <= _TIME_AXIS for c in rows):
        raise ValueError("every detector needs coordinates (x, y, t) to find its round")
    times = np.array([c[_TIME_AXIS] for c in rows])
    distinct, layer_of = np.unique(times, return_inverse=True)
    if len(distinct) != rounds + 1:
        raise ValueError(
            f"a memory of {rounds} rounds must have {rounds + 1} detector layers (the last one from the "
            f"final readout), but the DEM has detectors at {len(distinct)} different times")
    if np.any(np.diff(layer_of) < 0):
        raise ValueError("detectors must be numbered round by round")
    space = [tuple(float(x) for x in c[:_TIME_AXIS]) for c in rows]
    return layer_of.astype(np.uint32), space


def _edge_table(core):
    g = core.graph_arrays()
    u = np.repeat(np.arange(core.num_nodes), np.diff(g["offsets"].astype(np.int64)))
    order = np.lexsort((g["weights"], g["neighbors"], u))
    return u[order], g["neighbors"][order], g["weights"][order], g["boundary_side"], np.where(
        g["boundary_side"] != 0, g["boundary_weight"], 0)


class StreamIndex:
    """Precomputed data for streaming decodes of ``d x d x R`` memories of any height ``R``.

    Build it with :meth:`from_generator`. It is derived from one *reference DEM* of ``2d`` rounds;
    the full tower is never needed. The noise must be the same in every bulk round. Towers whose
    noise varies in time are rejected.

    Attributes recorded with the index (CLAUDE.md §10.4): ``block_rounds`` (``B``), ``eta``,
    ``d_lr``, ``crossing_costs`` (``m(k)``) and ``w_perp``. See also :attr:`config`.
    """

    def __init__(self, core, state: Dict[str, Any], landmarks: Dict[str, Dict[str, Any]]):
        self._core = core
        self._state = state
        self._landmarks = landmarks
        self._m = [int(x) for x in state["crossing_costs"]]
        self._strategy: Union[None, str, LandmarkStrategy] = state.get("strategy")

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_generator(
        cls,
        make_dem: Callable[[int], Any],
        distance: int,
        observable: int = 0,
        block_rounds: Optional[int] = None,
        halo_layers: Optional[int] = None,
        strategy: Union[str, LandmarkStrategy] = "auto",
        num_landmarks: int = 16,
        num_threads: Optional[int] = None,
        validate: bool = True,
    ) -> "StreamIndex":
        """Builds an index from a memory-experiment generator.

        Args:
            make_dem: ``make_dem(rounds)`` returns the ``stim.Circuit`` or graphlike
                ``stim.DetectorErrorModel`` of the memory with that many rounds, including the
                initialisation and the final readout. Detectors need coordinates ``(x, y, t)`` and
                must be numbered round by round, as in stim's generated surface-code circuits.
            distance: code distance ``d``. The reference has ``2d`` rounds.
            observable: the observable whose gap is computed.
            block_rounds: rounds per block ``B``. Default: ``B_min``, the smallest ``B <= 2d`` with
                ``eta(B) = 1``. If there is none, ``2d`` with a warning.
            halo_layers: layers around a window in which mates of its defects are treated as
                ordinary defects; mates further out only keep their boundary distances. Default:
                ``B // 2``, reduced if the padding does not allow it.
            strategy, num_landmarks: landmark placement, as in :meth:`GapIndex.from_dem`. It is
                applied to each window variant, using the coordinates of the window's rounds.
            num_threads: threads for the padding check. Default: up to 4.
            validate: also generate one taller DEM and check that the graph assembled from the
                reference is identical to it. Generating it may take seconds for large ``d``.
        """
        distance = int(distance)
        if distance < 2:
            raise ValueError("distance must be at least 2")
        ref_rounds = 2 * distance
        dem = _as_dem(make_dem(ref_rounds))
        reference = _cpp_fastgap.GapIndexCore.create_from_dem(str(dem), int(observable))
        layer_of, space = _layers_from_coordinates(dem, ref_rounds)
        d_lr = int(reference.d_lr)

        # Choose B (CLAUDE.md §10.4).
        m = _cpp_fastgap.crossing_costs(reference, layer_of, distance)
        longest = max(ref_rounds, int(block_rounds or 0))
        m = _cpp_fastgap.extend_crossing_costs(m, 2 * longest + 1)
        if block_rounds is None:
            reached = [b for b in range(2, ref_rounds + 1) if _cpp_fastgap.eta_numerator(m, d_lr, b) >= d_lr]
            block_rounds = reached[0] if reached else ref_rounds
        block_rounds = int(block_rounds)
        eta_numerator = int(_cpp_fastgap.eta_numerator(m, d_lr, block_rounds))
        if eta_numerator < d_lr:
            warnings.warn(
                f"eta = {eta_numerator / d_lr:.3f} < 1 for blocks of {block_rounds} rounds: windowed gaps keep only "
                "this fraction of the distance in the worst case", stacklevel=2)

        threads = min(4, os.cpu_count() or 1) if num_threads is None else int(num_threads)
        halo = block_rounds // 2 if halo_layers is None else int(halo_layers)
        while True:
            core = _cpp_fastgap.StreamIndexCore.create(reference, layer_of, block_rounds, halo)
            if core.check_padding(threads):
                break
            if halo_layers is not None or halo == 0:
                raise ValueError(
                    f"one block of padding is not enough to isolate a window with block_rounds={block_rounds} and "
                    f"halo_layers={halo}; use " + ("fewer halo_layers" if halo else "a larger block_rounds"))
            halo //= 2

        state = {
            "distance": distance,
            "observable": int(observable),
            "block_rounds": block_rounds,
            "halo_layers": halo,
            "eta_numerator": eta_numerator,
            "crossing_costs": [int(x) for x in m],
            "num_landmarks": int(num_landmarks),
            "layer_of": layer_of.tolist(),
            "space": space,
            "dem": str(dem),
        }
        self = cls(core, state, {})
        self._check_bulk_coordinates()
        if validate:
            rounds = core.variant_rounds(0)
            taller = _cpp_fastgap.GapIndexCore.create_from_dem(str(_as_dem(make_dem(rounds))), int(observable))
            self._check_same_graph(taller, rounds)
        for v, name in enumerate(_VARIANTS):
            self._landmarks[name] = self._place(
                core.variant(v), core.variant_rounds(v), self._window_layers(v), strategy)
        core.finalize()
        # Only a name can be reapplied to short towers after a save and load.
        self._strategy = strategy
        self._state["strategy"] = strategy if isinstance(strategy, str) else None
        logger.info("fastgap stream index: %s", self)
        return self

    def _window_layers(self, variant: int):
        b = self.block_rounds
        return [(0, 2 * b - 1), (b, 3 * b - 1), (b, 4 * b)][variant]

    def _check_bulk_coordinates(self):
        """The bulk is translation invariant as a graph; make sure that it is in space too."""
        layer_of, space = np.asarray(self._state["layer_of"]), self._state["space"]
        last = int(layer_of[-1]) - self._core.num_top_layers
        starts = np.searchsorted(layer_of, np.arange(last + 2))
        first = self._core.num_bottom_layers
        for t in range(first + 1, last + 1):
            if space[starts[t]:starts[t + 1]] != space[starts[first]:starts[first + 1]]:
                raise ValueError(f"the detectors of rounds {first} and {t} are not in the same order in space")

    def _check_same_graph(self, real, rounds: int):
        ours = self._core.make_tower_index(rounds)
        same = real.normalising_constant == ours.normalising_constant and all(
            np.array_equal(a, b) for a, b in zip(_edge_table(real), _edge_table(ours)))
        if not same:
            raise ValueError(
                f"the {rounds}-round DEM is not the {2 * self.distance}-round reference with more bulk rounds in it; "
                "streaming needs the same noise in every bulk round")

    def _coordinates(self, rounds: int) -> Dict[int, List[float]]:
        """Detector coordinates (x, y, layer) of a tower of any height."""
        layer_of, space = np.asarray(self._state["layer_of"]), self._state["space"]
        ref = int(layer_of[-1])
        starts = np.searchsorted(layer_of, np.arange(ref + 2))
        nb, nt = self._core.num_bottom_layers, self._core.num_top_layers
        out: Dict[int, List[float]] = {}
        for t in range(rounds + 1):
            source = ref - (rounds - t) if t + nt > rounds else (t if t < nb else nb)
            for x in range(starts[source], starts[source + 1]):
                out[len(out)] = [*space[x], float(t)]
        return out

    def _place(self, core, rounds: int, layers, strategy) -> Dict[str, Any]:
        idx = GapIndex(core)
        coords = self._coordinates(rounds)
        k = self._state["num_landmarks"]
        meta = {"observable": self.observable, "num_landmarks": k}
        # The strategy is chosen by looking at the whole tower, and then sees the window only.
        strategy = resolve(strategy, idx.graph, coords, meta)
        window = {d: c for d, c in coords.items() if layers[0] <= c[-1] <= layers[1]}
        if type(strategy) is FPS and strategy.candidates is None and len(window) < len(coords):
            strategy = FPS(candidates=list(window), initial=strategy.initial)
        idx._place_landmarks(strategy, window, meta, k)
        return {"config": core.strategy_config,
                "sources": [[label, [int(x) for x in nodes]] for label, nodes in core.landmarks]}

    def prepare(self, rounds: int) -> None:
        """Builds the index of a *short* tower (at most ``3B`` rounds) ahead of time. Decoders do
        this on demand, which delays the first such shot. Taller towers need nothing."""
        rounds = int(rounds)
        if rounds < self.min_rounds:
            raise ValueError(f"streaming needs at least {self.min_rounds} rounds, got {rounds}")
        if self._core.is_short(rounds) and not self._core.has_short_index(rounds):
            self._core.set_short_index(rounds, self.tower_index(rounds)._core)

    def tower_index(self, rounds: int) -> GapIndex:
        """A :class:`GapIndex` of one whole tower: the monolithic reference for a windowed run. It
        prices searches only, so it cannot be used in a :class:`GapDecoder` or be saved."""
        rounds = int(rounds)
        if rounds < self.min_rounds:
            raise ValueError(f"streaming needs at least {self.min_rounds} rounds, got {rounds}")
        strategy = self._strategy
        if strategy is None:
            raise ValueError(
                "this index was loaded from a file and was built with a strategy object; set index.strategy to use it")
        core = self._core.make_tower_index(rounds)
        self._place(core, rounds, (0, rounds), strategy)
        return GapIndex(core)

    # ------------------------------------------------------------------ persistence

    def save(self, path) -> None:
        """Writes the reference DEM, the parameters and the landmark sets. Everything else is
        recomputed by :meth:`load`."""
        payload = {
            "format": "fastgap-stream-index",
            "version": _FORMAT_VERSION,
            "state": self._state,
            "landmarks": self._landmarks,
            "fingerprints": self._fingerprints(),
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    def _fingerprints(self) -> List[str]:
        return [f"{int(self._core.variant(v).fingerprint):016x}" for v in range(3)]

    @classmethod
    def load(cls, path) -> "StreamIndex":
        try:
            with open(path) as f:
                payload = json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"'{path}' is not a fastgap stream index") from e
        if not isinstance(payload, dict) or payload.get("format") != "fastgap-stream-index":
            raise ValueError(f"'{path}' is not a fastgap stream index")
        if payload["version"] != _FORMAT_VERSION:
            raise ValueError(f"'{path}' has format version {payload['version']}, expected {_FORMAT_VERSION}")
        state = payload["state"]
        reference = _cpp_fastgap.GapIndexCore.create_from_dem(state["dem"], state["observable"])
        core = _cpp_fastgap.StreamIndexCore.create(
            reference, np.asarray(state["layer_of"], dtype=np.uint32), state["block_rounds"], state["halo_layers"])
        self = cls(core, state, payload["landmarks"])
        if self._fingerprints() != payload["fingerprints"]:
            raise ValueError(f"'{path}' does not match the graph rebuilt from its DEM")
        for v, name in enumerate(_VARIANTS):
            lm = payload["landmarks"][name]
            core.variant(v).set_landmarks([(label, nodes) for label, nodes in lm["sources"]], lm["config"])
        core.finalize()
        return self

    # ------------------------------------------------------------------ properties

    @property
    def strategy(self):
        """Landmark strategy for towers that need their own index (short ones and references)."""
        return self._strategy

    @strategy.setter
    def strategy(self, value) -> None:
        self._strategy = value

    @property
    def distance(self) -> int:
        return self._state["distance"]

    @property
    def observable(self) -> int:
        return self._state["observable"]

    @property
    def num_observables(self) -> int:
        return int(self._core.num_observables)

    @property
    def block_rounds(self) -> int:
        """``B``: rounds per block."""
        return self._state["block_rounds"]

    @property
    def halo_layers(self) -> int:
        return self._state["halo_layers"]

    @property
    def min_rounds(self) -> int:
        return int(self._core.min_rounds)

    @property
    def normalising_constant(self) -> float:
        return float(self._core.normalising_constant)

    @property
    def d_lr_int(self) -> int:
        return int(self._core.d_lr)

    @property
    def d_lr(self) -> float:
        """Weight of the lightest logical (user units)."""
        return self.d_lr_int / self.normalising_constant

    @property
    def eta_times_d_int(self) -> int:
        """``eta * d_LR`` as an exact integer in internal units (negative if ``B`` is far too small)."""
        return self._state["eta_numerator"]

    @property
    def eta(self) -> float:
        """Every shot satisfies ``gap_win <= 2 W^c - eta * d_LR`` (CLAUDE.md §10.4)."""
        return self.eta_times_d_int / self.d_lr_int

    @property
    def crossing_costs_int(self) -> List[int]:
        """``m(k)`` for ``k = 0, 1, ...``: a lower bound on the weight of any path that climbs ``k``
        rounds; exact in the reference for ``k <= d``."""
        return list(self._m)

    @property
    def crossing_costs(self) -> np.ndarray:
        return np.where(np.asarray(self._m) >= _cpp_fastgap.DIST_INF // 2, np.inf,
                        np.asarray(self._m, dtype=np.float64) / self.normalising_constant)

    @property
    def w_perp(self) -> float:
        """``m(1)``: the lightest way to climb one round (user units)."""
        return float(self.crossing_costs[1])

    @property
    def landmarks(self) -> Dict[str, List[str]]:
        """Landmark labels of each window variant."""
        return {name: [label for label, _ in lm["sources"]] for name, lm in self._landmarks.items()}

    @property
    def config(self) -> Dict[str, Any]:
        """What a run should record: ``B``, ``eta``, ``d_LR``, ``w_perp`` and the index parameters."""
        return {
            "distance": self.distance,
            "observable": self.observable,
            "block_rounds": self.block_rounds,
            "halo_layers": self.halo_layers,
            "eta": self.eta,
            "eta_times_d_int": self.eta_times_d_int,
            "d_lr": self.d_lr,
            "d_lr_int": self.d_lr_int,
            "w_perp": self.w_perp,
            "normalising_constant": self.normalising_constant,
            "num_landmarks": self._state["num_landmarks"],
            "strategy_hashes": {
                name: f"{int(self._core.variant(v).strategy_hash):016x}" for v, name in enumerate(_VARIANTS)},
        }

    def num_blocks(self, rounds: int) -> int:
        return int(self._core.num_blocks(int(rounds)))

    def num_detectors(self, rounds: int) -> int:
        return int(self.layer_offsets(rounds)[-1])

    def layer_offsets(self, rounds: int) -> np.ndarray:
        """Entry t is the first detector of layer t; layers ``0..rounds``, then the total."""
        if int(rounds) < self.min_rounds:
            raise ValueError(f"streaming needs at least {self.min_rounds} rounds, got {rounds}")
        return self._core.layer_offsets(int(rounds))

    def __repr__(self) -> str:
        return (f"fastgap.StreamIndex(distance={self.distance}, block_rounds={self.block_rounds}, "
                f"eta={self.eta:.3f}, halo_layers={self.halo_layers})")


@dataclass
class StreamResult:
    """Result of one tower, or of many as arrays. Weights and gaps are in nats; ``*_int`` fields are in
    internal integer units, which is what the inequality of CLAUDE.md §10.4 must use.

    ``gap_win`` may exceed the true gap when ``certified`` is false. Do not treat it as a bound."""

    prediction: np.ndarray
    weight: Any
    gap_win: Any
    gap_win_db: Any
    #: Cut off by the threshold: the windowed value is at least ``gap_win``.
    censored: Any
    #: A single window covered the tower, so ``gap_win`` is a certified lower bound on the gap.
    certified: Any
    rounds: Any
    num_blocks: Any
    num_defects: Any
    #: Windows searched again because a later fusion changed them.
    num_reruns: Any
    #: The largest number of blocks a fusion reached back.
    max_reach: Any
    t_decode_ns: Any
    t_fuse_ns: Any
    t_export_ns: Any
    #: Summed over all window searches (which may run in parallel).
    t_gap_ns: Any
    #: From the arrival of the last round to the final value.
    t_finish_ns: Any
    weight_int: Any
    gap_win_int: Any

    @property
    def windowed(self):
        """More than one window was needed; the opposite of ``certified``."""
        return ~self.certified if isinstance(self.certified, np.ndarray) else not self.certified

    def __len__(self) -> int:
        return len(self.weight)


@dataclass
class WindowResult:
    """Latest value of one window (blocks w and w + 1), in nats."""

    gap: float
    gap_int: int
    censored: bool
    done: bool
    #: Some mate was still matched to the open end of the tower.
    provisional: bool
    num_defects: int
    num_searches: int
    t_gap_ns: int
    #: From the arrival of the round that made the window searchable to its value.
    lag_ns: int


@dataclass
class Prefix:
    """What is known about an unfinished tower. Later rounds may still change it."""

    completed_windows: int
    gap_win: float
    #: With a threshold: a completed window with settled mates is already below it.
    discard: bool


class StreamDecoder:
    """Decodes towers round by round and searches their gap in windows (CLAUDE.md §10).

    Either stream one tower with :meth:`begin`, :meth:`push_round` (layers ``0..R-1``) and
    :meth:`finish` (layer ``R``: the detectors closed by the final readout), or pass complete shots to
    :meth:`decode` or :meth:`decode_batch`. The height ``R`` does not have to be known in advance.

    Args:
        index: the :class:`StreamIndex`.
        num_gap_workers: threads that search windows while the calling thread decodes and fuses
            blocks. 0 searches them on the calling thread. Results never depend on it.
        fusion_core: fuse blocks and export windows on one more thread, so that the calling thread
            only decodes blocks. Results never depend on it.
        check: verify the matching after every fusion and the dual invariants of every window.
            Slow; meant for tests.
    """

    def __init__(self, index: StreamIndex, num_gap_workers: int = 4, check: bool = False,
                 fusion_core: bool = False):
        if num_gap_workers < 0:
            raise ValueError("num_gap_workers must be non-negative")
        self.index = index
        self.check = bool(check)
        self._core = _cpp_fastgap.StreamDecoderCore(index._core, int(num_gap_workers), bool(fusion_core))

    @property
    def num_gap_workers(self) -> int:
        return int(self._core.num_gap_workers)

    # ------------------------------------------------------------------ streaming

    def begin(self, threshold: Optional[float] = None, *, pricing: str = "index", shared_pruning: bool = False) -> None:
        """Starts a new tower and forgets the current one. Options as in :meth:`decode_batch`."""
        self._core.begin(
            threshold=_threshold_int(self.index, threshold), pricing=pricing,
            shared_pruning=bool(shared_pruning), check=self.check)

    def push_round(self, syndrome=None, *, detection_events: Optional[Sequence[int]] = None) -> None:
        """Adds the next detector layer, as a dense binary array with one entry per detector of this
        layer, or as the positions of its detection events within the layer."""
        self._core.push_round(self._layer_events(syndrome, detection_events, None))

    def finish(self, syndrome=None, *, detection_events: Optional[Sequence[int]] = None) -> StreamResult:
        """Adds the last layer and returns the result of the tower."""
        rounds = self.rounds_received
        self.index.prepare(rounds)
        r = self._core.finish(self._layer_events(syndrome, detection_events, rounds))
        out = self._to_result({k: np.asarray([v]) for k, v in r.items()})
        return StreamResult(**{k: v[0] for k, v in vars(out).items()})

    @property
    def rounds_received(self) -> int:
        return int(self._core.rounds_received)

    def _layer_events(self, syndrome, detection_events, rounds: Optional[int]) -> np.ndarray:
        if (syndrome is None) == (detection_events is None):
            raise ValueError("pass either a syndrome or detection_events")
        if detection_events is None:
            syndrome = np.asarray(syndrome).reshape(-1)
            t = self.rounds_received
            # Below the last layer, the layout does not depend on the height of the tower.
            offsets = self.index.layer_offsets(max(t, self.index.min_rounds) + self.index.min_rounds
                                               if rounds is None else rounds)
            if len(syndrome) != offsets[t + 1] - offsets[t]:
                raise ValueError(f"round {t} has {offsets[t + 1] - offsets[t]} detectors, got {len(syndrome)} entries")
            detection_events = np.flatnonzero(syndrome)
        events = np.asarray(detection_events, dtype=np.int64).reshape(-1)
        if len(events) and (events.min() < 0 or events.max() > 0xFFFFFFFF):
            raise ValueError("detection events must be positions within the round")
        return events.astype(np.uint32)

    def prefix(self) -> Prefix:
        """Value of the unfinished tower so far: the minimum over the completed windows."""
        completed, gap, discard = self._core.prefix()
        return Prefix(int(completed), gap / self.index.normalising_constant, bool(discard))

    def windows(self) -> List[WindowResult]:
        """The windows of the current or last tower."""
        nc = self.index.normalising_constant
        return [
            WindowResult(gap=np.inf if w["gap"] < 0 else w["gap"] / nc, gap_int=w["gap"], censored=w["censored"],
                         done=w["done"], provisional=w["provisional"], num_defects=w["num_defects"],
                         num_searches=w["num_searches"], t_gap_ns=w["t_gap_ns"], lag_ns=w["lag_ns"])
            for w in self._core.windows()]

    def block_stats(self) -> List[Dict[str, int]]:
        """Per block: decode, fusion and export time, defects, older defects changed by its fusion,
        how many blocks back the oldest of them is, and the lags: the time from the arrival of the round
        that completed the block to the end of its decode, and to the end of its fusion and exports."""
        return self._core.block_stats()

    # ------------------------------------------------------------------ complete shots

    def decode(self, syndrome=None, rounds: Optional[int] = None, threshold: Optional[float] = None, *,
               detection_events=None, pricing: str = "index", shared_pruning: bool = False,
               round_ns: int = 0) -> StreamResult:
        """Decodes one complete tower of ``rounds`` rounds, given as a dense syndrome or as detector
        ids, both numbered as in the DEM of that many rounds."""
        if rounds is None:
            raise ValueError("pass the number of rounds")
        if (syndrome is None) == (detection_events is None):
            raise ValueError("pass either a syndrome or detection_events")
        n = self.index.num_detectors(rounds)
        if detection_events is not None:
            events = np.asarray(detection_events, dtype=np.int64).reshape(-1)
            if len(events) and (events.min() < 0 or events.max() >= n):
                raise ValueError(f"detection events must be in 0..{n - 1}")
            if len(np.unique(events)) != len(events):
                raise ValueError("duplicate detection events")
            syndrome = np.zeros(n, dtype=np.uint8)
            syndrome[events] = 1
        out = self.decode_batch(np.asarray(syndrome).reshape(1, -1), rounds, threshold, bit_packed_shots=False,
                                pricing=pricing, shared_pruning=shared_pruning, round_ns=round_ns)
        return StreamResult(**{k: v[0] for k, v in vars(out).items()})

    def decode_batch(self, shots, rounds: int, threshold: Optional[float] = None, *, bit_packed_shots: bool = True,
                     pricing: str = "index", shared_pruning: bool = False, round_ns: int = 0) -> StreamResult:
        """Decodes complete towers of ``rounds`` rounds, one after another.

        Args:
            shots: (num_shots, ceil(num_detectors / 8)) bit-packed uint8, as from stim, or dense with
                ``bit_packed_shots=False``.
            rounds: height ``R`` of every tower.
            threshold: post-selection threshold in nats. A search stops as soon as its window is known
                to be at least this good, and reports the threshold with ``censored=True``.
            pricing: ``"index"`` or ``"exact"`` (slow reference with exact distances).
            shared_pruning: stop each search at the smallest window value found so far. ``gap_win`` is
                unchanged; values of single windows may be cut off (CLAUDE.md §10.6).
            round_ns: emulate real time: round t arrives ``(t + 1) * round_ns`` after the start of its
                tower. ``t_finish_ns`` is then the latency after the last round. 0: no waiting.
        """
        return self._to_result(self._run_batch(
            shots, rounds, bit_packed_shots, threshold=_threshold_int(self.index, threshold), pricing=pricing,
            shared_pruning=bool(shared_pruning), round_ns=int(round_ns)))

    def _run_batch(self, shots, rounds, bit_packed_shots=True, **options) -> Dict[str, Any]:
        rounds = int(rounds)
        self.index.prepare(rounds)
        packed = pack_shots(shots, self.index.num_detectors(rounds), bit_packed_shots)
        return self._core.decode_batch(packed, rounds, check=self.check, **options)

    def _to_result(self, r) -> StreamResult:
        nc = self.index.normalising_constant
        gap = np.where(r["gap_win"] < 0, np.inf, r["gap_win"] / nc)
        return StreamResult(
            prediction=_prediction_bits(r["prediction_mask"], self.index.num_observables),
            weight=r["w_star"] / nc,
            gap_win=gap,
            gap_win_db=GapIndex.to_db(gap),
            weight_int=r["w_star"],
            gap_win_int=r["gap_win"],
            **{k: r[k] for k in (
                "censored", "certified", "rounds", "num_blocks", "num_defects", "num_reruns", "max_reach",
                "t_decode_ns", "t_fuse_ns", "t_export_ns", "t_gap_ns", "t_finish_ns")})
