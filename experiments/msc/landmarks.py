"""Landmark placement for the grafted cultivation DEM (E1).

``GraftedCorners`` is an experiment-side ``LandmarkStrategy`` (CLAUDE.md §7.5: add strategies, never
edit the core). It exists because, on Gidney's desaturation ``gap_dem``:

- the built-in ``grafted`` strategy spends its budget on the virtual pair nodes and leaves out the
  spacetime corners, which turn out to matter most;
- the built-in ``fps`` stalls: clipping leaves small components that cannot be reached from
  ``L``/``R``, and farthest-point sampling keeps picking those (infinite distance).
"""

from __future__ import annotations

import numpy as np

from fastgap.landmarks import FPS, FacesCorners, LandmarkSource, dedupe


def cultivation_meta(num_original_detectors: int, gap_dem) -> dict:
    """The ``meta`` that the ``grafted`` strategies need, read off a desaturation ``gap_dem``.

    Detector ids: ``[0, num_original_detectors)`` come from the circuit, the following ones are
    virtual pair nodes, and the last one is the observable detector. The 5th coordinate of an
    original detector is 0..5 in the colour-code region and 6 or 7 in the surface code.
    """
    coords = gap_dem.get_detector_coordinates()
    virtual = list(range(num_original_detectors, gap_dem.num_detectors - 1))
    colour = [d for d in range(num_original_detectors) if len(coords[d]) > 4 and 0 <= coords[d][4] <= 5]
    return {
        "virtual_nodes": virtual,
        "irregular_region": colour + virtual,
        "switch_time": max(coords[d][2] for d in colour),
    }


class GraftedCorners:
    """``faces_corners``, then the virtual pair nodes as one set, then farthest-point sampling
    over the detectors that are reachable from ``L`` or ``R``."""

    name = "grafted_corners"

    def params(self):
        return {}

    def select(self, graph, coords, meta, k):
        n = graph.num_detectors
        out = FacesCorners().select(graph, coords, meta, k)
        if meta.get("virtual_nodes"):
            out.append(LandmarkSource(frozenset(meta["virtual_nodes"]), "virtual:all"))
        out = dedupe(out)[:k]
        if len(out) < k:
            big = np.iinfo(np.int64).max // 8
            reach = np.flatnonzero(np.minimum(graph.h_l[:n], graph.h_r[:n]) < big)
            out += FPS(candidates=reach.tolist(), initial=out).select(graph, coords, meta, k - len(out))
        return dedupe(out)[:k]
