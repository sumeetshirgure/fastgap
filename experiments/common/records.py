"""The per-shot record (experiments.md §0.2) as Parquet, and the soundness check (§0.3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fastgap.index import GapIndex

COLUMNS = {
    "shot_id": np.int64,
    "num_defects": np.int32,
    "num_blossoms": np.int32,
    "fail": np.int8,
    "gap_exact_db": np.float32,
    "gap_lb_db": np.float32,
    "gap_ub_db": np.float32,
    "gap_exact_int": np.int64,
    "gap_lb_int": np.int64,
    "walk_simple": np.bool_,
    "all_hops_exact": np.bool_,
    "censored": np.bool_,
    "t_decode_ns": np.int32,
    "t_gap_ns": np.int32,
    "t_exact_ns": np.int32,
}


class SoundnessError(AssertionError):
    """gap_lb > gap_exact on some shot. Stop the experiment; never filter such shots."""


def check_soundness(gap_lb_int, gap_exact_int) -> None:
    bad = np.flatnonzero(np.asarray(gap_lb_int) > np.asarray(gap_exact_int))
    if len(bad):
        raise SoundnessError(f"gap_lb > gap_exact on {len(bad)} shots, first at rows {bad[:10].tolist()}")


def make_columns(shot_id, res, exact, fail) -> dict:
    """``res``: fastgap BatchResult, ``exact``: fastgap ExactBatch, for the same shots."""
    cols = {
        "shot_id": shot_id,
        "num_defects": res.num_defects,
        "num_blossoms": res.num_blossoms,
        "fail": fail,
        "gap_exact_db": GapIndex.to_db(exact.gap),
        "gap_lb_db": res.gap_lb_db,
        "gap_ub_db": GapIndex.to_db(res.gap_ub),
        "gap_exact_int": exact.gap_int,
        "gap_lb_int": res.gap_lb_int,
        "walk_simple": res.walk_simple,
        "all_hops_exact": res.all_hops_exact,
        "censored": res.censored,
        "t_decode_ns": res.t_decode_ns,
        "t_gap_ns": res.t_gap_ns,
        "t_exact_ns": exact.t_exact_ns,
    }
    return {k: np.asarray(cols[k]).astype(t) for k, t in COLUMNS.items()}


def write_parquet(path: Path, cols: dict, config: str) -> None:
    n = len(cols["shot_id"])
    arrays = {"config": pa.array([config] * n).dictionary_encode()}
    arrays.update({k: pa.array(v) for k, v in cols.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.table(arrays), tmp, compression="zstd")
    tmp.replace(path)
