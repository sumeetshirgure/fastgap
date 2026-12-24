"""Why gap_lb rejects failing shots first: compares failing and correct shots with 10 <= gap_exact < 45 dB.

    python -m experiments.msc.diagnose_failures CONFIG [--chunks 24] [--procs 4]

Takes the shots from the raw records of the first chunks (every failing one, at most 500 correct ones
per chunk), regenerates their detection events from the chunk seeds, and reports for both groups the
defects inside the colour-code graft and the shortfall with landmark and with exact distances.
"""

import argparse
import multiprocessing as mp

import numpy as np
import pyarrow.parquet as pq

from experiments.common.provenance import RESULTS
from experiments.msc.configs import CONFIGS
from experiments.msc.latency import write_csv
from experiments.msc.sampler import Pipeline, raw_dir

_pipes = {}


def chunk_rows(job):
    cid, c = job
    cfg = CONFIGS[cid]
    if cid not in _pipes:
        _pipes[cid] = Pipeline.for_config(cfg)
    p = _pipes[cid]
    region = np.zeros(p.index.num_detectors, dtype=bool)
    region[p.meta["irregular_region"]] = True
    t = pq.read_table(raw_dir(p.config_hash()) / f"chunk-{c:05d}.parquet",
                      columns=["shot_id", "fail", "gap_exact_db", "gap_lb_int"])
    ids, fail, db, lb = (t[k].to_numpy() for k in ("shot_id", "fail", "gap_exact_db", "gap_lb_int"))
    sel = (db >= 10) & (db < 45)
    sel = np.sort(np.concatenate([np.flatnonzero(sel & (fail == 1)), np.flatnonzero(sel & (fail == 0))[:500]]))
    events, found = [], []
    for dets, _, shot in p.sample(cfg.chunk_shots, cfg.seed * 10**6 + c):
        m = np.isin(shot + c * cfg.chunk_shots, ids[sel])
        events.append(dets[m])
        found.append(shot[m] + c * cfg.chunk_shots)
    events = np.concatenate(events)
    assert np.array_equal(np.concatenate(found), ids[sel])
    res, sigma = p.decoder.decode_batch(events), p.decoder.decode_batch(events, pricing="exact")
    assert np.array_equal(res.gap_lb_int, lb[sel]), "regenerated shots do not match the raw records"
    bits = np.unpackbits(events, axis=1, bitorder="little")[:, : len(region)].astype(bool)
    return np.stack([fail[sel], bits[:, region].sum(1), bits.sum(1), db[sel] - res.gap_lb_db, db[sel] - sigma.gap_lb_db], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", choices=list(CONFIGS))
    ap.add_argument("--chunks", type=int, default=24)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    with mp.get_context("spawn").Pool(args.procs) as pool:
        x = np.concatenate(pool.map(chunk_rows, [(args.config, c) for c in range(args.chunks)], chunksize=1))
    out = []
    for f in (0, 1):
        g = x[x[:, 0] == f]
        m, se = g.mean(axis=0), g.std(axis=0) / np.sqrt(len(g))
        out.append({"config": args.config, "failing": f, "shots": len(g), "graft_defects": m[1], "graft_defects_se": se[1],
                    "all_defects": m[2], "shortfall_landmarks_db": m[3], "shortfall_landmarks_se": se[3],
                    "shortfall_exact_distances_db": m[4]})
    write_csv(RESULTS / "msc" / args.config / "failure_diagnosis.csv", out)


if __name__ == "__main__":
    main()
