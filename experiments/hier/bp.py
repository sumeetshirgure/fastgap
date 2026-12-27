"""Python side of the BP kernel in bp.cc."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

from experiments.common.provenance import RAW
from experiments.hier.qclp import check_matrices, logical_z

SOURCE = Path(__file__).with_name("bp.cc")


@functools.lru_cache(maxsize=1)
def library():
    lib = RAW / "hier" / f"bp-{hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]}.so"
    if not lib.exists():
        lib.parent.mkdir(parents=True, exist_ok=True)
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC", str(SOURCE), "-o", str(tmp)],
                       check=True)
        tmp.replace(lib)
    out = ctypes.CDLL(str(lib))
    out.bp_trials.restype = None
    return out


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def csr(h):
    begin = np.concatenate([[0], np.cumsum(h.sum(axis=1, dtype=np.int64))]).astype(np.int32)
    return begin, np.nonzero(h)[1].astype(np.int32)


def decode(h, prior, syndrome, max_iter=100, stop=True):
    """(iteration of convergence or -1, hard decision, posterior LLRs) of one syndrome."""
    b, v = csr(np.asarray(h, dtype=np.uint8))
    m, n = h.shape
    guess, post = np.zeros(n, dtype=np.uint8), np.zeros(n)
    it = library().bp_decode(n, m, _ptr(b), _ptr(v), _ptr(np.asarray(prior, dtype=np.float64)),
                             _ptr(np.asarray(syndrome, dtype=np.uint8)), max_iter, int(stop), _ptr(guess), _ptr(post))
    return it, guess, post


@functools.lru_cache(maxsize=1)
def _code():
    _, hz = check_matrices()
    bits = np.packbits(logical_z(), axis=1, bitorder="little")
    words = np.zeros((len(bits), (hz.shape[1] + 63) // 64 * 8), dtype=np.uint8)
    words[:, :bits.shape[1]] = bits
    return hz.shape, *csr(hz), np.ascontiguousarray(words).view(np.uint64)


def run_trials(fail, priors, trials: int, seed: int, max_iter: int = 100) -> dict:
    """`priors`: (estimators, records) prior failure probabilities; `fail`: per record. Releases the GIL."""
    (m, n), b, v, lz = _code()
    p = np.clip(np.atleast_2d(np.asarray(priors, dtype=np.float64)), 1e-15, 1 - 1e-15)
    llr = np.ascontiguousarray((np.log1p(-p) - np.log(p)).astype(np.float32))
    fail = np.ascontiguousarray(fail, dtype=np.uint8)
    assert llr.shape[1] == len(fail)
    k = len(llr)
    good, bad = np.zeros((k, max_iter + 1), dtype=np.int64), np.zeros((k, max_iter + 1), dtype=np.int64)
    joint, inner = np.zeros(1 << k, dtype=np.int64), np.zeros(1, dtype=np.int64)
    library().bp_trials(
        n, m, _ptr(b), _ptr(v), len(lz), _ptr(lz), ctypes.c_int64(len(fail)), _ptr(fail), k, _ptr(llr),
        ctypes.c_int64(trials), ctypes.c_uint64(seed), max_iter, _ptr(good), _ptr(bad), _ptr(joint), _ptr(inner))
    return {"trials": trials, "good": good, "bad": bad, "joint": joint, "inner_fails": int(inner[0])}
