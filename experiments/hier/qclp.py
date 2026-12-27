"""The [[1054, 140]] quasi-cyclic lifted-product code of Meister et al. (arXiv:2405.07433, Eqs. C2, C3)."""

from __future__ import annotations

import functools

import numpy as np

ELL = 31
#: Exponents of the 3 x 5 base matrix over F2[x] / (x^31 - 1) (their Eq. C3).
BASE = ((1, 2, 4, 8, 16), (5, 10, 20, 9, 18), (25, 19, 7, 14, 28))


def lift(exponents, rows, cols) -> np.ndarray:
    """Binary matrix of a sparse polynomial matrix {(i, j): exponent}. rho(x^a) maps basis vector s
    to s + a mod ELL."""
    out = np.zeros((rows * ELL, cols * ELL), dtype=np.uint8)
    s = np.arange(ELL)
    for (i, j), a in exponents.items():
        out[i * ELL + (s + a) % ELL, j * ELL + s] ^= 1
    return out


@functools.lru_cache(maxsize=1)
def check_matrices() -> tuple[np.ndarray, np.ndarray]:
    """(H_X, H_Z). H_Z = [rho(A x I_5) | rho(I_3 x A*)] with A the 3 x 5 base matrix, A* its conjugate
    transpose (5 x 3, exponents negated). H_X is the matching lifted product, with H_X H_Z^T = 0."""
    a, b = 3, 5
    # H_Z: rows (i, k) in 3 x 5; left columns (j, k) in 5 x 5, right columns (i, l) in 3 x 3.
    left = {(i * b + k, j * b + k): BASE[i][j] for i in range(a) for j in range(b) for k in range(b)}
    right = {(i * b + k, i * a + l): -BASE[l][k] for i in range(a) for k in range(b) for l in range(a)}
    hz = np.hstack([lift(left, a * b, b * b), lift(right, a * b, a * a)])
    # H_X: rows (j, l) in 5 x 3; left columns (j, k) in 5 x 5 carry A, right columns (i, l) carry A*.
    left = {(j * a + l, j * b + k): BASE[l][k] for j in range(b) for l in range(a) for k in range(b)}
    right = {(j * a + l, i * a + l): -BASE[i][j] for j in range(b) for l in range(a) for i in range(a)}
    hx = np.hstack([lift(left, a * b, b * b), lift(right, a * b, a * a)])
    return hx, hz


def row_reduce(m: np.ndarray, col_order=None) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form over GF(2), pivoting on columns in `col_order`. Returns the nonzero
    rows (unpacked) and their pivot columns."""
    m = np.array(m, dtype=bool)
    pivots, r = [], 0
    for c in range(m.shape[1]) if col_order is None else col_order:
        hit = np.flatnonzero(m[r:, c])
        if not len(hit):
            continue
        p = r + hit[0]
        if p != r:
            m[[r, p]] = m[[p, r]]
        others = np.flatnonzero(m[:, c])
        m[others[others != r]] ^= m[r]
        pivots.append(int(c))
        r += 1
        if r == len(m):
            break
    return m[:r], pivots


def rank(m) -> int:
    return len(row_reduce(m)[1])


def kernel(h: np.ndarray) -> np.ndarray:
    red, piv = row_reduce(h)
    n = h.shape[1]
    free = np.setdiff1d(np.arange(n), piv)
    out = np.zeros((len(free), n), dtype=bool)
    out[np.arange(len(free)), free] = True
    out[:, piv] = red[:, free].T
    return out


@functools.lru_cache(maxsize=1)
def logical_z() -> np.ndarray:
    """k x n basis of Z logicals: ker(H_X) modulo the row space of H_Z.

    Bit-flip (X) errors e have syndrome H_Z e. A residual X operator with zero syndrome is a logical
    error iff it anticommutes with some Z logical, i.e. iff logical_z() @ residual is nonzero."""
    hx, hz = check_matrices()
    stab, _ = row_reduce(hz)
    stacked = np.vstack([stab, kernel(hx)])
    # Rows of ker(H_X) that are independent of the stabilisers = pivot columns of the transpose.
    _, piv = row_reduce(stacked.T)
    return stacked[[p for p in piv if p >= len(stab)]].astype(np.uint8)


def distance_upper_bound(trials: int, seed: int) -> int:
    """Random information sets: lightest X logical found (ker H_Z, anticommuting with a Z logical)."""
    _, hz = check_matrices()
    ker, lz = kernel(hz), logical_z().astype(np.int32)
    rng = np.random.default_rng(seed)
    best = hz.shape[1]
    for _ in range(trials):
        red, _ = row_reduce(ker, rng.permutation(hz.shape[1]))
        w = red.sum(axis=1)
        for i in np.argsort(w):
            if w[i] >= best:
                break
            if np.any(lz @ red[i].astype(np.int32) % 2):
                best = int(w[i])
                break
    return best


def edge_colouring_layers() -> int:
    """Edge-chromatic number of the bipartite Tanner graph of H_Z: its maximum degree (König)."""
    _, hz = check_matrices()
    return int(max(hz.sum(axis=0).max(), hz.sum(axis=1).max()))


def report() -> dict:
    hx, hz = check_matrices()
    n = hz.shape[1]
    rz, rx, lz = rank(hz), rank(hx), logical_z()
    assert not np.any(hx.astype(np.int32) @ hz.T.astype(np.int32) % 2)
    assert not np.any(hx.astype(np.int32) @ lz.T.astype(np.int32) % 2)
    assert rank(np.vstack([hz, lz])) == rz + len(lz)
    return {"n": n, "k": n - rx - rz, "num_logical_z": len(lz), "m_z": len(hz), "rank_hz": rz, "rank_hx": rx,
            "hz_row_weights": sorted(set(hz.sum(axis=1).tolist())), "hz_col_weights": sorted(set(hz.sum(axis=0).tolist())),
            "hx_hz_commute": True, "cnot_layers": edge_colouring_layers()}


if __name__ == "__main__":
    print(report())
