#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Primal degeneracy of a reduced model at ChainSDP's final point.

Late in ChainSDP's IPM the Schur complement A W^2 A' weighs, in each PSD block's eigenbasis
of X = [V N] diag(big, small) [V N]', the range-range coordinates (V . V') by about 1/mu, the
range-null ones (V . N') by about 1, the null-null ones (N . N') by about mu, and the free
columns (one SOC whose dual goes to zero) by a large factor. Rows that are linearly dependent
on the large part leave A W^2 A' with eigenvalues of order 1 (or mu) against 1/mu: its
condition grows like 1/mu (1/mu^2), and the Schur solves lose the digits that the -v 3 checks
see as E1 and E3. This counts the rows' rank deficiency on

    big       free columns + range-range coordinates (+ order-one blocks with x large)
    big+mid   the same + range-null coordinates

with dense Gram matrices (fine to m of a few 10^4), and reports the rows that carry the
smallest Gram eigenvectors.

    $PY tests/python/chainsdp_degeneracy.py --model MF10.npz --variant p2 --point POINT \
        [--variant v1 --point POINT ...] [--theta 1e-6]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainsdp_bridge as bridge  # noqa: E402
from chainsdp_structure import reduce  # noqa: E402
from models import data_path, read_sos_npz  # noqa: E402


def restricted_rows(npz, point, theta):
    """Sparse matrices (rows x coordinates) of the rows on the big and the mid coordinates."""
    with np.load(npz) as data:
        A = np.asarray(data["A"]).reshape(-1, 5)
        a = np.asarray(data["a"]).reshape(-1, 3) if "a" in data.files else np.zeros((0, 3))
        orders = np.asarray(data["tI_size"]).ravel().astype(np.int64)
        m = len(np.asarray(data["b"]))
    sol = bridge.read_chainsdp_point(point)
    X = np.asarray(sol["X"], dtype=np.float64).ravel()
    offsets = np.concatenate([[0], np.cumsum(orders ** 2)])
    scale = max(float(np.abs(X).max()), 1e-300)
    big_rows, big_cols, big_vals = [a[:, 0].astype(np.int64)], [a[:, 1].astype(np.int64)], [a[:, 2]]
    mid_rows, mid_cols, mid_vals = [], [], []
    next_big = int(a[:, 1].max()) + 1 if len(a) else 0
    next_mid = 0
    entry_block = A[:, 1].astype(np.int64)
    order_of_entry = np.argsort(entry_block, kind="stable")
    starts = np.searchsorted(entry_block[order_of_entry], np.arange(len(orders) + 1))
    ranks = np.zeros(len(orders), dtype=np.int64)
    for k in range(len(orders)):
        n = int(orders[k])
        idx = order_of_entry[starts[k]:starts[k + 1]]
        Xk = X[offsets[k]:offsets[k + 1]].reshape(n, n)
        w, Q = np.linalg.eigh(0.5 * (Xk + Xk.T))
        big = w > theta * scale
        r = int(big.sum())
        ranks[k] = r
        if not len(idx) or r == 0:
            continue
        rows = A[idx, 0].astype(np.int64)
        uniq, inverse = np.unique(rows, return_inverse=True)
        M = np.zeros((len(uniq), n, n))
        i, j, v = A[idx, 2].astype(np.int64), A[idx, 3].astype(np.int64), A[idx, 4]
        np.add.at(M, (inverse, i, j), v)
        off = i != j
        np.add.at(M, (inverse[off], j[off], i[off]), v[off])
        T = np.einsum("ai,kab,bj->kij", Q, M, Q)  # coefficients in X's eigenbasis
        V = np.flatnonzero(big)
        Nn = np.flatnonzero(~big)
        # range-range: svec of the r x r part (off-diagonal times sqrt 2)
        iu = np.triu_indices(r)
        vv = T[:, V][:, :, V][:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, math.sqrt(2.0))
        cols = next_big + np.arange(vv.shape[1])
        next_big += vv.shape[1]
        rr, cc = np.nonzero(np.abs(vv) > 0)
        big_rows.append(uniq[rr]); big_cols.append(cols[cc]); big_vals.append(vv[rr, cc])
        if len(Nn):
            vn = T[:, V][:, :, Nn].reshape(len(uniq), -1) * math.sqrt(2.0)
            cols = next_mid + np.arange(vn.shape[1])
            next_mid += vn.shape[1]
            rr, cc = np.nonzero(np.abs(vn) > 0)
            mid_rows.append(uniq[rr]); mid_cols.append(cols[cc]); mid_vals.append(vn[rr, cc])
    Big = sp.csr_matrix((np.concatenate(big_vals), (np.concatenate(big_rows),
                                                     np.concatenate(big_cols))), shape=(m, next_big))
    Mid = (sp.csr_matrix((np.concatenate(mid_vals), (np.concatenate(mid_rows),
                                                      np.concatenate(mid_cols))), shape=(m, next_mid))
           if mid_vals else sp.csr_matrix((m, 0)))
    return Big, Mid, ranks, orders


def deficiency(R, tol):
    G = (R @ R.T).toarray()
    w, U = sl.eigh(G)
    top = max(float(w[-1]), 1e-300)
    small = np.flatnonzero(w < tol * top)
    return len(small), w, U[:, small]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--v1-lib")
    parser.add_argument("--prefos2-lib")
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--point", action="append", required=True)
    parser.add_argument("--theta", type=float, default=1e-6)
    parser.add_argument("--tol", type=float, default=1e-12)
    args = parser.parse_args()
    path = str(data_path(args.model))
    sos = read_sos_npz(path)
    for variant, point in zip(args.variant, args.point):
        reduced, _, _, handle = reduce(variant, sos, args)
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "reduced.npz"
            layout = bridge.write_npz(reduced, npz)
            Big, Mid, ranks, orders = restricted_rows(npz, point, args.theta)
        d_big, w_big, U_big = deficiency(Big, args.tol)
        d_mid, w_mid, U_mid = deficiency(sp.hstack([Big, Mid]).tocsr(), args.tol)
        # rows carrying the deficient directions of big+mid (and of big)
        weight_mid = np.sum(U_mid ** 2, axis=1)
        weight_big = np.sum(U_big ** 2, axis=1)
        record = dict(model=Path(path).name, variant=variant, m=int(Big.shape[0]),
                      free=int(layout.n_free), big_cols=int(Big.shape[1]), mid_cols=int(Mid.shape[1]),
                      psd_rank_sum=int(ranks[orders >= 2].sum()),
                      scalar_basic=int(ranks[orders == 1].sum()),
                      deficiency_big=d_big, deficiency_big_mid=d_mid,
                      gram_big_smallest=[float(v) for v in w_big[:5]],
                      gram_big_mid_smallest=[float(v) for v in w_mid[:5]],
                      gram_big_top=float(w_big[-1]),
                      gram_big_eigs_lt=[int(np.sum(w_big < t * w_big[-1])) for t in (1e-12, 1e-9, 1e-6, 1e-4)],
                      gram_big_mid_eigs_lt=[int(np.sum(w_mid < t * w_mid[-1])) for t in (1e-12, 1e-9, 1e-6, 1e-4)],
                      rows_in_mid_deficiency=int(np.sum(weight_mid > 1e-6)),
                      rows_in_big_deficiency=int(np.sum(weight_big > 1e-6)))
        print(json.dumps(record), flush=True)
        np.save(Path(tempfile.gettempdir()) / f"deficient_rows_{variant.replace(':', '_')}.npy",
                np.flatnonzero(weight_big > 1e-6))
        if hasattr(handle, "close"):
            handle.close()


if __name__ == "__main__":
    main()
