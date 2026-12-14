#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Scales at ChainSDP's final point of a reduced model that set the rounding of its HSD
direction (ChainSDP src/ipm/ipm_solver.c): the tau equation divides r2 - p'u1 by
denomT = p'u2 - c'W^2c - kappa/tau, a difference of terms of the size of c'W^2c, so the
gap equation's residual E3 grows with c'W^2c (NT scaling W of the final X, S; the free
SOC left out) and with the dual's size.

    $PY tests/python/chainsdp_point_scales.py --model MF30.npz --variant p2[:k=v,...] \
        --point OUT/prefos2_reduced_point.npz [--variant v1 --point ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainsdp_bridge as bridge  # noqa: E402
from chainsdp_structure import reduce  # noqa: E402
from models import data_path, read_sos_npz  # noqa: E402

SQRT2 = math.sqrt(2.0)


def sym_sqrt(M):
    w, V = np.linalg.eigh(M)
    w = np.maximum(w, 0.0)
    return (V * np.sqrt(w)[..., None, :]) @ np.swapaxes(V, -1, -2), w


def nt_scaling(X, S):
    """W with W S W = X for each block (batched)."""
    Sh, _ = sym_sqrt(S)
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, 1e-300)
    Sih = (V / np.sqrt(w)[..., None, :]) @ np.swapaxes(V, -1, -2)
    inner, _ = sym_sqrt(Sh @ X @ Sh)
    return Sih @ inner @ Sih


def scales(npz, point):
    with np.load(npz) as data:
        C = np.asarray(data["C"]).reshape(-1, 4)
        c_free = np.asarray(data["c"]).ravel() if "c" in data.files else np.zeros(0)
        orders = np.asarray(data["tI_size"]).ravel().astype(np.int64)
        b = np.asarray(data["b"]).ravel()
    sol = bridge.read_chainsdp_point(point)
    X, S, y = (np.asarray(sol[k], dtype=np.float64).ravel() for k in ("X", "s", "y"))
    offsets = np.concatenate([[0], np.cumsum(orders ** 2)])
    blocks = C[:, 0].astype(np.int64)
    out = dict(y_norm=float(np.linalg.norm(y)), y_inf=float(np.abs(y).max()),
               by=float(b @ y), iters=sol.get("iters"))
    cwc = 0.0
    cwc_by_order = {}
    xs_total = 0.0
    cx_terms = []    # C_k . X_k per block with cost
    xs_terms = []    # X_k . S_k of those blocks
    for order in np.unique(orders):
        ids = np.flatnonzero(orders == order)
        Xb = np.stack([X[offsets[k]:offsets[k + 1]].reshape(order, order) for k in ids])
        Sb = np.stack([S[offsets[k]:offsets[k + 1]].reshape(order, order) for k in ids])
        Xb = 0.5 * (Xb + np.swapaxes(Xb, 1, 2))
        Sb = 0.5 * (Sb + np.swapaxes(Sb, 1, 2))
        xs_total += float(np.einsum("kij,kij->", Xb, Sb))
        Cb = np.zeros_like(Xb)
        where = np.searchsorted(ids, blocks)
        hit = (where < len(ids)) & (ids[np.minimum(where, len(ids) - 1)] == blocks)
        k, i, j, v = where[hit], C[hit, 1].astype(np.int64), C[hit, 2].astype(np.int64), C[hit, 3]
        np.add.at(Cb, (k, i, j), v)
        off = i != j
        np.add.at(Cb, (k[off], j[off], i[off]), v[off])
        used = np.unique(k)
        if not len(used):
            continue
        cx_terms.append(np.einsum("kij,kij->k", Cb[used], Xb[used]))
        xs_terms.append(np.einsum("kij,kij->k", Xb[used], Sb[used]))
        if order == 1:
            ratio = Xb[used, 0, 0] / np.maximum(Sb[used, 0, 0], 1e-300)
            part = float(np.sum(Cb[used, 0, 0] ** 2 * ratio))
        else:
            W = nt_scaling(Xb[used], Sb[used])
            part = float(np.einsum("kij,kij->", Cb[used], W @ Cb[used] @ W))
        cwc += part
        cwc_by_order[int(order)] = part
    cx = np.concatenate(cx_terms) if cx_terms else np.zeros(0)
    xs = np.concatenate(xs_terms) if xs_terms else np.zeros(0)
    x_free = np.asarray(sol["x_lin"], dtype=np.float64).ravel()
    out["cx_sum"] = float(cx.sum() + c_free @ x_free)
    out["cx_abs_sum"] = float(np.abs(cx).sum() + np.abs(c_free * x_free).sum())
    out["cx_cancellation"] = out["cx_abs_sum"] / max(abs(out["cx_sum"]), 1e-300)
    out["cx2_over_xs"] = float(np.sum(cx ** 2 / np.maximum(xs, 1e-300)))
    out["by_abs_sum"] = float(np.abs(b * y).sum())
    out["by_cancellation"] = out["by_abs_sum"] / max(abs(out["by"]), 1e-300)
    out["cWc_psd_scalar"] = cwc
    out["cWc_by_order"] = cwc_by_order
    out["xs"] = xs_total
    out["c_free_norm"] = float(np.linalg.norm(c_free))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--v1-lib")
    parser.add_argument("--prefos2-lib")
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--point", action="append", required=True)
    args = parser.parse_args()
    path = str(data_path(args.model))
    sos = read_sos_npz(path)
    for variant, point in zip(args.variant, args.point):
        reduced, _, _, handle = reduce(variant, sos, args)
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "reduced.npz"
            layout = bridge.write_npz(reduced, npz)
            record = dict(model=Path(path).name, variant=variant, cs=layout.cs,
                          **scales(npz, point))
        print(json.dumps(record), flush=True)
        if hasattr(handle, "close"):
            handle.close()


if __name__ == "__main__":
    main()
