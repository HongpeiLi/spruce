# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""PreFOS 2's reduced models as ChainSDP's input files, and ChainSDP's points back.

ChainSDP (GIPM) runs PreFOS v1 in memory (``chainsdp --presolve prefos``,
apps/prefos_presolve.c). This module does the same through files, for a reduced PreFOS 2
Model: ``write_npz`` follows build_reduced, ``read_solution`` follows reduced_point and
``write_original_point`` follows write_point, so that ChainSDP sees what its own route would
give it and its audit (GIPM tools/original_audit.py) reads what its own route would write.

ChainSDP's input (an SOS NPZ, src/io/pdsdp_parser.c) is

    minimize    sum_k <C_k, X_k> + c'x
    subject to  sum_k <A_rk, X_k> + (a x)_r = b_r   for every row r,
                X_k psd (blocks of order 1: X_k >= 0),  x free,

with ``A`` (row, block, i, j, value), ``C`` (block, i, j, value), ``a`` (row, column, value),
``b``, ``c`` and ``tI_size`` (block orders). A value off the diagonal stands for (i, j) and
(j, i), so it is the svec coefficient divided by sqrt(2). ChainSDP negates ``c`` when ``C``
is absent (an SOS file maximizes); ``write_npz`` always writes ``C``, so ``c`` is minimized
as it stands. Its solution (src/io/npz_writer.c) holds the dense blocks ``X`` and ``s``
(column-major, one after the other), ``y`` (one per row) and ``x_lin``, with SeDuMi's signs:
s_k = C_k - sum_r y_r A_rk and a'y = c.

The mapping of a reduced model (build_reduced):

* blocks: the PSD cones, in the reduced model's order; then one order-one block per bounded
  column (x = l + s, or x = u - s; a column bounded on both sides takes two, s and t, and a
  row s + t = u - l), columns in increasing order; then one per inequality row (a x - s = l
  or a x + s = u; a ranged row takes two and a row s + t = u - l). Members of a nonnegative
  cone are columns bounded below by max(l, 0), as v1 hands them to ChainSDP. Columns free on
  both sides are ChainSDP's free variables.
* rows: the reduced rows, then the rows s + t = u - l of the ranged rows, then those of the
  columns bounded on both sides.
* equilibration: every row to unit 2-norm (of its svec coefficients), then b and the cost to
  2-norm at most one: ChainSDP solves for x / bs with the cost c / cs.

Back (reduced_point), with ChainSDP's (X, s, y, x_lin) and D the row scaling:

    y = -cs D y_chainsdp,   x = bs X (svec),   z = -cs s (svec) on the PSD cones,
    x = bs x_lin, z = 0 on the free columns,
    x = l + bs s or u - bs s and z = -(c + A'y) on the bounded columns,

which is the PreFOS 2 convention c + A'y + z = 0. ``write_solution`` writes a point of the
form ``read_npz`` reads in ChainSDP's output format, so that a Clarabel solve of the written
file can stand in for ChainSDP in tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from models import Cone, Model, Unsupported, canonical_csr, svec_index, svec_scale

SQRT2 = math.sqrt(2.0)

# Column kinds (apps/prefos_presolve.c: VAR_PSD, VAR_FREE, VAR_LOWER, VAR_UPPER, VAR_BOXED).
PSD, FREE, LOWER, UPPER, BOXED = range(5)
KIND_NAMES = ("psd", "free", "lower", "upper", "boxed")


def svec_pairs(order):
    """(row, column) of each slot of the row-major lower svec: (0,0), (1,0), (1,1), ..."""
    rows = np.repeat(np.arange(order), np.arange(1, order + 1))
    starts = rows * (rows + 1) // 2
    return rows, np.arange(order * (order + 1) // 2) - starts


@dataclass
class Layout:
    """Where each reduced column and row went in ChainSDP's problem (layout_t)."""

    n: int                     # reduced columns
    m: int                     # reduced rows
    rows: int                  # ChainSDP rows: m, then the rows s + t = u - l
    kind: np.ndarray           # per column: PSD, FREE, LOWER, UPPER or BOXED
    block: np.ndarray          # per column: its block (PSD: the cone's; bounded: s's), or -1
    slot: np.ndarray           # per column: svec slot (PSD), free index (FREE), or -1
    shift: np.ndarray          # per column: l or u of a bounded column, else 0
    orders: np.ndarray         # per block: its order
    row_scale: np.ndarray      # per ChainSDP row
    bs: float
    cs: float
    n_free: int
    n_psd: int
    A: sp.csr_matrix           # the reduced model's A and c, for the bounded columns' z
    c: np.ndarray
    c0: float                  # the reduced model's offset
    meta: dict = field(default_factory=dict)  # ChainSDP's sizes: rows, blocks, nnz, ...


def _classify(model):
    """Kind, block slot and bounds of every column of the reduced model."""
    if model.Q is not None or model.R is not None:
        raise Unsupported("ChainSDP takes a linear objective; the reduced model has Q or R")
    if model.G is not None or model.affine:
        raise Unsupported("ChainSDP takes cones on columns; the reduced model has affine cones")
    n = model.n
    kind = np.full(n, -1, dtype=np.int8)
    cone_of = np.full(n, -1, dtype=np.int64)
    slot = np.full(n, -1, dtype=np.int64)
    lower = model.col_lower.copy()
    upper = model.col_upper.copy()
    psd = []
    for cone in model.cones:
        if cone.type == "NONNEGATIVE":
            if np.any(kind[cone.index] >= 0):
                raise ValueError("a column in two cones")
            lower[cone.index] = np.maximum(lower[cone.index], 0.0)
            continue
        if cone.type != "PSD":
            raise Unsupported(f"ChainSDP takes PSD and nonnegative cones, not {cone.type}")
        if np.any(kind[cone.index] >= 0):
            raise ValueError("a column in two cones")
        if np.any(np.isfinite(lower[cone.index])) or np.any(np.isfinite(upper[cone.index])):
            raise ValueError("a PSD cone member with a finite bound")
        kind[cone.index] = PSD
        cone_of[cone.index] = len(psd)
        slot[cone.index] = np.arange(cone.dim)
        psd.append(cone.order)
    rest = kind < 0
    finite_l, finite_u = np.isfinite(lower), np.isfinite(upper)
    kind[rest & ~finite_l & ~finite_u] = FREE
    kind[rest & finite_l & ~finite_u] = LOWER
    kind[rest & ~finite_l & finite_u] = UPPER
    kind[rest & finite_l & finite_u] = BOXED
    if np.any(upper[rest] < lower[rest]):
        raise ValueError("a column with crossed bounds")
    free = np.flatnonzero(kind == FREE)
    slot[free] = np.arange(len(free))
    return kind, cone_of, slot, lower, upper, np.array(psd, dtype=np.int64)


def write_npz(model, path, objective_scale=1.0):
    """Write the reduced ``model`` as ChainSDP's input NPZ at ``path``, as
    apps/prefos_presolve.c's build_reduced maps it; returns the Layout that read_solution
    needs. ``objective_scale`` is ChainSDP's SOS_GPU_BRIDGE_OBJECTIVE_EXP2 factor (1 on the
    CPU)."""
    kind, cone_of, slot, lower, upper, psd_orders = _classify(model)
    n, m = model.n, model.m
    A = model.A.tocsr()
    n_psd = len(psd_orders)

    # Order-one blocks: bounded columns (two for a box) in column order, then inequality rows
    # (two for a ranged one) in row order.
    bounded = np.flatnonzero((kind == LOWER) | (kind == UPPER) | (kind == BOXED))
    width = np.where(kind[bounded] == BOXED, 2, 1)
    block = np.where(kind == PSD, cone_of, -1)
    block[bounded] = n_psd + np.concatenate([[0], np.cumsum(width)[:-1]]).astype(np.int64)
    n_scalar = int(width.sum())
    shift = np.zeros(n)
    shift[bounded] = np.where(kind[bounded] == UPPER, upper[bounded], lower[bounded])

    row_lo, row_hi = model.row_lower, model.row_upper
    if np.any(np.isinf(row_lo) & np.isinf(row_hi)):
        raise ValueError("the reduced model has a free row")
    inequality = np.flatnonzero(row_lo != row_hi)
    ranged = np.isfinite(row_lo[inequality]) & np.isfinite(row_hi[inequality])
    row_width = np.where(ranged, 2, 1)
    slack = np.full(m, -1, dtype=np.int64)
    slack[inequality] = (n_psd + n_scalar
                         + np.concatenate([[0], np.cumsum(row_width)[:-1]]).astype(np.int64))
    n_blocks = n_psd + n_scalar + int(row_width.sum())
    orders = np.concatenate([psd_orders, np.ones(n_blocks - n_psd, dtype=np.int64)])
    ranged_rows = inequality[ranged]
    boxed = np.flatnonzero(kind == BOXED)
    rows = m + len(ranged_rows) + len(boxed)

    # Right-hand sides: the finite side, less the shifts of bounded columns.
    b = np.zeros(rows)
    b[:m] = np.where(np.isfinite(row_lo), row_lo, row_hi)
    entry_row = np.repeat(np.arange(m, dtype=np.int64), np.diff(A.indptr))
    entry_col = A.indices.astype(np.int64)
    entry_val = A.data.astype(np.float64)
    entry_kind = kind[entry_col]
    is_scalar = (entry_kind == LOWER) | (entry_kind == UPPER) | (entry_kind == BOXED)
    np.subtract.at(b, entry_row[is_scalar], entry_val[is_scalar] * shift[entry_col[is_scalar]])

    # PSD-side entries (row, block, i, j, svec coefficient) and free entries.
    is_psd = entry_kind == PSD
    is_free = entry_kind == FREE
    psd_i = np.zeros(int(is_psd.sum()), dtype=np.int64)
    psd_j = np.zeros_like(psd_i)
    if len(psd_i):
        cols = entry_col[is_psd]
        for order in np.unique(psd_orders):
            hit = psd_orders[cone_of[cols]] == order
            r, c = svec_pairs(int(order))
            psd_i[hit], psd_j[hit] = r[slot[cols[hit]]], c[slot[cols[hit]]]
    sign = np.where(entry_kind[is_scalar] == UPPER, -1.0, 1.0)
    slack_rows = inequality
    slack_sign = np.where(np.isinf(row_hi[inequality]) | np.isfinite(row_lo[inequality]), -1.0, 1.0)
    extra = np.arange(m, rows, dtype=np.int64)
    pair_blocks = np.concatenate([slack[ranged_rows], block[boxed]])
    pair_rhs = np.concatenate([row_hi[ranged_rows] - row_lo[ranged_rows],
                               upper[boxed] - lower[boxed]])
    b[m:] = pair_rhs
    t_row = np.concatenate([entry_row[is_psd], entry_row[is_scalar], slack_rows, extra, extra])
    t_block = np.concatenate([cone_of[entry_col[is_psd]], block[entry_col[is_scalar]],
                              slack[slack_rows], pair_blocks, pair_blocks + 1])
    t_i = np.concatenate([psd_i, np.zeros(len(t_row) - len(psd_i), dtype=np.int64)])
    t_j = np.concatenate([psd_j, np.zeros(len(t_row) - len(psd_j), dtype=np.int64)])
    t_coef = np.concatenate([entry_val[is_psd], sign * entry_val[is_scalar], slack_sign,
                             np.ones(len(extra)), np.ones(len(extra))])
    f_row, f_col, f_val = entry_row[is_free], slot[entry_col[is_free]], entry_val[is_free]

    # Equilibration: rows to unit 2-norm, then b and the cost to norm at most one.
    norm2 = np.zeros(rows)
    np.add.at(norm2, t_row, t_coef * t_coef)
    np.add.at(norm2, f_row, f_val * f_val)
    row_scale = np.where(norm2 > 0, 1.0 / np.sqrt(np.where(norm2 > 0, norm2, 1.0)), 1.0)
    t_coef = t_coef * row_scale[t_row]
    f_val = f_val * row_scale[f_row]
    b = b * row_scale
    bs = max(1.0, float(np.linalg.norm(b)))
    b = b / bs
    cs = max(1.0, float(np.linalg.norm(model.c))) / objective_scale

    # Objective: the free part in c, the rest in C (UPPER columns x = u - s change sign).
    cost = model.c / cs
    n_free = int(np.sum(kind == FREE))
    c_lin = np.zeros(n_free)
    free_cols = np.flatnonzero(kind == FREE)
    c_lin[:] = cost[free_cols]
    obj = np.flatnonzero((model.c != 0) & (kind != FREE))
    obj_i = np.zeros(len(obj), dtype=np.int64)
    obj_j = np.zeros(len(obj), dtype=np.int64)
    on_psd = kind[obj] == PSD
    for order in np.unique(psd_orders):
        hit = on_psd & (psd_orders[np.maximum(cone_of[obj], 0)] == order)
        r, c = svec_pairs(int(order))
        obj_i[hit], obj_j[hit] = r[slot[obj[hit]]], c[slot[obj[hit]]]
    obj_val = np.where(kind[obj] == UPPER, -cost[obj], cost[obj])
    obj_val = np.where(obj_i != obj_j, obj_val / SQRT2, obj_val)

    # Values off the diagonal stand for both triangles: the svec coefficient over sqrt(2).
    t_val = np.where(t_i != t_j, t_coef / SQRT2, t_coef)
    arrays = dict(
        A=np.column_stack([t_row, t_block, t_i, t_j, t_val]).astype(np.float64).reshape(-1, 5),
        b=b,
        C=np.column_stack([block[obj], obj_i, obj_j, obj_val]).astype(np.float64).reshape(-1, 4),
        tI_size=orders.astype(np.int64),
    )
    if n_free:
        arrays["a"] = np.column_stack([f_row, f_col, f_val]).astype(np.float64).reshape(-1, 3)
        arrays["c"] = c_lin
    np.savez(path, **arrays)
    meta = dict(rows=int(rows), blocks=int(n_blocks), psd_blocks=int(np.sum(psd_orders >= 2)),
                scalar_blocks=int(n_blocks - np.sum(psd_orders >= 2)), free=n_free,
                nnz=int(len(t_row) + len(f_row)), nnz_psd=int(len(t_row)), nnz_free=int(len(f_row)),
                psd_order_sq_sum=int(np.sum(psd_orders[psd_orders >= 2] ** 2)),
                inequality_rows=int(len(inequality)), ranged_rows=int(len(ranged_rows)),
                kinds={name: int(np.sum(kind == k)) for k, name in enumerate(KIND_NAMES)})
    return Layout(n=n, m=m, rows=rows, kind=kind, block=block, slot=slot, shift=shift,
                  orders=orders, row_scale=row_scale, bs=bs, cs=cs, n_free=n_free, n_psd=n_psd,
                  A=A, c=model.c.copy(), c0=float(model.c0), meta=meta)


def _block_offsets(orders):
    return np.concatenate([[0], np.cumsum(orders.astype(np.int64) ** 2)])


def read_chainsdp_point(path):
    """ChainSDP's solution NPZ as a dict of arrays (X, s, y, x_lin, tI_size) and its scalars
    (status, iters, pobj, dobj, runtime_sec, ...)."""
    out = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            value = data[key]
            if value.shape == ():
                value = value.item()
                out[key] = value.decode() if isinstance(value, bytes) else value
            else:
                out[key] = np.asarray(value)
    out.setdefault("x_lin", np.zeros(0))
    return out


def read_solution(layout, path):
    """ChainSDP's solution NPZ at ``path`` -> the reduced point (x, y, z) in the PreFOS 2
    convention (c + A'y + z = 0), as reduced_point maps it."""
    point = read_chainsdp_point(path)
    X, S, y_c = (np.asarray(point[k], dtype=np.float64).ravel() for k in ("X", "s", "y"))
    x_lin = np.asarray(point["x_lin"], dtype=np.float64).ravel()
    if not np.array_equal(np.asarray(point["tI_size"]).ravel(), layout.orders):
        raise ValueError("the solution's blocks differ from the layout's")
    if len(y_c) != layout.rows or len(x_lin) != layout.n_free:
        raise ValueError("the solution's rows or free variables differ from the layout's")
    offsets = _block_offsets(layout.orders)
    x = np.zeros(layout.n)
    z = np.zeros(layout.n)
    y = -layout.cs * layout.row_scale[:layout.m] * y_c[:layout.m]
    kind = layout.kind
    psd = np.flatnonzero(kind == PSD)
    if len(psd):
        orders = layout.orders[layout.block[psd]]
        r = np.zeros(len(psd), dtype=np.int64)
        c = np.zeros(len(psd), dtype=np.int64)
        for order in np.unique(orders):
            hit = orders == order
            rr, cc = svec_pairs(int(order))
            r[hit], c[hit] = rr[layout.slot[psd[hit]]], cc[layout.slot[psd[hit]]]
        at = offsets[layout.block[psd]] + r + c * orders
        scale = np.where(r == c, 1.0, SQRT2)
        x[psd] = layout.bs * scale * X[at]
        z[psd] = -layout.cs * scale * S[at]
    free = np.flatnonzero(kind == FREE)
    x[free] = layout.bs * x_lin[layout.slot[free]]
    bounded = np.flatnonzero((kind == LOWER) | (kind == UPPER) | (kind == BOXED))
    s = layout.bs * X[offsets[layout.block[bounded]]]
    x[bounded] = np.where(kind[bounded] == UPPER, layout.shift[bounded] - s,
                          layout.shift[bounded] + s)
    z[bounded] = -(layout.c + layout.A.T @ y)[bounded]
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z).all()):
        raise ValueError("ChainSDP returned a nonfinite point")
    return x, y, z


# ---- the original model's point, as ChainSDP's route writes it --------------------------


def sos_layout(path):
    """Block orders and free columns of an SOS NPZ (the column layout of read_sos_npz:
    free columns, then each block's svec)."""
    with np.load(path, allow_pickle=False) as data:
        orders = np.asarray(data["tI_size"]).ravel().astype(np.int64)
        n_free = int(np.asarray(data["c"]).size) if "c" in data.files else 0
    return orders, n_free


def _dense_blocks(values, orders, n_free, scale_off_diagonal):
    """Svec blocks (after n_free leading entries) -> dense column-major blocks."""
    offsets = _block_offsets(orders)
    svec_offsets = n_free + np.concatenate([[0], np.cumsum(orders * (orders + 1) // 2)])
    dense = np.zeros(int(offsets[-1]))
    for order in np.unique(orders):
        ids = np.flatnonzero(orders == order)
        r, c = svec_pairs(int(order))
        scale = np.where(r == c, 1.0, scale_off_diagonal)
        block = values[svec_offsets[ids][:, None] + np.arange(len(r))] * scale
        base = offsets[ids][:, None]
        dense[base + r + c * order] = block
        dense[base + c + r * order] = block
    return dense


def write_original_point(path, model, orders, n_free, x, y):
    """Write the recovered point (x, y) of an SOS model (read_sos_npz's ``model``, block
    ``orders`` and ``n_free`` free columns) as ChainSDP's route does (write_point): dense X,
    s = C - A'y_chainsdp derived from y, y_chainsdp = -y and x_lin, for original_audit.py."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    reduced_cost = model.c + model.A.T @ y
    X = _dense_blocks(x, orders, n_free, 1.0 / SQRT2)
    S = _dense_blocks(reduced_cost, orders, n_free, 1.0 / SQRT2)
    np.savez(path, X=X, s=S, y=-y, x_lin=x[:n_free], tI_size=orders.astype(np.int64))


# ---- ChainSDP's reading of an NPZ and a writer of its solutions, for tests ----------------


def read_npz(path, name=None):
    """An NPZ as ChainSDP reads it (src/io/pdsdp_parser.c), as a Model: columns x_lin, then
    each block's svec; blocks of order 1 form one nonnegative cone, the others PSD cones;
    the objective C and c (c negated when C is absent). Independent of write_npz, so that a
    solve of the Model checks the file."""
    with np.load(path, allow_pickle=False) as data:
        A_table = np.asarray(data["A"], dtype=np.float64).reshape(-1, 5)
        a_table = (np.asarray(data["a"], dtype=np.float64).reshape(-1, 3) if "a" in data.files
                   else np.zeros((0, 3)))
        C_table = (np.asarray(data["C"], dtype=np.float64).reshape(-1, 4) if "C" in data.files
                   else None)
        b = np.asarray(data["b"], dtype=np.float64).ravel()
        cost = np.asarray(data["c"], dtype=np.float64).ravel() if "c" in data.files else np.zeros(0)
        orders = np.asarray(data["tI_size"]).ravel().astype(np.int64)
    if C_table is None:
        cost = -cost
    n_free = len(cost)
    dims = orders * (orders + 1) // 2
    offsets = n_free + np.concatenate([[0], np.cumsum(dims)])
    n = int(offsets[-1])
    row, blk, i, j = (A_table[:, k].astype(np.int64) for k in range(4))
    columns = np.concatenate([a_table[:, 1].astype(np.int64), offsets[blk] + svec_index(i, j)])
    A = sp.coo_matrix((np.concatenate([a_table[:, 2], A_table[:, 4] * svec_scale(i, j)]),
                       (np.concatenate([a_table[:, 0].astype(np.int64), row]), columns)),
                      shape=(len(b), n))
    c = np.zeros(n)
    c[:n_free] = cost
    if C_table is not None and len(C_table):
        cb, ci, cj = (C_table[:, k].astype(np.int64) for k in range(3))
        np.add.at(c, offsets[cb] + svec_index(ci, cj), C_table[:, 3] * svec_scale(ci, cj))
    cones = [Cone("PSD", int(dims[k]), index=np.arange(offsets[k], offsets[k + 1]),
                  order=int(orders[k])) for k in np.flatnonzero(orders >= 2)]
    singles = offsets[:-1][orders == 1]
    if len(singles):
        cones.append(Cone("NONNEGATIVE", len(singles), index=singles))
    return Model(A=canonical_csr(A), row_lower=b, row_upper=b, col_lower=np.full(n, -np.inf),
                 col_upper=np.full(n, np.inf), c=c, cones=cones, name=name or Path(path).stem,
                 source=str(path), meta={"format": "chainsdp-npz", "free_columns": n_free})


def write_solution(path, orders, n_free, x, y, z, **scalars):
    """A point (x, y, z) of read_npz's Model (PreFOS 2 convention) in ChainSDP's output
    format (src/io/npz_writer.c): dense X and s = -z, y_chainsdp = -y, x_lin."""
    x, y, z = (np.asarray(v, dtype=np.float64) for v in (x, y, z))
    X = _dense_blocks(x, orders, n_free, 1.0 / SQRT2)
    S = _dense_blocks(-z, orders, n_free, 1.0 / SQRT2)
    arrays = dict(X=X, s=S, y=-y, tI_size=np.asarray(orders, dtype=np.int64), **scalars)
    if n_free:
        arrays["x_lin"] = x[:n_free]
    np.savez(path, **arrays)


# ---- order perturbations of a written file, for sensitivity checks -------------------------


def permute_npz(path, row_seed=None, block_seed=None):
    """Rewrite a ChainSDP NPZ at ``path`` with its rows and/or its blocks (PSD blocks among
    themselves, order-one blocks among themselves) in a random order: the same problem, another
    order of ChainSDP's input. Returns (row order, block order) for unpermute_solution."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    rows = len(arrays["b"])
    orders = arrays["tI_size"].astype(np.int64)
    row_order = np.arange(rows)
    block_order = np.arange(len(orders))
    if row_seed is not None:
        row_order = np.random.default_rng(row_seed).permutation(rows)
    if block_seed is not None:
        rng = np.random.default_rng(block_seed)
        psd = np.flatnonzero(orders >= 2)
        scalar = np.flatnonzero(orders < 2)
        block_order = np.concatenate([rng.permutation(psd), rng.permutation(scalar)])
    new_row = np.argsort(row_order)
    new_block = np.argsort(block_order)
    A = arrays["A"].reshape(-1, 5).copy()
    A[:, 0] = new_row[A[:, 0].astype(np.int64)]
    A[:, 1] = new_block[A[:, 1].astype(np.int64)]
    arrays["A"] = A
    if "a" in arrays:
        a = arrays["a"].reshape(-1, 3).copy()
        a[:, 0] = new_row[a[:, 0].astype(np.int64)]
        arrays["a"] = a
    C = arrays["C"].reshape(-1, 4).copy()
    C[:, 0] = new_block[C[:, 0].astype(np.int64)]
    arrays["C"] = C
    arrays["b"] = arrays["b"][row_order]
    arrays["tI_size"] = orders[block_order]
    np.savez(path, **arrays)
    return row_order, block_order


def unpermute_solution(path, row_order, block_order):
    """Rewrite ChainSDP's solution of a permute_npz file in the order of the unpermuted file."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    y = arrays["y"].ravel()
    restored = np.empty_like(y)
    restored[row_order] = y
    arrays["y"] = restored
    orders_new = arrays["tI_size"].ravel().astype(np.int64)
    orders = np.empty_like(orders_new)
    orders[block_order] = orders_new
    new_offsets = _block_offsets(orders_new)
    offsets = _block_offsets(orders)
    for key in ("X", "s"):
        values = arrays[key].ravel()
        out = np.empty_like(values)
        for j, k in enumerate(block_order):
            out[offsets[k]:offsets[k + 1]] = values[new_offsets[j]:new_offsets[j + 1]]
        arrays[key] = out
    arrays["tI_size"] = orders
    np.savez(path, **arrays)


def exact_free_dual(layout, y, c_free=None):
    """The least-norm change dy of a reduced dual y that makes the stationarity of the reduced
    model's free columns exact, c_f + A_f'(y + dy) = 0 (ChainSDP holds it only to its
    tolerance: its free columns are the tail of one SOC whose dual tends to zero). Solved by
    the normal equations of size n_free, (A_f'A_f) w = -(c_f + A_f'y), dy = A_f w, with a tiny
    shift if A_f has dependent columns. Returns (y + dy, z of the bounded columns from it)."""
    import scipy.sparse.linalg as spla
    free = np.flatnonzero(layout.kind == FREE)
    y = np.asarray(y, dtype=np.float64)
    if not len(free):
        return y, None
    Aft = layout.A.tocsc()[:, free].T.tocsr()
    residual = layout.c[free] + Aft @ y
    N = (Aft @ Aft.T).tocsc()
    shift = 1e-14 * max(1.0, float(N.diagonal().max()))
    w = spla.spsolve(N + shift * sp.identity(N.shape[0], format="csc"), -residual)
    y_new = y + Aft.T @ w
    return y_new, -(layout.c + layout.A.T @ y_new)
