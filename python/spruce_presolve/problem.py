# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

"""Problems, and their form for the library: a dictionary of arrays of its types."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Optional, Sequence

import numpy as np
import scipy.sparse as sp


@dataclass(eq=False)
class Cone:
    """A cone, by the names of spruce.h, which defines the order of its coordinates.

    Args:
        type: "NONNEGATIVE", "SOC", "RSOC", "PSD", "EXP" or "POW".
        dim: the number of coordinates; for PSD and for direct cones it follows from order and index.
        order: PSD: the order of the matrix, whose lower triangle is given row by row, with the entries
            off the diagonal scaled by sqrt(2).
        alpha: POW: the exponent in (0, 1).
        index: direct cones: the columns of x in the cone, in the order of its coordinates. Affine cones
            have none.
    """

    type: str
    dim: Optional[int] = None
    order: int = 0
    alpha: float = 0.0
    index: Optional[Any] = None

    def __post_init__(self):
        if self.dim is None and self.type == "PSD" and self.order > 0:
            self.dim = self.order * (self.order + 1) // 2
        elif self.dim is None and self.type != "PSD" and self.index is not None:
            self.dim = len(self.index)
        elif self.dim is None:
            raise ValueError(f"the {self.type} cone has no {'order' if self.type == 'PSD' else 'dim'}")


@dataclass(eq=False)
class Problem:
    """The problem

        minimize    (1/2) x'Qx + (1/2) (Rx)'D(Rx) + c'x + c0
        subject to  row_lower <= Ax <= row_upper
                    col_lower <=  x <= col_upper
                    x[cone.index] in the cone, for every cone of cones
                    Gx + h in the product of the cones of affine.

    Matrices are SciPy sparse matrices or NumPy arrays. None stands for what is absent: a bound that is
    infinite, a cost of zero, no matrix. Q is symmetric, and only its upper triangle is read. D holds the
    diagonal of the matrix D. The cones of affine take the rows of G one after another.
    """

    c: Optional[Any] = None
    A: Optional[Any] = None
    row_lower: Optional[Any] = None
    row_upper: Optional[Any] = None
    col_lower: Optional[Any] = None
    col_upper: Optional[Any] = None
    c0: float = 0.0
    Q: Optional[Any] = None
    R: Optional[Any] = None
    D: Optional[Any] = None
    cones: Optional[Sequence[Cone]] = None
    G: Optional[Any] = None
    h: Optional[Any] = None
    affine: Optional[Sequence[Cone]] = None


def doubles(values, size: int, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64, order="C")
    if values.shape != (size,):
        raise ValueError(f"{name} has the shape {values.shape}, not ({size},)")
    return values


def indices(values, name: str) -> np.ndarray:
    values = np.asarray(values)
    index = np.asarray(values, dtype=np.int32, order="C")
    if values.dtype != np.int32 and not np.array_equal(index, values):
        raise ValueError(f"{name} must hold whole numbers below 2^31")
    return index


def _cone_arrays(cones, name: str) -> tuple:
    """The types, dims, orders and alphas of cones, and the members of direct ones, one cone after another."""
    for k, cone in enumerate(cones):
        if name == "affine" and cone.index is not None:
            raise ValueError(f"affine[{k}] has an index; affine cones take the rows of G in order")
        if name == "cones" and (cone.index is None or len(cone.index) != cone.dim):
            raise ValueError(f"cones[{k}] must have an index of {cone.dim} columns, its dim")
    index = None
    if name == "cones":
        index = np.concatenate([np.zeros(0, dtype=np.int32), *(cone.index for cone in cones)])
        index = indices(index, "the index of a cone")
    return (
        [cone.type for cone in cones],
        indices([cone.dim for cone in cones], f"the dims of {name}"),
        indices([cone.order for cone in cones], f"the orders of {name}"),
        np.array([cone.alpha for cone in cones], dtype=np.float64),
        index,
    )


def arrays_of(p: Problem) -> dict:
    """The arrays of a problem: those of the library's types as they are, and the others converted. A matrix
    is its number of rows, their starts, and the columns and values of its entries; None if it is absent."""
    Q = None if p.Q is None else sp.triu(sp.csr_matrix(p.Q))
    matrices = {"A": p.A, "Q": Q, "R": p.R, "G": p.G}
    matrices = {name: sp.csr_matrix(M) for name, M in matrices.items() if M is not None}
    sizes = [np.size(v) for v in (p.c, p.col_lower, p.col_upper) if v is not None]
    sizes += [M.shape[1] for M in matrices.values()]
    if not sizes:
        raise ValueError("the problem has no c, no bounds of x and no matrix")
    n = sizes[0]
    if n >= 2**31:
        raise ValueError(f"the problem has {n} columns, more than 2^31 - 1")
    rows = {"A": 0, "Q": 0, "R": 0, "G": 0}
    arrays = {"n": n, "c0": float(p.c0), **dict.fromkeys(rows)}
    for name, M in matrices.items():
        if M.shape[1] != n or M.shape[0] >= 2**31 or (name == "Q" and M.shape[0] != n):
            raise ValueError(f"{name} has the shape {M.shape}, and the problem {n} columns")
        rows[name] = M.shape[0]
        arrays[name] = (
            M.shape[0],
            np.asarray(M.indptr, dtype=np.int64, order="C"),
            indices(M.indices, f"the columns of {name}"),
            np.asarray(M.data, dtype=np.float64, order="C"),
        )
    for name, size, absent in (
        ("c", n, 0.0),
        ("row_lower", rows["A"], -np.inf),
        ("row_upper", rows["A"], np.inf),
        ("col_lower", n, -np.inf),
        ("col_upper", n, np.inf),
    ):
        values = getattr(p, name)
        arrays[name] = np.full(size, absent) if values is None else doubles(values, size, name)
    for name, matrix in (("D", "R"), ("h", "G")):
        values = getattr(p, name)
        if values is None and rows[matrix] > 0:
            raise ValueError(f"the problem has {matrix}, but no {name}")
        arrays[name] = doubles([] if values is None else values, rows[matrix], name)
    for name in ("cones", "affine"):
        arrays[name] = _cone_arrays(getattr(p, name) or [], name)
    return arrays


def problem_of(arrays: dict) -> Problem:
    """The problem of such a dictionary."""
    data = {field.name: arrays[field.name] for field in fields(Problem)}
    for name in "AQRG":
        if data[name] is not None:
            rows, start, col, val = data[name]
            data[name] = sp.csr_matrix((val, col, start), shape=(rows, arrays["n"]))
    if data["A"] is None:
        data["A"] = sp.csr_matrix((0, arrays["n"]))
    if data["Q"] is not None:
        data["Q"] = data["Q"] + sp.triu(data["Q"], 1).T
    for name, matrix in (("D", "R"), ("h", "G")):
        if data[matrix] is None:
            data[name] = None
    for name in ("cones", "affine"):
        types, dim, order, alpha, index = data[name]
        members = [None] * len(types) if index is None else np.split(index, np.cumsum(dim))
        data[name] = [Cone(*cone) for cone in zip(types, dim.tolist(), order.tolist(), alpha.tolist(), members)]
    return Problem(**data)


def fault(arrays: dict) -> str:
    """What is wrong with a problem that the library rejected, which does not tell."""
    n = arrays["n"]
    for name in ("c", "c0", "D", "h"):
        if not np.isfinite(arrays[name]).all():
            return f"{name} has an entry that is not finite"
    for name, sign in (("row_lower", 1), ("row_upper", -1), ("col_lower", 1), ("col_upper", -1)):
        if not (sign * arrays[name] < np.inf).all():
            return f"{name} has an entry that is nan or {sign * np.inf}"
    for name in "AQRG":
        if arrays[name] is None:
            continue
        rows, start, col, val = arrays[name]
        if (np.diff(start) < 0).any():
            return f"the row starts of {name} decrease"
        if ((col < 0) | (col >= n)).any():
            return f"{name} has an entry in a column outside 0, ..., {n - 1}"
        if not np.isfinite(val).all():
            return f"{name} has an entry that is not finite"
        places = np.sort(np.repeat(np.arange(rows), np.diff(start)) * n + col)
        if (np.diff(places) == 0).any():
            return f"{name} has two entries at one place; its method sum_duplicates adds them up"
    for name in ("cones", "affine"):
        types, dims, orders, alphas, _ = arrays[name]
        for k, (type, dim, order, alpha) in enumerate(zip(types, dims.tolist(), orders.tolist(), alphas)):
            valid = {
                "NONNEGATIVE": dim >= 1,
                "SOC": dim >= 1,
                "RSOC": dim >= 2,
                "PSD": order >= 1 and dim == order * (order + 1) // 2,
                "EXP": dim == 3,
                "POW": dim == 3 and 0 < alpha < 1,
            }
            if not valid[type]:
                return f"{name}[{k}] is a {type} cone with dim {dim}, order {order} and alpha {alpha}"
    types, dims, _, _, index = arrays["cones"]
    if ((index < 0) | (index >= n)).any():
        return f"a cone has a column outside 0, ..., {n - 1}"
    if len(np.unique(index)) < len(index):
        return "a column is twice in the cones"
    free = index[np.repeat(np.array(types, dtype=str) != "NONNEGATIVE", dims)]
    if np.isfinite(arrays["col_lower"][free]).any() or np.isfinite(arrays["col_upper"][free]).any():
        return "a column in a cone other than NONNEGATIVE has a bound"
    rows, dim = arrays["G"][0] if arrays["G"] else 0, arrays["affine"][1].sum()
    if rows != dim:
        return f"G has {rows} rows, and the cones of affine {dim}"
    return "the problem, or a face, is invalid"
