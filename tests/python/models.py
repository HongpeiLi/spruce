# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Problem data for the PreFOS 2 harness: MPS loading and seeded generators.

Every model is a *minimization* in the form of include/PreFOS/PreFOS.h::

    minimize    1/2 x'Qx + 1/2 (Rx)'D(Rx) + c'x + c0
    subject to  row_lower <= A x <= row_upper
                col_lower <=   x <= col_upper
                x[cone k] in K_k                  (direct cones)
                G x + h in K_G                    (affine cones)

Conventions
-----------
* ``A``, ``R`` and ``G`` are ``scipy.sparse.csr_matrix`` (float64, sorted column indices,
  no duplicates, no explicit zeros). ``Q`` is the full symmetric matrix (both triangles);
  a binding that wants one triangle takes it.
* Absent sides and bounds are +-inf. Magnitudes >= 1e20 (HiGHS' ``infinite_bound`` and
  the MPS habit of writing 1e30) are mapped to +-inf.
* Maximization: a source that maximizes f is stored as the minimization of -f, so ``c``,
  ``c0`` and ``Q`` are negated and ``objective_sign`` is -1. The value in the source's
  own sense is ``objective_sign * model.objective(x)``. Every dual in this harness refers
  to the stored minimization: grad f(x) + A'y + z (+ G'affine_z) = 0.
* Integrality is dropped (LP relaxation); ``n_integer`` counts the dropped markers.

Generated models carry ``planted``: the status they were built to have and, for optimal
ones, a KKT point (x, y, z[, affine_z]) and its objective. Generators use small dyadic
numbers, so the planted point satisfies the KKT conditions exactly in floating point.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

INFINITE_BOUND = 1e20
CONE_TYPES = ("NONNEGATIVE", "SOC", "RSOC", "PSD", "EXP", "POW")


def canonical_csr(matrix, shape=None):
    """CSR float64 with sorted indices, summed duplicates and no explicit zeros."""
    out = sp.csr_matrix(matrix, shape=shape, dtype=np.float64)
    out.sum_duplicates()
    out.eliminate_zeros()
    out.sort_indices()
    out.indices = out.indices.astype(np.int32, copy=False)
    return out


def infinite_to_inf(values):
    """Float64 copy with |v| >= 1e20 mapped to +-inf."""
    values = np.array(values, dtype=np.float64, copy=True).reshape(-1)
    values[values >= INFINITE_BOUND] = np.inf
    values[values <= -INFINITE_BOUND] = -np.inf
    return values


@dataclass
class Cone:
    """One cone block.

    Direct cones list their member columns in ``index`` (in cone order); affine cones have
    ``index=None`` and occupy ``dim`` consecutive rows of ``G``. PSD cones use the
    row-major lower-triangle svec with off-diagonals scaled by sqrt(2) and need ``order``;
    power cones need ``alpha`` in (0, 1).
    """

    type: str
    dim: int
    index: np.ndarray | None = None
    order: int = 0
    alpha: float = 0.0

    def __post_init__(self):
        if self.type not in CONE_TYPES:
            raise ValueError(f"unknown cone type {self.type!r}")
        self.dim = int(self.dim)
        if self.index is not None:
            self.index = np.ascontiguousarray(self.index, dtype=np.int32)
            if self.index.shape != (self.dim,):
                raise ValueError("cone index length differs from its dimension")
        if self.type == "PSD" and self.order * (self.order + 1) // 2 != self.dim:
            raise ValueError("PSD cone needs dim = order (order + 1) / 2")


@dataclass
class Model:
    """A minimization problem in the PreFOS 2 form (see the module docstring)."""

    A: sp.csr_matrix
    row_lower: np.ndarray
    row_upper: np.ndarray
    col_lower: np.ndarray
    col_upper: np.ndarray
    c: np.ndarray
    c0: float = 0.0
    Q: sp.csr_matrix | None = None
    R: sp.csr_matrix | None = None
    D: np.ndarray | None = None
    cones: list = field(default_factory=list)
    G: sp.csr_matrix | None = None
    h: np.ndarray | None = None
    affine: list = field(default_factory=list)
    name: str = ""
    source: str = ""
    objective_sign: float = 1.0
    n_integer: int = 0
    planted: dict | None = None

    def __post_init__(self):
        self.A = canonical_csr(self.A)
        m, n = self.A.shape
        self.row_lower = infinite_to_inf(self.row_lower)
        self.row_upper = infinite_to_inf(self.row_upper)
        self.col_lower = infinite_to_inf(self.col_lower)
        self.col_upper = infinite_to_inf(self.col_upper)
        self.c = np.array(self.c, dtype=np.float64).reshape(-1)
        self.c0 = float(self.c0)
        if self.row_lower.shape != (m,) or self.row_upper.shape != (m,):
            raise ValueError("row sides must have one entry per row of A")
        if self.col_lower.shape != (n,) or self.col_upper.shape != (n,) or self.c.shape != (n,):
            raise ValueError("bounds and costs must have one entry per column of A")
        if self.Q is not None:
            self.Q = canonical_csr(self.Q)
            if self.Q.shape != (n, n):
                raise ValueError("Q must be n x n")
            if self.Q.nnz == 0:
                self.Q = None
        if self.R is not None:
            self.R = canonical_csr(self.R)
            if self.R.shape[1] != n:
                raise ValueError("R must have n columns")
            self.D = np.array(self.D, dtype=np.float64).reshape(-1)
            if self.D.shape != (self.R.shape[0],):
                raise ValueError("D must have one entry per row of R")
            if self.R.shape[0] == 0:
                self.R, self.D = None, None
        if self.G is not None:
            self.G = canonical_csr(self.G)
            self.h = np.array(self.h, dtype=np.float64).reshape(-1)
            if self.G.shape[1] != n or self.h.shape != (self.G.shape[0],):
                raise ValueError("G must have n columns and h one entry per row of G")
            if sum(cone.dim for cone in self.affine) != self.G.shape[0]:
                raise ValueError("affine cone dimensions must add up to the rows of G")
        elif self.affine:
            raise ValueError("affine cones need G and h")
        for cone in self.cones:
            if cone.index is None:
                raise ValueError("direct cones need member columns")
        for cone in self.affine:
            if cone.index is not None:
                raise ValueError("affine cones take rows of G, not columns")

    # ---- sizes and classes ----------------------------------------------------------

    @property
    def m(self):
        return self.A.shape[0]

    @property
    def n(self):
        return self.A.shape[1]

    @property
    def nnz(self):
        return self.A.nnz

    @property
    def nnz_q(self):
        """Nonzeros of Q's upper triangle (diagonal included), as the libraries store it."""
        return int(sp.triu(self.Q).nnz) if self.Q is not None else 0

    @property
    def is_lp(self):
        return self.Q is None and self.R is None and not self.cones and self.G is None

    @property
    def is_qp(self):
        return not self.is_lp and not self.cones and self.G is None

    def size(self):
        """rows, cols, nnz (of A), nnz_q (upper triangle of Q) and nnz_total = nnz + nnz_q,
        the measure reduced sizes are ranked by."""
        nnz, nnz_q = int(self.nnz), self.nnz_q
        return {"rows": int(self.m), "cols": int(self.n), "nnz": nnz, "nnz_q": nnz_q,
                "nnz_total": nnz + nnz_q}

    # ---- objective ------------------------------------------------------------------

    def hessian(self):
        """H = Q + R' diag(D) R as CSR, or None for a linear objective."""
        parts = []
        if self.Q is not None:
            parts.append(self.Q)
        if self.R is not None:
            parts.append(self.R.T @ sp.diags(self.D) @ self.R)
        if not parts:
            return None
        return canonical_csr(sum(parts[1:], parts[0]))

    def hessian_times(self, x):
        out = np.zeros(self.n)
        if self.Q is not None:
            out += self.Q @ x
        if self.R is not None:
            out += self.R.T @ (self.D * (self.R @ x))
        return out

    def objective(self, x):
        x = np.asarray(x, dtype=np.float64)
        value = self.c0 + float(self.c @ x)
        if self.Q is not None:
            value += 0.5 * float(x @ (self.Q @ x))
        if self.R is not None:
            rx = self.R @ x
            value += 0.5 * float(self.D @ (rx * rx))
        return value

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)


# ---- MPS ----------------------------------------------------------------------------


def model_name(path):
    name = Path(path).name
    for suffix in (".gz", ".bz2", ".mps", ".MPS", ".qps", ".QPS", ".lp"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def mps_set_name_clash(path):
    """Whether an RHS or RANGES line of an MPS file names a set that is also a row name.

    HiGHS' free-format parser then takes the set name as omitted and reads the line's
    first pair as (row, value): DPKLO1 (Maros-Meszaros) names its RHS set "1", a row
    name, and is read with wrong sides. Its fixed-format parser reads such files right.
    """
    import gzip

    opener = gzip.open if str(path).lower().endswith(".gz") else open
    rows, section = set(), None
    with opener(path, "rt", errors="replace") as handle:
        for line in handle:
            if not line.strip() or line.startswith("*"):
                continue
            if not line[0].isspace():
                section = line.split(maxsplit=1)[0].upper()
                if section == "ENDATA":
                    break
            elif section == "ROWS":
                parts = line.split()
                if len(parts) >= 2:
                    rows.add(parts[1])
            elif section in ("RHS", "RANGES"):
                parts = line.split()
                if len(parts) % 2 == 1 and parts[0] in rows:
                    return True
    return False


def read_highs_model(highs, path):
    """``highs.readModel`` for MPS files under any name, read right.

    HiGHS picks its reader from the file name (.mps, .lp, .ems, each optionally followed by
    .gz). Other MPS names -- Maros-Meszaros' .QPS, QPLIB's .qps.gz -- are read through a
    symlink named .mps or .mps.gz in a temporary directory. A file whose RHS or RANGES set
    name is also a row name (mps_set_name_clash) is read with HiGHS' fixed-format parser,
    and with the free-format one only if that fails. Returns the HiGHS status.
    """
    import tempfile

    import highspy

    path = Path(path)
    lower = path.name.lower()
    compressed = lower.endswith(".gz")
    stem = lower[:-3] if compressed else lower

    def read(target):
        is_mps = not stem.endswith((".lp", ".ems"))
        if is_mps and mps_set_name_clash(path):
            highs.setOptionValue("mps_parser_type_free", False)
            status = highs.readModel(str(target))
            highs.setOptionValue("mps_parser_type_free", True)
            if status != highspy.HighsStatus.kError:
                return status
        return highs.readModel(str(target))

    if stem.endswith((".mps", ".lp", ".ems")):
        return read(path)
    with tempfile.TemporaryDirectory(prefix="prefos-harness-") as directory:
        link = Path(directory) / ("model.mps.gz" if compressed else "model.mps")
        link.symlink_to(path.resolve())
        return read(link)


def load_mps(path, name=None):
    """Read an MPS file (.mps, .qps, .QPS, optionally .gz) with HiGHS into a minimization
    Model.

    A maximization model is negated (see the module docstring); integrality markers are
    dropped; a quadratic objective (QUADOBJ/QMATRIX) becomes ``Q``.
    """
    import highspy

    path = Path(path)
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    status = read_highs_model(highs, path)
    if status == highspy.HighsStatus.kError:
        raise RuntimeError(f"HiGHS could not read {path}")
    highs_model = highs.getModel()
    lp = highs_model.lp_
    m, n = int(lp.num_row_), int(lp.num_col_)
    matrix = lp.a_matrix_
    start = np.asarray(matrix.start_, dtype=np.int64)
    index = np.asarray(matrix.index_, dtype=np.int32)
    value = np.asarray(matrix.value_, dtype=np.float64)
    if matrix.format_ == highspy.MatrixFormat.kColwise:
        A = sp.csc_matrix((value, index, start), shape=(m, n)).tocsr()
    else:
        A = sp.csr_matrix((value, index, start), shape=(m, n))

    sign = -1.0 if lp.sense_ == highspy.ObjSense.kMaximize else 1.0
    Q = None
    hessian = highs_model.hessian_
    if hessian.dim_ > 0 and len(hessian.value_) > 0:
        stored = sp.csc_matrix(
            (
                np.asarray(hessian.value_, dtype=np.float64),
                np.asarray(hessian.index_, dtype=np.int32),
                np.asarray(hessian.start_, dtype=np.int64),
            ),
            shape=(n, n),
        )
        if hessian.format_ == highspy.HessianFormat.kTriangular:
            stored = stored + stored.T - sp.diags(stored.diagonal())
        Q = sign * stored
    n_integer = sum(1 for kind in lp.integrality_ if kind != highspy.HighsVarType.kContinuous)
    return Model(
        A=A,
        row_lower=lp.row_lower_,
        row_upper=lp.row_upper_,
        col_lower=lp.col_lower_,
        col_upper=lp.col_upper_,
        c=sign * np.asarray(lp.col_cost_, dtype=np.float64),
        c0=sign * float(lp.offset_),
        Q=Q,
        name=name or model_name(path),
        source=str(path),
        objective_sign=sign,
        n_integer=n_integer,
    )


def to_highs_model(model, maximize=False):
    """A highspy.HighsModel of an LP or QP Model.

    With ``maximize=True`` the same problem is posed as maximizing -f (objective, offset
    and Hessian negated); solve.py uses this to check HiGHS' dual signs in both senses.
    """
    import highspy

    if model.cones or model.G is not None:
        raise ValueError("HiGHS takes LPs and QPs only; this model has cones")
    sign = -1.0 if maximize else 1.0
    lp = highspy.HighsLp()
    lp.num_col_ = model.n
    lp.num_row_ = model.m
    lp.col_cost_ = sign * model.c
    lp.offset_ = sign * model.c0
    lp.col_lower_ = model.col_lower
    lp.col_upper_ = model.col_upper
    lp.row_lower_ = model.row_lower
    lp.row_upper_ = model.row_upper
    csc = model.A.tocsc()
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = csc.indptr.astype(np.int32)
    lp.a_matrix_.index_ = csc.indices.astype(np.int32)
    lp.a_matrix_.value_ = csc.data
    lp.a_matrix_.num_col_ = model.n
    lp.a_matrix_.num_row_ = model.m
    lp.sense_ = highspy.ObjSense.kMaximize if maximize else highspy.ObjSense.kMinimize
    highs_model = highspy.HighsModel()
    highs_model.lp_ = lp
    hessian = model.hessian()
    if hessian is not None and hessian.nnz:
        lower = sp.tril(sign * hessian).tocsc()
        lower.sort_indices()
        highs_model.hessian_.dim_ = model.n
        highs_model.hessian_.format_ = highspy.HessianFormat.kTriangular
        highs_model.hessian_.start_ = lower.indptr.astype(np.int32)
        highs_model.hessian_.index_ = lower.indices.astype(np.int32)
        highs_model.hessian_.value_ = lower.data
    return highs_model


def write_mps(model, path, maximize=False):
    """Write an LP or QP Model as MPS through HiGHS (``maximize`` as in to_highs_model)."""
    import highspy

    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    if highs.passModel(to_highs_model(model, maximize)) == highspy.HighsStatus.kError:
        raise RuntimeError("HiGHS rejected the model")
    if highs.writeModel(str(path)) == highspy.HighsStatus.kError:
        raise RuntimeError(f"HiGHS could not write {path}")


def read_model_list(path):
    """Paths in a corpus list: one per line; blank lines and '#' comments are skipped.
    Relative paths are taken relative to the list file."""
    path = Path(path)
    out = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            entry = Path(line)
            out.append(entry if entry.is_absolute() else (path.parent / entry))
    return out


def read_optima(path):
    """Known optimal objectives, ``{model name: value}``, from a file of ``NAME VALUE``
    lines; blank lines and '#' comments are skipped. Names are as model_name gives them
    for the model files, values in the source's own sense (a maximum for a maximization).
    A malformed line or a name given twice raises ValueError."""
    optima = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        try:
            if len(fields) != 2:
                raise ValueError
            value = float(fields[1])
        except ValueError:
            raise ValueError(f"{path}:{number}: expected NAME VALUE, not {line.strip()!r}")
        if not math.isfinite(value):
            raise ValueError(f"{path}:{number}: the optimum of {fields[0]} is not finite")
        if fields[0] in optima:
            raise ValueError(f"{path}:{number}: {fields[0]} is given twice")
        optima[fields[0]] = value
    return optima


# ---- seeded generators with a planted KKT point -------------------------------------

VALUES = np.array([-4, -3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4], dtype=np.float64)


def _halves(rng, low, high, size=None):
    return 0.5 * rng.integers(int(2 * low), int(2 * high) + 1, size=size)


def _quarters(rng, low, high, size=None):
    return 0.25 * rng.integers(int(4 * low), int(4 * high) + 1, size=size)


def _random_rows(rng, m, n, density):
    rows = []
    for _ in range(m):
        length = min(n, 1 + rng.binomial(max(n - 1, 0), density))
        cols = np.sort(rng.choice(n, size=length, replace=False))
        rows.append((cols, rng.choice(VALUES, size=length)))
    return rows


def _rows_to_csr(rows, n):
    indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    for i, (cols, _) in enumerate(rows):
        indptr[i + 1] = indptr[i] + len(cols)
    indices = np.concatenate([cols for cols, _ in rows]) if rows else np.zeros(0)
    data = np.concatenate([vals for _, vals in rows]) if rows else np.zeros(0)
    return canonical_csr(sp.csr_matrix((data, indices.astype(np.int32), indptr), shape=(len(rows), n)))


def _structured_matrix(rng, m, n, density, structure):
    """A sparse matrix with, if ``structure``, patterns presolvers act on: singleton rows,
    doubleton rows (returned as forced equalities), an empty row, parallel rows, parallel
    columns, singleton columns and empty columns. Returns (A, forced_eq_rows, extra)."""
    rows = _random_rows(rng, m, n, density)
    forced_eq = []
    n_cols = n
    if structure:
        for _ in range(max(1, m // 10)):  # singleton rows
            rows.append((rng.choice(n, size=1), rng.choice(VALUES, size=1)))
        for _ in range(max(1, m // 10)):  # doubleton equalities
            forced_eq.append(len(rows))
            rows.append((np.sort(rng.choice(n, size=2, replace=False)), rng.choice(VALUES, size=2)))
        for _ in range(max(1, m // 15)):  # parallel rows
            cols, vals = rows[int(rng.integers(0, m))]
            rows.append((cols.copy(), vals * rng.choice([2.0, -1.0, 0.5])))
        rows.append((np.zeros(0, dtype=np.int64), np.zeros(0)))  # empty row
    A = _rows_to_csr(rows, n).tocsc()
    singleton_cols = []
    if structure:
        blocks = [A]
        for _ in range(max(1, n // 15)):  # parallel columns
            j = int(rng.integers(0, n))
            blocks.append(A[:, j] * rng.choice([2.0, -1.0]))
        for _ in range(max(1, n // 15)):  # singleton columns
            column = sp.csc_matrix(
                ([rng.choice(VALUES)], ([int(rng.integers(0, A.shape[0]))], [0])),
                shape=(A.shape[0], 1),
            )
            singleton_cols.append(n_cols + len(blocks) - 1)
            blocks.append(column)
        blocks.append(sp.csc_matrix((A.shape[0], 1)))  # empty column
        A = sp.hstack(blocks, format="csc")
    return canonical_csr(A), forced_eq, singleton_cols


def _column_statuses(rng, n, free_cols=()):
    """Bounds, a planted x0 and the normal z0 for each column."""
    kinds = rng.choice(5, size=n, p=[0.35, 0.15, 0.25, 0.1, 0.15])
    kinds[list(free_cols)] = 4
    x0 = _halves(rng, -4, 4, n)
    lower = np.full(n, -np.inf)
    upper = np.full(n, np.inf)
    z0 = np.zeros(n)
    for j, kind in enumerate(kinds):
        gap_low, gap_up = 0.5 * rng.integers(1, 9, size=2)
        if kind == 0:  # at its lower bound
            lower[j] = x0[j]
            upper[j] = x0[j] + gap_up if rng.random() < 0.5 else np.inf
            z0[j] = -_quarters(rng, 0, 3)
        elif kind == 1:  # at its upper bound
            upper[j] = x0[j]
            lower[j] = x0[j] - gap_low if rng.random() < 0.5 else -np.inf
            z0[j] = _quarters(rng, 0, 3)
        elif kind == 2:  # strictly inside
            lower[j] = x0[j] - gap_low if rng.random() < 0.7 else -np.inf
            upper[j] = x0[j] + gap_up if rng.random() < 0.7 else np.inf
        elif kind == 3:  # fixed
            lower[j] = upper[j] = x0[j]
            z0[j] = _quarters(rng, -3, 3)
        # kind 4: free
    return lower, upper, x0, z0


def _row_statuses(rng, activity, forced_eq=()):
    m = activity.shape[0]
    kinds = rng.choice(5, size=m, p=[0.25, 0.3, 0.2, 0.2, 0.05])
    kinds[list(forced_eq)] = 0
    lower = np.full(m, -np.inf)
    upper = np.full(m, np.inf)
    y0 = np.zeros(m)
    for i, kind in enumerate(kinds):
        r = activity[i]
        gap_low, gap_up = 0.5 * rng.integers(1, 11, size=2)
        if kind == 0:  # equality
            lower[i] = upper[i] = r
            y0[i] = _quarters(rng, -3, 3)
        elif kind == 1:  # active at its lower side
            lower[i] = r
            upper[i] = r + gap_up if rng.random() < 0.4 else np.inf
            y0[i] = -_quarters(rng, 0, 3)
        elif kind == 2:  # active at its upper side
            upper[i] = r
            lower[i] = r - gap_low if rng.random() < 0.4 else -np.inf
            y0[i] = _quarters(rng, 0, 3)
        elif kind == 3:  # inactive
            lower[i] = r - gap_low if rng.random() < 0.7 else -np.inf
            upper[i] = r + gap_up if rng.random() < 0.7 else np.inf
        # kind 4: free row
    return lower, upper, y0


def _quadratic(rng, n, form):
    rank = max(1, n // 3)
    F = sp.random(rank, n, density=min(1.0, 3.0 / max(n, 1) + 0.1), random_state=rng,
                  data_rvs=lambda size: rng.choice([-2.0, -1.0, 1.0, 2.0], size=size), format="csr")
    if form == "Q":
        return canonical_csr(F.T @ F), None, None
    if form == "R":
        return None, canonical_csr(F), _halves(rng, 0.5, 2, F.shape[0])
    raise ValueError("quadratic must be None, 'Q' or 'R'")


def _make_infeasible(rng, A, lower, upper, col_lower, col_upper):
    """Append a row that contradicts the others: a shifted copy of an equality row, or
    a row whose side lies beyond the activity range of its bounded columns."""
    A = A.tocsr()
    equalities = np.flatnonzero((lower == upper) & (np.diff(A.indptr) > 0))
    boxed = np.flatnonzero(np.isfinite(col_lower) & np.isfinite(col_upper))
    if len(boxed) >= 2 and (len(equalities) == 0 or rng.random() < 0.5):
        cols = np.sort(rng.choice(boxed, size=min(3, len(boxed)), replace=False))
        vals = rng.choice([1.0, 2.0, -1.0], size=len(cols))
        max_activity = np.sum(np.where(vals > 0, vals * col_upper[cols], vals * col_lower[cols]))
        row = sp.csr_matrix((vals, (np.zeros(len(cols), dtype=int), cols)), shape=(1, A.shape[1]))
        side_low, side_up = max_activity + 1.0, np.inf
    else:
        i = int(rng.choice(equalities))
        row = A[i]
        side_low = side_up = lower[i] + 1.0
    return (sp.vstack([A, row], format="csr"), np.append(lower, side_low), np.append(upper, side_up))


def planted_lp(seed, m=30, n=40, density=0.12, *, structure=True, kind="optimal", quadratic=None):
    """A seeded random LP (or QP, ``quadratic`` = 'Q' or 'R') with known status.

    ``kind='optimal'`` plants a KKT point: x0 with column and row statuses (at a bound,
    inside, fixed, free; equality, active side, inactive, free row), normals y0 and z0 of
    matching signs, and c = -(H x0 + A'y0 + z0). The planted objective is therefore the
    optimal value. ``kind='infeasible'`` appends a contradicting row; ``kind='unbounded'``
    appends an empty column with negative cost and no upper bound. ``structure`` adds
    patterns presolvers reduce (singleton and doubleton rows, parallel rows and columns,
    singleton and empty columns, an empty row).
    """
    if kind not in ("optimal", "infeasible", "unbounded"):
        raise ValueError(f"unknown kind {kind!r}")
    rng = np.random.default_rng(seed)
    A, forced_eq, singleton_cols = _structured_matrix(rng, m, n, density, structure)
    n_total = A.shape[1]
    free_singletons = [j for j in singleton_cols if rng.random() < 0.5]
    col_lower, col_upper, x0, z0 = _column_statuses(rng, n_total, free_singletons)
    activity = A @ x0
    row_lower, row_upper, y0 = _row_statuses(rng, activity, forced_eq)
    Q = R = D = None
    if quadratic is not None:
        Q, R, D = _quadratic(rng, n_total, quadratic)
    hx = np.zeros(n_total)
    if Q is not None:
        hx += Q @ x0
    if R is not None:
        hx += R.T @ (D * (R @ x0))
    c = -(hx + A.T @ y0 + z0)
    c0 = float(_quarters(rng, -2, 2))
    family = "lp" if quadratic is None else f"qp{quadratic}"
    model = Model(A=A, row_lower=row_lower, row_upper=row_upper, col_lower=col_lower,
                  col_upper=col_upper, c=c, c0=c0, Q=Q, R=R, D=D,
                  name=f"planted-{family}-{kind}-{seed}", source="generated")
    if kind == "optimal":
        model.planted = {"status": "optimal", "x": x0, "y": y0, "z": z0,
                         "objective": model.objective(x0)}
    elif kind == "infeasible":
        A2, lower2, upper2 = _make_infeasible(rng, A, row_lower, row_upper, col_lower, col_upper)
        model = model.replace(A=A2, row_lower=lower2, row_upper=upper2,
                              planted={"status": "infeasible"})
    else:
        A2 = sp.hstack([A, sp.csr_matrix((A.shape[0], 1))], format="csr")
        if Q is not None:
            Q = sp.block_diag([Q, sp.csr_matrix((1, 1))], format="csr")
        if R is not None:
            R = sp.hstack([R, sp.csr_matrix((R.shape[0], 1))], format="csr")
        model = model.replace(A=A2, col_lower=np.append(col_lower, 0.0),
                              col_upper=np.append(col_upper, np.inf), c=np.append(c, -1.0),
                              Q=Q, R=R, planted={"status": "unbounded"})
    return model


def planted_qp(seed, m=30, n=40, density=0.12, *, structure=True, kind="optimal", form="Q"):
    """planted_lp with a convex quadratic objective: H = F'F as ``Q`` (form 'Q') or as
    ``R = F`` with positive weights ``D`` (form 'R')."""
    return planted_lp(seed, m, n, density, structure=structure, kind=kind, quadratic=form)


# Integer vectors with integer Euclidean norms, for exact second-order cone boundaries.
_PYTHAGOREAN = {
    1: [((1,), 1), ((2,), 2)],
    2: [((3, 4), 5), ((6, 8), 10), ((5, 12), 13)],
    3: [((1, 2, 2), 3), ((2, 3, 6), 7), ((1, 4, 8), 9), ((4, 4, 7), 9)],
}


def _soc_boundary(rng, dim):
    """(t, xbar) with t = ||xbar|| exactly."""
    tail = dim - 1
    base_dim = min(tail, 3)
    vector, norm = _PYTHAGOREAN[base_dim][int(rng.integers(0, len(_PYTHAGOREAN[base_dim])))]
    xbar = np.zeros(tail)
    xbar[:base_dim] = vector
    xbar = rng.permutation(xbar) * rng.choice([-1.0, 1.0], size=tail)
    scale = rng.choice([0.5, 1.0])
    return np.concatenate([[norm * scale], xbar * scale])


def planted_conic(seed, m=10, n_box=8, soc=(4, 4, 3), rsoc=(3,), density=0.3):
    """A seeded LP with second-order and rotated second-order direct cones and a planted
    KKT point (status 'optimal').

    Each cone block's x0 is interior, on the boundary (with a complementary dual on the
    boundary of the dual cone) or zero (with a dual in the dual cone), so -z0 restricted to
    a cone lies in its dual cone and x0'z0 = 0 per block. Cone columns have bounds
    (-inf, inf) as the PreFOS 2 header requires.
    """
    rng = np.random.default_rng(seed)
    blocks = [("SOC", d) for d in soc] + [("RSOC", d) for d in rsoc]
    n_cone = sum(d for _, d in blocks)
    n = n_box + n_cone
    box_lower, box_upper, x_box, z_box = _column_statuses(rng, n_box)
    x0 = np.concatenate([x_box, np.zeros(n_cone)])
    z0 = np.concatenate([z_box, np.zeros(n_cone)])
    cones = []
    start = n_box
    for position, (cone_type, dim) in enumerate(blocks):
        index = np.arange(start, start + dim)
        mode = ("boundary", "interior", "zero")[position % 3]
        if cone_type == "SOC":
            if mode == "boundary":
                point = _soc_boundary(rng, dim)
                dual = rng.choice([0.25, 0.5, 1.0]) * np.concatenate([[point[0]], -point[1:]])
            elif mode == "interior":
                tail = _halves(rng, -2, 2, dim - 1)
                point = np.concatenate([[math.ceil(np.linalg.norm(tail)) + 1.0], tail])
                dual = np.zeros(dim)
            else:
                point = np.zeros(dim)
                dual = _soc_boundary(rng, dim)
        else:  # RSOC (u, v, xbar): ||xbar||^2 <= 2uv
            tail = rng.choice([-1.0, 1.0], size=dim - 2)
            norm2 = float(tail @ tail)
            if mode == "boundary":
                u = 1.0
                point = np.concatenate([[u, norm2 / (2 * u)], tail])
                dual = 0.5 * np.concatenate([[point[1], point[0]], -tail])
            elif mode == "interior":
                point = np.concatenate([[1.0, norm2 + 1.0], tail])
                dual = np.zeros(dim)
            else:
                point = np.zeros(dim)
                dual = np.concatenate([[1.0, norm2 / 2.0], tail])
        x0[index] = point
        z0[index] = -dual
        cones.append(Cone(cone_type, dim, index=index))
        start += dim
    rows = _random_rows(rng, m, n, density)
    A = _rows_to_csr(rows, n)
    activity = A @ x0
    row_lower, row_upper, y0 = _row_statuses(rng, activity)
    c = -(A.T @ y0 + z0)
    col_lower = np.concatenate([box_lower, np.full(n_cone, -np.inf)])
    col_upper = np.concatenate([box_upper, np.full(n_cone, np.inf)])
    model = Model(A=A, row_lower=row_lower, row_upper=row_upper, col_lower=col_lower,
                  col_upper=col_upper, c=c, c0=float(_quarters(rng, -2, 2)), cones=cones,
                  name=f"planted-conic-{seed}", source="generated")
    model.planted = {"status": "optimal", "x": x0, "y": y0, "z": z0,
                     "objective": model.objective(x0)}
    return model


def tiny_lp():
    """A hand-checkable LP with a singleton row, a doubleton equality, a fixed column and
    two parallel rows.

        minimize    x0 + 2 x1 + 3 x2 - x3
        subject to  x0 + x1 + x2 >= 2          (row 0)
                    2x0 + 2x1 + 2x2 >= 3       (row 1, parallel to row 0, redundant)
                    x1 - x3 = 0                (row 2, doubleton equality)
                    x3 <= 1.5                  (row 3, singleton row)
                    0 <= x0 <= 1, x1 >= 0, x2 >= 0, x3 free, x4 = 2 (fixed, cost 1)

    Optimal value 4, attained for example at x = (1, 1, 0, 1, 2) with the normals
    y = (-1, 0, -1, 0) and z = (0, 0, -2, 0, -1) (x0 may move in [0.5, 1]).
    """
    A = sp.csr_matrix(np.array([
        [1.0, 1.0, 1.0, 0.0, 0.0],
        [2.0, 2.0, 2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
    ]))
    inf = np.inf
    model = Model(
        A=A,
        row_lower=[2.0, 3.0, 0.0, -inf],
        row_upper=[inf, inf, 0.0, 1.5],
        col_lower=[0.0, 0.0, 0.0, -inf, 2.0],
        col_upper=[1.0, inf, inf, inf, 2.0],
        c=[1.0, 2.0, 3.0, -1.0, 1.0],
        name="tiny-lp",
        source="generated",
    )
    model.planted = {
        "status": "optimal",
        "objective": 4.0,
        "x": np.array([1.0, 1.0, 0.0, 1.0, 2.0]),
        "y": np.array([-1.0, 0.0, -1.0, 0.0]),
        "z": np.array([0.0, 0.0, -2.0, 0.0, -1.0]),
    }
    return model
