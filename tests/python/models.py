# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Problem data for the PreFOS 2 harness: model readers and seeded generators.

Readers (load_model picks one by the file name): MPS through HiGHS (.mps, .qps, .QPS,
optionally .gz), CBF (.cbf, .cbf.gz; read_cbf), SDPA sparse (.dat-s; read_sdpa) and
ChainSDP's SOS models (.npz; read_sos_npz). A model the PreFOS 2 form cannot hold raises
Unsupported with the reason.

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
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

INFINITE_BOUND = 1e20
CONE_TYPES = ("NONNEGATIVE", "SOC", "RSOC", "PSD", "EXP", "POW")
SQRT2 = math.sqrt(2.0)


class Unsupported(ValueError):
    """A model outside the PreFOS 2 form (integer variables, a cone PreFOS 2 has no type
    for, ...); the message says why. Corpus runs record such a model as skipped."""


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
    meta: dict = field(default_factory=dict)  # reader notes (format, conversions)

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
    def nnz_g(self):
        return int(self.G.nnz) if self.G is not None else 0

    @property
    def is_lp(self):
        return self.Q is None and self.R is None and not self.cones and self.G is None

    @property
    def is_qp(self):
        return not self.is_lp and not self.cones and self.G is None

    @property
    def is_conic(self):
        return bool(self.cones) or self.G is not None

    def cone_sizes(self):
        """What faces and PSD splitting shrink, which nnz does not show:

        cone_dim          total dimension of the direct cones other than the nonnegative
                          orthant (a PSD cone of order 1 counts as nonnegative)
        affine_dim        total dimension of the affine cones (the rows of G)
        psd_order_sum     sum of the orders of the PSD cones of order >= 2, direct and affine
        psd_order_sq_sum  sum of their squared orders
        """
        def nonnegative(cone):
            return cone.type == "NONNEGATIVE" or (cone.type == "PSD" and cone.order <= 1)

        orders = [cone.order for cone in self.cones + self.affine
                  if cone.type == "PSD" and cone.order >= 2]
        return {"cone_dim": int(sum(cone.dim for cone in self.cones if not nonnegative(cone))),
                "affine_dim": int(sum(cone.dim for cone in self.affine)),
                "psd_order_sum": int(sum(orders)),
                "psd_order_sq_sum": int(sum(order * order for order in orders))}

    def size(self, conic=None):
        """rows, cols, nnz (of A), nnz_q (upper triangle of Q) and nnz_total = nnz + nnz_q +
        nnz(G), the measure reduced sizes are ranked by. For a conic model (``conic``
        None: is_conic; give the original's for a reduced model) also nnz_g and
        cone_sizes(); LP and QP sizes keep the M2 keys."""
        nnz, nnz_q, nnz_g = int(self.nnz), self.nnz_q, self.nnz_g
        out = {"rows": int(self.m), "cols": int(self.n), "nnz": nnz, "nnz_q": nnz_q,
               "nnz_total": nnz + nnz_q + nnz_g}
        if self.is_conic if conic is None else conic:
            out["nnz_g"] = nnz_g
            out.update(self.cone_sizes())
        return out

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
    for suffix in (".gz", ".bz2", ".mps", ".MPS", ".qps", ".QPS", ".lp", ".cbf", ".CBF",
                   ".dat-s", ".npz"):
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


def data_path(path):
    """A model path as this machine holds it. The corpus lists name the files where they
    live on Quest; with PREFOS_DATA_ROOT set, an absolute path that does not exist here is
    taken under that root when the copy is there (/projects/p53143/... as
    $PREFOS_DATA_ROOT/projects/p53143/...), and left as it is otherwise."""
    path = Path(path)
    root = os.environ.get("PREFOS_DATA_ROOT")
    if root and path.is_absolute() and not path.exists():
        copy = Path(root) / path.relative_to(path.anchor)
        if copy.exists():
            return copy
    return path


def read_model_list(path):
    """Paths in a corpus list: one per line; blank lines and '#' comments are skipped.
    Relative paths are taken relative to the list file, absolute ones through data_path."""
    path = Path(path)
    out = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            entry = Path(line)
            out.append(data_path(entry) if entry.is_absolute() else (path.parent / entry))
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


# ---- conic readers: CBF, SDPA, ChainSDP SOS ---------------------------------------------


def svec_index(i, j):
    """Position of the symmetric entry (i, j) (0-based, either triangle) in the row-major
    lower-triangle svec of include/PreFOS/PreFOS.h: (0,0), (1,0), (1,1), (2,0), ..."""
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    high, low = np.maximum(i, j), np.minimum(i, j)
    return high * (high + 1) // 2 + low


def svec_scale(i, j):
    """The svec coefficient of a symmetric coefficient matrix entry given once for (i, j)
    and (j, i): <F, X> = sum_ii F_ii X_ii + 2 sum_{i>j} F_ij X_ij = svec(F)'svec(X) with
    svec(X)_ij = sqrt(2) X_ij, so an off-diagonal entry becomes sqrt(2) F_ij."""
    return np.where(np.asarray(i) == np.asarray(j), 1.0, SQRT2)


# Linear maps M with x in K* exactly when M x in K, in the PreFOS 2 coordinates
# (src/verify/cones.c): the exponential cone's dual (u, v, w) -> (u - v, -u, w), the power
# cone's dual (u, v, w) -> (u / alpha, v / (1 - alpha), w).
def dual_cone_map(cone_type, alpha=0.0):
    if cone_type == "EXP":
        return np.array([[1.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    if cone_type == "POW":
        return np.diag([1.0 / alpha, 1.0 / (1.0 - alpha), 1.0])
    raise ValueError(f"{cone_type} is self-dual")


def _open_text(path):
    import gzip

    return gzip.open(path, "rt") if str(path).lower().endswith(".gz") else open(path)


_CBF_TABLES = {"OBJFCOORD": 4, "OBJACOORD": 2, "FCOORD": 5, "ACOORD": 3, "BCOORD": 2,
               "HCOORD": 5, "DCOORD": 4}
_CBF_SCALAR = ("F", "L+", "L-", "L=", "Q", "QR", "EXP", "EXP*")


def _cbf_table(lines, width, keyword):
    count = int(next(lines))
    records = [next(lines) for _ in range(count)]
    values = np.array(" ".join(records).split(), dtype=np.float64) if count else np.zeros(0)
    if values.size != count * width:
        raise ValueError(f"CBF {keyword}: {count} records of {width} fields expected")
    return values.reshape(count, width)


def _cbf_domain(domain, dim, powcones, dualpowcones, where):
    """(kind, alpha) of a CBF cone domain; kind is the domain or POW / POW*."""
    if domain in _CBF_SCALAR:
        if domain.startswith("EXP") and dim != 3:
            raise ValueError(f"{where}: an exponential cone of dimension {dim}")
        if domain == "QR" and dim < 2:
            raise ValueError(f"{where}: a rotated quadratic cone of dimension {dim}")
        return domain, 0.0
    if domain.startswith("@") and ":" in domain:
        reference, family = domain[1:].split(":", 1)
        table = {"POW": powcones, "POW*": dualpowcones}.get(family)
        if table is None:
            raise Unsupported(f"{where}: CBF domain {domain!r}")
        params = table[int(reference)]
        if dim != 3 or len(params) != 2:
            raise Unsupported(f"{where}: {family} cone of dimension {dim} with {len(params)} "
                              "parameters (PreFOS 2 has three-dimensional power cones only)")
        return family, float(params[0] / (params[0] + params[1]))
    raise Unsupported(f"{where}: CBF domain {domain!r} has no PreFOS 2 cone type")


def _cbf_cone_rows(kind, alpha, members):
    """(type, source coordinates, M) of a CBF cone domain in PreFOS 2 coordinates: the
    PreFOS 2 cone type, the source coordinates in its order (EXP reversed: CBF's (t, s, r)
    with t >= s exp(r/s) is PreFOS 2's (x, y, z) = (r, s, t)), and the map that takes a
    dual cone into its primal (None for the primal cones)."""
    base = {"Q": "SOC", "QR": "RSOC", "EXP": "EXP", "EXP*": "EXP", "POW": "POW",
            "POW*": "POW"}[kind]
    order = members[::-1] if base == "EXP" else members
    return base, order, (dual_cone_map(base, alpha) if kind.endswith("*") else None)


def _map_entries(dual_map, dim):
    """(rows, source positions, values) of the map of a cone block: the identity, or M."""
    if dual_map is None:
        identity = np.arange(dim)
        return identity, identity, np.ones(dim)
    rows, cols = np.nonzero(dual_map)
    return rows, cols, dual_map[rows, cols]


def read_cbf(path, name=None):
    """Read a continuous CBF file (Conic Benchmark Format, versions 1 to 3) into a Model.

    Variables: the scalar variables, then each PSD variable's svec (an order-1 PSD
    variable is one column with lower bound 0). Variable domains: F free, L+ / L- / L=
    bounds, Q (SOC), QR (RSOC), EXP and three-dimensional POW (two parameters) direct cones
    (Q of dimension 1 and QR of dimension 2 become lower bounds 0); EXP* and POW* become
    affine cones of the primal type through dual_cone_map.

    Constraints g = A x + F(X) + b (ACOORD, FCOORD, BCOORD): F rows are dropped; L+, L-,
    L= become rows of A with sides -b (as do Q of dimension 1 and QR of dimension 2); Q,
    QR, EXP, POW become affine cones G x + h in K with G and h the rows of A and b (EXP*
    and POW* through dual_cone_map). PSDCON i is the affine PSD cone of
    sum_j x_j H_ij + D_i (HCOORD, DCOORD); one of order 1 becomes a row >= 0.

    PSD coefficients (FCOORD, OBJFCOORD, HCOORD, DCOORD) are entries of symmetric
    matrices given once per pair (i, j) and (j, i): sqrt(2) times the entry off the
    diagonal in svec coordinates (svec_scale). A maximization is stored negated.
    Raises Unsupported for integer variables, hotstart CHANGE blocks, power cones other
    than three-dimensional ones with two parameters, and unknown domains or keywords.
    """
    path = Path(path)
    version = sense = None
    n_var = n_con = 0
    var_stacks, con_stacks, psd_var, psd_con = [], [], [], []
    powcones, dualpowcones = [], []
    tables, objective_offset = {}, 0.0
    with _open_text(path) as handle:
        lines = (line.split("#", 1)[0].strip() for line in handle)
        lines = (line for line in lines if line)
        try:
            for keyword in lines:
                if keyword == "VER":
                    version = int(next(lines))
                elif keyword == "OBJSENSE":
                    sense = next(lines).upper()
                elif keyword in ("POWCONES", "POW*CONES"):
                    count = int(next(lines).split()[0])
                    params = []
                    for _ in range(count):
                        length = int(next(lines))
                        params.append(np.array([float(next(lines)) for _ in range(length)]))
                    if keyword == "POWCONES":
                        powcones = params
                    else:
                        dualpowcones = params
                elif keyword in ("VAR", "CON"):
                    total, count = map(int, next(lines).split())
                    stacks = [next(lines).split() for _ in range(count)]
                    stacks = [(domain, int(dim)) for domain, dim in stacks]
                    if sum(dim for _, dim in stacks) != total:
                        raise ValueError(f"CBF {keyword}: stack dimensions do not add up")
                    if keyword == "VAR":
                        n_var, var_stacks = total, stacks
                    else:
                        n_con, con_stacks = total, stacks
                elif keyword == "INT":
                    count = int(next(lines))
                    if count:
                        raise Unsupported(f"{count} integer variables (continuous models only)")
                elif keyword in ("PSDVAR", "PSDCON"):
                    orders = [int(next(lines)) for _ in range(int(next(lines)))]
                    if keyword == "PSDVAR":
                        psd_var = orders
                    else:
                        psd_con = orders
                elif keyword == "OBJBCOORD":
                    objective_offset = float(next(lines))
                elif keyword in _CBF_TABLES:
                    tables[keyword] = _cbf_table(lines, _CBF_TABLES[keyword], keyword)
                elif keyword == "CHANGE":
                    raise Unsupported("CBF hotstart sequence (CHANGE)")
                else:
                    raise Unsupported(f"unknown CBF keyword {keyword!r}")
        except StopIteration:
            raise ValueError(f"{path}: truncated CBF file") from None
    if version not in (1, 2, 3):
        raise Unsupported(f"CBF version {version}")
    if sense not in ("MIN", "MAX"):
        raise ValueError(f"{path}: OBJSENSE is missing or invalid")

    # columns
    psd_dims = [order * (order + 1) // 2 for order in psd_var]
    psd_offset = n_var + np.concatenate([[0], np.cumsum(psd_dims, dtype=np.int64)])
    n = int(psd_offset[-1])
    col_lower, col_upper = np.full(n, -np.inf), np.full(n, np.inf)
    cones, affine_parts = [], []  # affine_parts: (cone, rows of G as csr, h)
    meta = {"format": "cbf", "cbf_version": version, "dual_cones": 0, "free_rows": 0}
    start = 0
    for number, (domain, dim) in enumerate(var_stacks):
        kind, alpha = _cbf_domain(domain, dim, powcones, dualpowcones, f"variable stack {number}")
        members = np.arange(start, start + dim)
        start += dim
        if kind == "F":
            continue
        if kind in ("L+", "L=") or (kind, dim) in (("Q", 1), ("QR", 2)):
            col_lower[members] = 0.0
        if kind in ("L-", "L="):
            col_upper[members] = 0.0
        if kind in ("F", "L+", "L-", "L=") or (kind, dim) in (("Q", 1), ("QR", 2)):
            continue
        cone_type, order, dual_map = _cbf_cone_rows(kind, alpha, members)
        if dual_map is None:
            cones.append(Cone(cone_type, dim, index=order, alpha=alpha))
        else:
            rows, cols, values = _map_entries(dual_map, dim)
            G_part = sp.csr_matrix((values, (rows, order[cols])), shape=(dim, n))
            affine_parts.append((Cone(cone_type, dim, alpha=alpha), G_part, np.zeros(dim)))
            meta["dual_cones"] += 1
    for k, order in enumerate(psd_var):
        first = int(psd_offset[k])
        if order == 1:
            col_lower[first] = 0.0
        elif order >= 2:
            cones.append(Cone("PSD", psd_dims[k], index=np.arange(first, first + psd_dims[k]),
                              order=order))

    # scalar constraints g = A x + F(X) + b and the objective
    parts_r, parts_c, parts_v = [], [], []
    if "ACOORD" in tables:
        t = tables["ACOORD"]
        parts_r.append(t[:, 0]), parts_c.append(t[:, 1]), parts_v.append(t[:, 2])
    if "FCOORD" in tables:
        t = tables["FCOORD"]
        parts_r.append(t[:, 0])
        parts_c.append(psd_offset[t[:, 1].astype(np.int64)] + svec_index(t[:, 2], t[:, 3]))
        parts_v.append(t[:, 4] * svec_scale(t[:, 2], t[:, 3]))
    C = _coo_csr(parts_r, parts_c, parts_v, (n_con, n))
    b = np.zeros(n_con)
    if "BCOORD" in tables:
        np.add.at(b, tables["BCOORD"][:, 0].astype(np.int64), tables["BCOORD"][:, 1])
    c = np.zeros(n)
    if "OBJACOORD" in tables:
        np.add.at(c, tables["OBJACOORD"][:, 0].astype(np.int64), tables["OBJACOORD"][:, 1])
    if "OBJFCOORD" in tables:
        t = tables["OBJFCOORD"]
        np.add.at(c, psd_offset[t[:, 0].astype(np.int64)] + svec_index(t[:, 1], t[:, 2]),
                  t[:, 3] * svec_scale(t[:, 1], t[:, 2]))

    linear, lower, upper = [], [], []
    t_rows, t_cols, t_vals, constraint_cones = [], [], [], []
    start = n_transformed = 0
    for number, (domain, dim) in enumerate(con_stacks):
        kind, alpha = _cbf_domain(domain, dim, powcones, dualpowcones,
                                  f"constraint stack {number}")
        members = np.arange(start, start + dim)
        start += dim
        if kind == "F":
            meta["free_rows"] += dim
        elif kind in ("L+", "L-", "L=") or (kind, dim) in (("Q", 1), ("QR", 2)):
            linear.append(members)
            side = -b[members]
            lower.append(side if kind in ("L=", "L+", "Q", "QR") else np.full(dim, -np.inf))
            upper.append(side if kind in ("L=", "L-") else np.full(dim, np.inf))
        else:
            cone_type, order, dual_map = _cbf_cone_rows(kind, alpha, members)
            rows, cols, values = _map_entries(dual_map, dim)
            t_rows.append(n_transformed + rows), t_cols.append(order[cols]), t_vals.append(values)
            constraint_cones.append(Cone(cone_type, dim, alpha=alpha))
            n_transformed += dim
            meta["dual_cones"] += int(dual_map is not None)
    T = _coo_csr(t_rows, t_cols, t_vals, (n_transformed, n_con))

    # PSD constraints sum_j x_j H_ij + D_i
    con_dims = [order * (order + 1) // 2 for order in psd_con]
    con_offset = np.concatenate([[0], np.cumsum(con_dims, dtype=np.int64)])
    H_parts = ([], [], [])
    D = np.zeros(int(con_offset[-1]))
    if "HCOORD" in tables:
        t = tables["HCOORD"]
        H_parts[0].append(con_offset[t[:, 0].astype(np.int64)] + svec_index(t[:, 2], t[:, 3]))
        H_parts[1].append(t[:, 1]), H_parts[2].append(t[:, 4] * svec_scale(t[:, 2], t[:, 3]))
    if "DCOORD" in tables:
        t = tables["DCOORD"]
        np.add.at(D, con_offset[t[:, 0].astype(np.int64)] + svec_index(t[:, 1], t[:, 2]),
                  t[:, 3] * svec_scale(t[:, 1], t[:, 2]))
    H = _coo_csr(*H_parts, (int(con_offset[-1]), n))
    psd_rows, psd_cones, scalar_rows = [], [], []
    for k, order in enumerate(psd_con):
        rows = np.arange(con_offset[k], con_offset[k + 1])
        if order == 1:
            scalar_rows.append(rows)
        elif order >= 2:
            psd_rows.append(rows)
            psd_cones.append(Cone("PSD", con_dims[k], order=order))

    def take(matrix, chunks):
        index = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
        return matrix[index], index

    A_lin, lin_index = take(C, linear)
    A_psd1, psd1_index = take(H, scalar_rows)
    A = sp.vstack([A_lin, A_psd1], format="csr")
    row_lower = np.concatenate(lower + [-D[psd1_index]])
    row_upper = np.concatenate(upper + [np.full(len(psd1_index), np.inf)])
    G_blocks = [T @ C]
    h_blocks = [T @ b]
    G_psd, psd_index = take(H, psd_rows)
    G_blocks.append(G_psd), h_blocks.append(D[psd_index])
    affine = constraint_cones + psd_cones
    for cone, G_part, h_part in affine_parts:
        G_blocks.append(G_part), h_blocks.append(h_part), affine.append(cone)
    G = sp.vstack(G_blocks, format="csr") if affine else None
    h = np.concatenate(h_blocks) if affine else None
    sign = -1.0 if sense == "MAX" else 1.0
    return Model(A=A, row_lower=row_lower, row_upper=row_upper, col_lower=col_lower,
                 col_upper=col_upper, c=sign * c, c0=sign * objective_offset, cones=cones,
                 G=G, h=h, affine=affine, name=name or model_name(path), source=str(path),
                 objective_sign=sign, meta=meta)


def _coo_csr(rows, cols, values, shape):
    """CSR from lists of index and value arrays (duplicates summed)."""
    if rows:
        rows = np.concatenate(rows).astype(np.int64)
        cols = np.concatenate(cols).astype(np.int64)
        values = np.concatenate(values).astype(np.float64)
    else:
        rows = cols = np.zeros(0, dtype=np.int64)
        values = np.zeros(0)
    if len(rows) and (rows.min() < 0 or rows.max() >= shape[0] or cols.min() < 0
                      or cols.max() >= shape[1]):
        raise ValueError("coordinate outside the matrix")
    return canonical_csr(sp.coo_matrix((values, (rows, cols)), shape=shape))


def read_sdpa(path, name=None, form="primal"):
    """Read an SDPA sparse file (.dat-s). ``form='primal'``: the primal form of the PSD
    variable X,

        maximize <F0, X>  subject to  <Fi, X> = c_i (i = 1..m),  X psd (block diagonal)

    (SDPA's dual problem, the one SDPLIB's optimal values refer to and ChainSDP solves; it
    is stored as the minimization of -<F0, X>, objective_sign -1). Each block of X is a
    direct cone: a PSD cone on its svec for a positive size of 2 or more, a nonnegative
    cone for a negative size (a diagonal block: one column per diagonal entry) or size 1.

    ``form='lmi'``: SDPA's primal problem, a linear matrix inequality in m free columns,

        minimize c'x  subject to  sum_i x_i Fi - F0 psd,

    with each block an affine cone (PSD, or nonnegative for diagonal and order-1 blocks)
    whose rows are the svec of the block. Both forms have the same optimal value.
    Entries are given for one triangle (svec_scale applies); duplicates are summed.
    """
    path = Path(path)
    with _open_text(path) as handle:
        lines = handle.readlines()
    position = 0
    while position < len(lines) and (not lines[position].strip()
                                      or lines[position].lstrip()[0] in "\"*"):
        position += 1
    punctuation = str.maketrans({key: " " for key in ",(){}="})

    def first_int(line):
        return int(line.translate(punctuation).split()[0])

    m = first_int(lines[position])
    position += 1
    while not lines[position].strip():
        position += 1
    n_blocks = first_int(lines[position])
    tokens = "".join(lines[position + 1:]).translate(punctuation).split()
    sizes = np.array([int(token) for token in tokens[:n_blocks]], dtype=np.int64)
    numbers = np.array([float(token.replace("D", "e").replace("d", "e"))
                        for token in tokens[n_blocks:]])
    if np.any(sizes == 0) or len(numbers) < m or (len(numbers) - m) % 5:
        raise ValueError(f"{path}: malformed SDPA file")
    rhs = numbers[:m]
    entries = numbers[m:].reshape(-1, 5)
    dims = np.where(sizes > 0, sizes * (sizes + 1) // 2, -sizes)
    offsets = np.concatenate([[0], np.cumsum(dims)])
    n = int(offsets[-1])
    matrix = entries[:, 0].astype(np.int64)
    block = entries[:, 1].astype(np.int64) - 1
    i = entries[:, 2].astype(np.int64) - 1
    j = entries[:, 3].astype(np.int64) - 1
    if (np.any(matrix < 0) or np.any(matrix > m) or np.any(block < 0)
            or np.any(block >= n_blocks)):
        raise ValueError(f"{path}: entry outside the matrices or blocks")
    size = sizes[block]
    order = np.abs(size)
    if np.any(i < 0) or np.any(j < 0) or np.any(i >= order) or np.any(j >= order):
        raise ValueError(f"{path}: entry outside its block")
    diagonal = size < 0
    if np.any(diagonal & (i != j)):
        raise ValueError(f"{path}: off-diagonal entry in a diagonal block")
    col = offsets[block] + np.where(diagonal, i, svec_index(i, j))
    value = entries[:, 4] * np.where(diagonal, 1.0, svec_scale(i, j))
    if form == "lmi":
        return _sdpa_lmi(path, name, m, sizes, dims, rhs, matrix, col, value)
    if form != "primal":
        raise ValueError(f"form is 'primal' or 'lmi', not {form!r}")
    objective = matrix == 0
    c = np.zeros(n)
    np.add.at(c, col[objective], -value[objective])  # minimize -<F0, X>
    A = _coo_csr([matrix[~objective] - 1], [col[~objective]], [value[~objective]], (m, n))
    cones = []
    for k, block_size in enumerate(sizes):
        index = np.arange(offsets[k], offsets[k + 1])
        if block_size >= 2:
            cones.append(Cone("PSD", int(dims[k]), index=index, order=int(block_size)))
        else:
            cones.append(Cone("NONNEGATIVE", int(dims[k]), index=index))
    return Model(A=A, row_lower=rhs, row_upper=rhs, col_lower=np.full(n, -np.inf),
                 col_upper=np.full(n, np.inf), c=c, cones=cones, name=name or model_name(path),
                 source=str(path), objective_sign=-1.0,
                 meta={"format": "sdpa", "blocks": int(n_blocks)})


def _sdpa_lmi(path, name, m, sizes, dims, c, matrix, row, value):
    """SDPA's primal: min c'x s.t. sum_i x_i Fi - F0 in the block cones (see read_sdpa)."""
    n_rows = int(np.sum(dims))
    offset = matrix == 0
    G = _coo_csr([row[~offset]], [matrix[~offset] - 1], [value[~offset]], (n_rows, m))
    h = np.zeros(n_rows)
    np.add.at(h, row[offset], -value[offset])
    affine = [Cone("PSD", int(dim), order=int(size)) if size >= 2
              else Cone("NONNEGATIVE", int(dim)) for size, dim in zip(sizes, dims)]
    return Model(A=sp.csr_matrix((0, m)), row_lower=np.zeros(0), row_upper=np.zeros(0),
                 col_lower=np.full(m, -np.inf), col_upper=np.full(m, np.inf), c=c, G=G, h=h,
                 affine=affine, name=name or model_name(path), source=str(path),
                 meta={"format": "sdpa-lmi", "blocks": int(len(sizes))})


def read_sos_npz(path, name=None):
    """Read a ChainSDP SOS model (.npz) as ChainSDP's PreFOS route reads it
    (GIPM apps/prefos_presolve.c, read_model):

        maximize c'z  subject to  sum_k <A_rk, X_k> + (a z)_r = b_r,  X_k psd,  z free

    Arrays: ``A`` (entries x 5: row, block, i, j, value; an off-diagonal value stands for
    (i, j) and (j, i), so sqrt(2) times it in svec coordinates), ``a`` (row, column,
    value) for the free columns z, ``b``, ``c`` (the cost of z), ``tI_size`` (block
    orders), ``C`` (the PSD objective, which must be zero). Columns: z, then each block's
    svec; duplicates are summed. Blocks of order 1 form one nonnegative direct cone, the
    others PSD direct cones. The maximization is stored negated (objective_sign -1).
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if not all(key in data.files for key in ("A", "b", "tI_size")):
            raise ValueError(f"{path} is not an SOS model (A, b, tI_size)")
        A_table = np.asarray(data["A"], dtype=np.float64).reshape(-1, 5)
        a_table = (np.asarray(data["a"], dtype=np.float64).reshape(-1, 3) if "a" in data.files
                   else np.zeros((0, 3)))
        b = np.asarray(data["b"], dtype=np.float64).ravel()
        cost = (np.asarray(data["c"], dtype=np.float64).ravel() if "c" in data.files
                else np.zeros(0))
        if "C" in data.files and np.any(np.asarray(data["C"]) != 0):
            raise Unsupported("a nonzero PSD objective C (ChainSDP's PreFOS route takes C = 0)")
        raw_orders = data["tI_size"].ravel()
    orders = raw_orders.astype(np.int64)
    if not np.array_equal(orders, raw_orders) or np.any(orders < 1):
        raise ValueError(f"{path}: invalid PSD orders")
    if not (np.isfinite(A_table).all() and np.isfinite(a_table).all() and np.isfinite(b).all()
            and np.isfinite(cost).all()):
        raise ValueError(f"{path}: nonfinite data")
    for table, width in ((A_table, 4), (a_table, 2)):
        if not np.array_equal(table[:, :width], np.floor(table[:, :width])):
            raise ValueError(f"{path}: nonintegral coordinates")
    m, n_free = len(b), len(cost)
    dims = orders * (orders + 1) // 2
    offsets = n_free + np.concatenate([[0], np.cumsum(dims)])
    n = int(offsets[-1])
    row, block, i, j = (A_table[:, k].astype(np.int64) for k in range(4))
    if (np.any(block < 0) or np.any(block >= len(orders)) or np.any(i < 0) or np.any(j < 0)
            or np.any(i >= orders[np.clip(block, 0, len(orders) - 1)])
            or np.any(j >= orders[np.clip(block, 0, len(orders) - 1)])):
        raise ValueError(f"{path}: PSD coefficient outside its block")
    if np.any(a_table[:, 1] >= n_free):
        raise ValueError(f"{path}: free coefficient outside the free columns")
    A = _coo_csr([a_table[:, 0], row],
                 [a_table[:, 1], offsets[block] + svec_index(i, j)],
                 [a_table[:, 2], A_table[:, 4] * svec_scale(i, j)], (m, n))
    cones = []
    for k in np.flatnonzero(orders >= 2):
        cones.append(Cone("PSD", int(dims[k]), index=np.arange(offsets[k], offsets[k + 1]),
                          order=int(orders[k])))
    singles = offsets[:-1][orders == 1]
    if len(singles):
        cones.append(Cone("NONNEGATIVE", len(singles), index=singles))
    c = np.zeros(n)
    c[:n_free] = -cost  # maximize c'z
    return Model(A=A, row_lower=b, row_upper=b, col_lower=np.full(n, -np.inf),
                 col_upper=np.full(n, np.inf), c=c, cones=cones, name=name or model_name(path),
                 source=str(path), objective_sign=-1.0,
                 meta={"format": "sos-npz", "free_columns": int(n_free),
                       "psd_blocks": int(len(orders)), "order_one_blocks": int(len(singles))})


def load_model(path, name=None):
    """Read a model file by its name: .cbf (read_cbf), .dat-s (read_sdpa; .lmi.dat-s in
    the LMI form, named NAME.lmi), .npz (read_sos_npz), each optionally .gz (not .npz);
    anything else as MPS (load_mps)."""
    lower = str(path).lower()
    stem = lower[:-3] if lower.endswith(".gz") else lower
    if stem.endswith(".cbf"):
        return read_cbf(path, name)
    if stem.endswith(".dat-s"):
        return read_sdpa(path, name, form="lmi" if stem.endswith(".lmi.dat-s") else "primal")
    if stem.endswith(".npz"):
        return read_sos_npz(path, name)
    return load_mps(path, name)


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


def _append_block(model, A_new, row_lower, row_upper, col_lower, col_upper, c, G_new=None,
                  h=None, affine=(), cones=(), suffix=""):
    """``model`` with k new columns (bounds, costs), new rows over all columns (A_new is
    the full width), new affine rows over the new columns only (G_new, k columns) and new
    cones; direct cones of the new block give their index among the new columns."""
    n, k = model.n, len(c)
    A = sp.hstack([model.A, sp.csr_matrix((model.m, k))], format="csr")
    A = sp.vstack([A, sp.csr_matrix(A_new)], format="csr")
    G, hh, affine_all = model.G, model.h, list(model.affine)
    if G_new is not None:
        old = (sp.hstack([G, sp.csr_matrix((G.shape[0], k))], format="csr")
               if G is not None else sp.csr_matrix((0, n + k)))
        G = sp.vstack([old, sp.hstack([sp.csr_matrix((G_new.shape[0], n)),
                                       sp.csr_matrix(G_new)])], format="csr")
        hh = np.concatenate([model.h if model.h is not None else np.zeros(0), h])
        affine_all += list(affine)
    shifted = [Cone(cone.type, cone.dim, index=np.asarray(cone.index) + n, order=cone.order,
                    alpha=cone.alpha) for cone in cones]
    return model.replace(
        A=A, row_lower=np.append(model.row_lower, row_lower),
        row_upper=np.append(model.row_upper, row_upper),
        col_lower=np.append(model.col_lower, col_lower),
        col_upper=np.append(model.col_upper, col_upper), c=np.append(model.c, c),
        cones=list(model.cones) + shifted, G=G, h=hh, affine=affine_all,
        name=model.name + suffix)


CERTIFICATE_CONES = ("SOC", "RSOC", "PSD", "EXP", "POW", "SOC-direct")

# The appended block of planted_conic_certificate, columns (a, b, f, w), and t for the
# direct cone: rows of G per kind and cone as {column: coefficient} per row, the rows
# of A beyond the tie w - a = 0 as (coefficients, lower, upper), and f's value.
_SQRT2 = math.sqrt(2.0)
_INF = math.inf
_CERTIFICATE_BLOCKS = {
    ("infeasible", "SOC"): ([{2: 1}, {0: 1}, {1: 1}], "SOC", 0.0,
                            [({3: 1, 1: 1}, 3.0, _INF)], 2.0),
    ("infeasible", "RSOC"): ([{2: 1}, {2: 1}, {0: 1}, {1: 1}], "RSOC", 0.0,
                             [({3: 1, 1: 1}, 2.5, _INF)], 1.0),
    ("infeasible", "PSD"): ([{2: 1}, {0: _SQRT2}, {1: 1}], "PSD", 0.0,
                            [({3: 1}, 1.5, _INF), ({1: 1}, -_INF, 2.0)], 1.0),
    ("infeasible", "EXP"): ([{0: 1}, {2: 1}, {1: 1}], "EXP", 0.0,
                            [({3: 1}, 1.0, _INF), ({1: 1}, -_INF, 2.0)], 1.0),
    ("infeasible", "POW"): ([{2: 1}, {1: 1}, {0: 1}], "POW", 0.5,
                            [({3: 1}, 1.5, _INF), ({1: 1}, -_INF, 2.0)], 1.0),
    ("infeasible", "SOC-direct"): ([], None, 0.0,
                                   [({3: 1, 1: 1}, 3.0, _INF), ({4: 1, 2: 1}, -_INF, 4.0)],
                                   2.0),
    ("unbounded", "SOC"): ([{2: 1, 1: 1}, {0: 1}], "SOC", 0.0, [], 1.0),
    ("unbounded", "RSOC"): ([{2: 1, 1: 1}, {2: 1, 1: 1}, {0: 1}], "RSOC", 0.0, [], 1.0),
    ("unbounded", "PSD"): ([{2: 1, 1: 1}, {0: _SQRT2}, {2: 1, 1: 1}], "PSD", 0.0, [], 1.0),
    ("unbounded", "EXP"): ([{0: 1}, {2: 1}, {1: 1}], "EXP", 0.0, [], 1.0),
    ("unbounded", "POW"): ([{2: 1, 1: 1}, {2: 1, 1: 1}, {0: 1}], "POW", 0.5, [], 1.0),
    ("unbounded", "SOC-direct"): ([], None, 0.0, [], 1.0),
}


def planted_conic_certificate(seed, kind, cone="SOC"):
    """planted_conic(seed) with a block appended that makes it infeasible or unbounded
    through a cone, for the certificates of design §10 (planted status 'infeasible' or
    'unbounded').

    The block holds columns a and b, a column f fixed inside the cone's expression,
    which the presolve folds into h, and a free linear column w tied to a by the
    doubleton equation w - a = 0, which it substitutes; the affine cone's rows reach the
    reduced problem rewritten, and the multipliers or the ray go back through fix and
    substitute. Infeasible blocks (``cone``):

      SOC         (f; a; b), f = 2: ||(a, b)|| <= 2 against w + b >= 3
      RSOC        (f; f; a, b), f = 1: a^2 + b^2 <= 2 against w + b >= 2.5
      PSD         svec [[f, a], [a, b]] = (f, sqrt2 a, b), f = 1: b >= a^2, against
                  w >= 1.5 and b <= 2
      EXP         (a; f; b), f = 1: b >= e^a, against w >= 1 and b <= 2
      POW         (f; b; a), alpha 1/2, f = 1: b >= a^2, against w >= 1.5 and b <= 2
      SOC-direct  a direct SOC (t, a, b) with t + f <= 4, f = 2, against w + b >= 3

    Unbounded blocks drop those rows and put the cost -1 on w (+1 for EXP) along a ray
    of the cone: SOC (f + b; a), RSOC (f + b; f + b; a), PSD [[f + b, a], [a, f + b]],
    POW (f + b; f + b; a), all with a, b -> +inf, b >= a; EXP (a; f; b) with a -> -inf;
    the direct SOC (t, a, b) with t, a -> +inf."""
    if (kind, cone) not in _CERTIFICATE_BLOCKS:
        raise ValueError(f"kind {kind!r}, cone {cone!r}")
    g_rows, cone_type, alpha, extra, f_value = _CERTIFICATE_BLOCKS[(kind, cone)]
    base = planted_conic(seed)
    n = base.n
    width = 5 if cone == "SOC-direct" else 4
    lower = [-_INF, -_INF, f_value, -_INF] + [-_INF] * (width - 4)
    upper = [_INF, _INF, f_value, _INF] + [_INF] * (width - 4)
    rows = [({3: 1.0, 0: -1.0}, 0.0, 0.0)] + extra  # w - a = 0 first
    A_new = np.zeros((len(rows), n + width))
    for i, (coefficients, _, _) in enumerate(rows):
        for column, value in coefficients.items():
            A_new[i, n + column] = value
    c = [0.0] * width
    if kind == "unbounded":
        c[3] = 1.0 if cone == "EXP" else -1.0
    G_new = h = None
    affine, cones = (), ()
    if g_rows:
        G_new = np.zeros((len(g_rows), width))
        for i, row in enumerate(g_rows):
            for column, value in row.items():
                G_new[i, column] = value
        G_new, h = sp.csr_matrix(G_new), np.zeros(len(g_rows))
        order = 2 if cone_type == "PSD" else 0
        affine = (Cone(cone_type, len(g_rows), order=order, alpha=alpha),)
    else:
        cones = (Cone("SOC", 3, index=np.array([4, 0, 1])),)
    model = _append_block(base, A_new, [r[1] for r in rows], [r[2] for r in rows], lower,
                          upper, c, G_new, h, affine, cones, suffix=f"-{kind}-{cone}")
    model.planted = {"status": kind}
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
