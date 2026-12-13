# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Reference solves returning primal-dual points in the PreFOS 2 sign convention.

PreFOS 2 (include/PreFOS/PreFOS.h), for the stored minimization:

    grad f(x) + A'y + z = 0,   y_i <= 0 at a lower side, >= 0 at an upper side,
                               z_j <= 0 at a lower bound, >= 0 at an upper bound.

HiGHS reports, for the problem in the sense it was given:

    col_dual = grad f_native(x) - A' row_dual

where f_native is the objective HiGHS optimizes (c'x + 1/2 x'Qx in its own sense). For
minimization row_dual >= 0 at a lower side and <= 0 at an upper side, and col_dual >= 0
at a lower bound and <= 0 at an upper bound (reduced costs). For maximization both signs
flip. Hence, for our minimization of f:

    HiGHS minimizing f:              y = -row_dual,  z = -col_dual
    HiGHS maximizing -f (f_native = -f): y = +row_dual,  z = +col_dual

i.e. y = -s * row_dual and z = -s * col_dual with s = +1 for minimization and -1 for
maximization. Both cases are checked numerically against audit.py in
test_solve_signs.py (LPs and QPs, models built in memory and read from MPS).

Clarabel (min 1/2 x'Px + q'x, Ax + s = b, s in K, duals z in K*, Px + q + A'z = 0) is
used as an independent solver for QPs and cones; each Clarabel row block maps to our
normals as documented in solve_clarabel.

solve_model picks the solver: HiGHS for LPs, Clarabel for conic models, and for models
with a quadratic objective Clarabel (``qp_solver='clarabel'``, the default;
solve_clarabel_qp) or HiGHS (``qp_solver='highs'``). HiGHS 1.15 solves every QP with its active-set method, which is
slow on large models, stops at loose dual tolerances and gives up when the null space
exceeds 4000 columns.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from models import load_mps, read_highs_model, to_highs_model

QP_SOLVERS = ("clarabel", "highs")
CLARABEL_STATUS = {
    "Solved": "optimal",
    "AlmostSolved": "optimal",  # reduced accuracy; the audit decides (detail says so)
    "PrimalInfeasible": "infeasible",
    "AlmostPrimalInfeasible": "infeasible",
    "DualInfeasible": "unbounded",
    "AlmostDualInfeasible": "unbounded",
    "MaxIterations": "iteration_limit",
    "MaxTime": "time_limit",
}
# solve_clarabel_qp: Clarabel at the requested tolerance, then the same without
# equilibration, until one attempt ends Solved, with a certificate or at the time limit;
# only if neither produced a point (Solved or AlmostSolved) once more at Clarabel's default
# tolerance 1e-8. Surveyed on the 151 Maros-Meszaros and QPLIB models (audit <= 1e-6 of the
# direct solve, with Clarabel's default infeasibility tolerance): 1e-9 alone 129, 1e-12
# alone 134, this policy 140 (combining the runs of each setting, the 1e-9 run standing in
# for 1e-8). Equilibration off rescues
# models where Clarabel stalls (BOYD1, BOYD2, QSIERRA, QISRAEL, QPLIB 8515); the default
# tolerance one where 1e-12 cannot progress (QPLIB 8792). It is not run after an
# AlmostSolved point: on LISWET2 its Solved point is worse than AlmostSolved at 1e-12.
CLARABEL_ATTEMPTS = (("", {}), ("equilibration off", {"equilibrate_enable": False}))
CLARABEL_FALLBACK = ("tolerance 1e-8", 1e-8)
CLARABEL_FINAL = ("Solved", "PrimalInfeasible", "DualInfeasible", "MaxTime")
# Clarabel's infeasibility tolerances (its default 1e-8) for every attempt. At 1e-8 to 1e-10
# Clarabel stops at iteration 1 with a false DualInfeasible on feasible, strictly convex QPs
# whose first-order presolve added large finite bounds (AUG2DCQP, AUG2DQP, QPLIB 8495, both
# v1-fo and prefos2-fo) and calls the feasible POWELL20 primal infeasible; at 1e-12 it
# returns AlmostSolved at -5e19 on an unbounded planted QP instead of DualInfeasible. 1e-11
# avoids both and still certifies every planted infeasible and unbounded QP.
CLARABEL_INFEASIBILITY_TOLERANCE = 1e-11
# Which attempt is kept (lowest rank, then the earliest). A certificate after an
# AlmostSolved point does not replace it: the point can be audited, the certificate not
# (without equilibration Clarabel calls the feasible QSHELL primal infeasible).
CLARABEL_RANK = {"Solved": 0, "AlmostSolved": 1, "PrimalInfeasible": 2, "DualInfeasible": 2,
                 "AlmostPrimalInfeasible": 3, "AlmostDualInfeasible": 3}


@dataclass
class Solution:
    status: str  # optimal, infeasible, unbounded, infeasible_or_unbounded, time_limit, ...
    objective: float = math.nan  # of the stored minimization, including c0
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    z: np.ndarray | None = None
    affine_z: np.ndarray | None = None
    seconds: float = 0.0
    iterations: int = 0
    solver: str = ""
    detail: str = ""
    info: dict = field(default_factory=dict)
    # Clarabel's certificates, in the PreFOS 2 convention: for 'infeasible' a Farkas
    # certificate {"y", "z", "affine_z"} (A'y + z + G'affine_z = 0, negative support
    # value), for 'unbounded' a ray x (H x = 0, c'x < 0, a recession direction).
    certificate: dict | None = None
    ray: np.ndarray | None = None

    @property
    def optimal(self):
        return self.status == "optimal"


def highs_duals_to_prefos(row_dual, col_dual, maximize):
    """Map HiGHS duals to PreFOS normals for the stored minimization (see the module
    docstring)."""
    s = -1.0 if maximize else 1.0
    return -s * np.asarray(row_dual, dtype=np.float64), -s * np.asarray(col_dual, dtype=np.float64)


def _highs_status(highs, status):
    import highspy

    S = highspy.HighsModelStatus
    table = {
        S.kOptimal: "optimal",
        S.kModelEmpty: "optimal",
        S.kInfeasible: "infeasible",
        S.kUnbounded: "unbounded",
        S.kUnboundedOrInfeasible: "infeasible_or_unbounded",
        S.kTimeLimit: "time_limit",
        S.kIterationLimit: "iteration_limit",
        S.kInterrupt: "interrupted",
        S.kMemoryLimit: "memory_limit",
    }
    return table.get(status, "error"), highs.modelStatusToString(status)


def _apply_options(highs, time_limit, threads, solver, presolve, options):
    highs.setOptionValue("output_flag", False)
    if time_limit is not None:
        highs.setOptionValue("time_limit", float(time_limit))
    if threads is not None:
        highs.setOptionValue("threads", int(threads))
    if solver is not None:
        highs.setOptionValue("solver", solver)
    if presolve is not None:
        highs.setOptionValue("presolve", presolve)
    for key, value in (options or {}).items():
        highs.setOptionValue(key, value)


def _run_highs(highs, maximize, n, m):
    start = time.perf_counter()
    highs.run()
    seconds = time.perf_counter() - start
    status, detail = _highs_status(highs, highs.getModelStatus())
    info = highs.getInfo()
    solution = highs.getSolution()
    s = -1.0 if maximize else 1.0
    out = Solution(status=status, seconds=seconds, solver="highs", detail=detail)
    out.iterations = int(info.simplex_iteration_count + max(info.ipm_iteration_count, 0)
                         + max(info.pdlp_iteration_count, 0) + max(info.qp_iteration_count, 0))
    out.info = {
        "max_primal_infeasibility": float(info.max_primal_infeasibility),
        "max_dual_infeasibility": float(info.max_dual_infeasibility),
    }
    if solution.value_valid:
        out.x = np.asarray(solution.col_value, dtype=np.float64)
        out.objective = s * float(info.objective_function_value)
    if solution.dual_valid and status == "optimal":
        out.y, out.z = highs_duals_to_prefos(solution.row_dual, solution.col_dual, maximize)
    if out.x is not None and out.x.shape != (n,):
        out.x = None
    if out.y is not None and out.y.shape != (m,):
        out.y = out.z = None
    return out


def _solve_empty(model):
    """No columns: the rows are empty, feasible exactly when every interval holds 0."""
    feasible = bool(np.all(model.row_lower <= 0.0) and np.all(model.row_upper >= 0.0))
    if not feasible:
        return Solution(status="infeasible", solver="none", detail="no columns")
    return Solution(status="optimal", objective=model.c0, x=np.zeros(0), y=np.zeros(model.m),
                    z=np.zeros(0), solver="none", detail="no columns")


def solve_highs(model, *, time_limit=None, threads=1, solver=None, presolve=None,
                maximize=False, options=None):
    """Solve an LP or QP Model with HiGHS; x, y, z in the PreFOS 2 convention.

    ``maximize=True`` poses the same problem to HiGHS as maximizing -f, to exercise the
    other sign rule; the returned point and objective are the same either way.
    ``threads`` defaults to 1 (deterministic, and polite on shared nodes).
    """
    import highspy

    if model.n == 0:
        return _solve_empty(model)
    highs = highspy.Highs()
    _apply_options(highs, time_limit, threads, solver, presolve, options)
    if highs.passModel(to_highs_model(model, maximize)) == highspy.HighsStatus.kError:
        return Solution(status="error", solver="highs", detail="passModel failed")
    return _run_highs(highs, maximize, model.n, model.m)


def solve_highs_file(path, *, time_limit=None, threads=1, solver=None, presolve=None,
                     options=None):
    """Solve an MPS file with HiGHS in the file's own sense (integrality dropped).

    The point and objective refer to the minimization form load_mps builds, so a
    maximization file exercises the maximization sign rule end to end.
    """
    import highspy

    highs = highspy.Highs()
    _apply_options(highs, time_limit, threads, solver, presolve, options)
    if read_highs_model(highs, path) == highspy.HighsStatus.kError:
        return Solution(status="error", solver="highs", detail=f"cannot read {path}")
    lp = highs.getLp()
    if any(kind != highspy.HighsVarType.kContinuous for kind in lp.integrality_):
        n = lp.num_col_
        highs.changeColsIntegrality(n, np.arange(n, dtype=np.int32),
                                    np.full(n, highspy.HighsVarType.kContinuous))
    maximize = lp.sense_ == highspy.ObjSense.kMaximize
    return _run_highs(highs, maximize, lp.num_col_, lp.num_row_)


def solve_mps(path, **kwargs):
    """load_mps followed by solve_highs: (model, solution)."""
    model = load_mps(path)
    return model, solve_highs(model, **kwargs)


def psd_load(model):
    """The entries of the dense blocks Clarabel's KKT system holds for the PSD cones: the
    sum of their squared svec dimensions (order 100: 2.6e7, order 200: 4.0e8). Clarabel
    factors each block densely, at about a third of its dimension cubed per iteration."""
    return sum(cone.dim * cone.dim for cone in model.cones + model.affine
               if cone.type == "PSD")


def solve_model(model, *, qp_solver="clarabel", time_limit=None, threads=1, solver=None,
                presolve=None, options=None, clarabel_tolerance=1e-12, max_psd_load=None):
    """Solve a Model: HiGHS for an LP; Clarabel for a conic model (solve_clarabel_qp); for
    a model with a quadratic objective Clarabel (``qp_solver='clarabel'``,
    solve_clarabel_qp) or HiGHS (``qp_solver='highs'``). ``solver``, ``presolve`` and
    ``options`` are HiGHS options; ``Solution.solver`` names the solver that ran. A model
    whose psd_load exceeds ``max_psd_load`` is not solved: status 'skipped'."""
    if qp_solver not in QP_SOLVERS:
        raise ValueError(f"qp_solver is one of {', '.join(QP_SOLVERS)}, not {qp_solver!r}")
    if max_psd_load is not None and psd_load(model) > max_psd_load:
        return Solution(status="skipped", solver="clarabel",
                        detail=f"not solved: PSD load {psd_load(model):.3g} > {max_psd_load:.3g}")
    if model.is_lp or (qp_solver == "highs" and not model.cones and model.G is None):
        return solve_highs(model, time_limit=time_limit, threads=threads, solver=solver,
                           presolve=presolve, options=options)
    return solve_clarabel_qp(model, tolerance=clarabel_tolerance, time_limit=time_limit,
                             threads=threads)


def solve_clarabel_qp(model, *, tolerance=1e-12, time_limit=None, threads=None):
    """Clarabel at ``tolerance``, retried as CLARABEL_ATTEMPTS and CLARABEL_FALLBACK say.
    The best attempt is kept (CLARABEL_RANK: Solved, AlmostSolved, certificates,
    almost-certificates, failures; the earlier among equals). ``time_limit`` bounds all
    attempts together. After a retry ``detail`` lists the attempts ("AlmostSolved ->
    Solved (equilibration off)", "; kept 1" when an earlier one is kept); ``seconds`` and
    ``iterations`` count all attempts."""
    start = time.perf_counter()
    best, kept, tried, iterations = None, 0, [], 0

    def attempt(label, attempt_tolerance, overrides):
        nonlocal best, kept, iterations
        remaining = None
        if time_limit is not None:
            remaining = time_limit - (time.perf_counter() - start)
            if tried and remaining <= 0:
                return False
        solution = solve_clarabel(model, tolerance=attempt_tolerance, time_limit=remaining,
                                  threads=threads, overrides=overrides)
        iterations += solution.iterations
        tried.append(solution.detail + (f" ({label})" if label else ""))
        if best is None or (CLARABEL_RANK.get(solution.detail, 4)
                            < CLARABEL_RANK.get(best.detail, 4)):
            best, kept = solution, len(tried)
        return solution.detail not in CLARABEL_FINAL

    for label, overrides in CLARABEL_ATTEMPTS:
        if not attempt(label, tolerance, overrides):
            break
    else:
        if best.detail not in CLARABEL_RANK:  # no point and no certificate
            attempt(CLARABEL_FALLBACK[0], CLARABEL_FALLBACK[1], {})
    if len(tried) > 1:
        best.detail = " -> ".join(tried) + (f"; kept {kept}" if kept < len(tried) else "")
    best.info["attempts"] = tried
    best.seconds = time.perf_counter() - start
    best.iterations = iterations
    return best


# ---- Clarabel ---------------------------------------------------------------------------


def _rsoc_matrix(dim):
    """Orthogonal symmetric T with T(RSOC) = SOC: (u, v, x) -> ((u+v)/sqrt2, (u-v)/sqrt2, x)."""
    T = np.eye(dim)
    a = 1.0 / math.sqrt(2.0)
    T[:2, :2] = [[a, a], [a, -a]]
    return T


def clarabel_cone(clarabel, cone):
    """The Clarabel cone of a models.Cone. The conventions agree: SOC (t, x), RSOC through
    _rsoc_matrix, PSDTriangleConeT on the upper triangle by columns with sqrt(2)
    off-diagonals (the same vector as PreFOS 2's row-major lower svec),
    ExponentialConeT (x, y, z) with y exp(x/y) <= z, PowerConeT(alpha) (x, y, z) with
    x^alpha y^(1-alpha) >= |z|."""
    if cone.type in ("SOC", "RSOC"):
        return clarabel.SecondOrderConeT(cone.dim)
    if cone.type == "PSD":
        return clarabel.PSDTriangleConeT(cone.order)
    if cone.type == "NONNEGATIVE":
        return clarabel.NonnegativeConeT(cone.dim)
    if cone.type == "EXP":
        return clarabel.ExponentialConeT()
    if cone.type == "POW":
        return clarabel.PowerConeT(float(cone.alpha))
    raise NotImplementedError(f"solve_clarabel does not handle {cone.type} cones")


def solve_clarabel(model, *, tolerance=1e-9, max_iter=500, time_limit=None, threads=None,
                   overrides=None):
    """Solve an LP, QP or conic Model (SOC, RSOC, PSD, EXP, POW, nonnegative; direct and
    affine) with Clarabel; x, y, z, affine_z in the PreFOS 2 convention.

    ``tolerance`` sets the gap and feasibility tolerances; the infeasibility tolerances
    are CLARABEL_INFEASIBILITY_TOLERANCE.
    Status: Solved and AlmostSolved (reduced accuracy, kept in ``detail``) are 'optimal',
    the (almost) infeasibility certificates 'infeasible' and 'unbounded', MaxIterations
    'iteration_limit', MaxTime 'time_limit', anything else (NumericalError,
    InsufficientProgress) 'error'. ``threads`` sets Clarabel's max_threads; ``overrides``
    is a dict of further Clarabel settings (applied last).

    Row blocks of the Clarabel problem and the normals they give, with w the Clarabel dual
    of the block (w in K*):
      equality row    a'x + s = l, s in {0}        y_i  = w
      upper side      a'x + s = u, s >= 0          y_i += w
      lower side     -a'x + s = -l, s >= 0         y_i -= w
      bounds          the same with unit rows      z_j (+/-)= w
      direct cone    -T x_K + s = 0, s in K        z_K  = -T'w   (T = I or the RSOC map)
      affine cone    -T G_k x + s = T h_k, s in K  affine_z_k = -T'w
    so that Hx + c + A'y + z + G'affine_z = 0 follows from Clarabel's stationarity.
    """
    import clarabel

    n, m = model.n, model.m
    A = model.A.tocsr()
    blocks_zero, blocks_nonneg, blocks_cone = [], [], []  # (matrix rows, rhs, mapping)
    lower, upper = model.row_lower, model.row_upper
    equal = np.isfinite(lower) & (lower == upper)
    has_upper = np.isfinite(upper) & ~equal
    has_lower = np.isfinite(lower) & ~equal
    rows_eq, rows_up, rows_low = np.flatnonzero(equal), np.flatnonzero(has_upper), np.flatnonzero(has_lower)
    identity = sp.identity(n, format="csr")
    col_eq = np.isfinite(model.col_lower) & (model.col_lower == model.col_upper)
    cone_columns = np.zeros(n, dtype=bool)
    for cone in model.cones:
        if cone.type != "NONNEGATIVE":
            cone_columns[cone.index] = True
    col_lower = model.col_lower.copy()
    for cone in model.cones:
        if cone.type == "NONNEGATIVE":
            col_lower[cone.index] = np.maximum(col_lower[cone.index], 0.0)
    cols_eq = np.flatnonzero(col_eq & ~cone_columns)
    cols_up = np.flatnonzero(np.isfinite(model.col_upper) & ~col_eq & ~cone_columns)
    cols_low = np.flatnonzero(np.isfinite(col_lower) & ~col_eq & ~cone_columns)

    matrices, rhs, cones = [], [], []
    if len(rows_eq) + len(cols_eq):
        matrices += [A[rows_eq], identity[cols_eq]]
        rhs += [lower[rows_eq], model.col_lower[cols_eq]]
        cones.append(clarabel.ZeroConeT(len(rows_eq) + len(cols_eq)))
    n_nonneg = len(rows_up) + len(rows_low) + len(cols_up) + len(cols_low)
    if n_nonneg:
        matrices += [A[rows_up], -A[rows_low], identity[cols_up], -identity[cols_low]]
        rhs += [upper[rows_up], -lower[rows_low], model.col_upper[cols_up], -col_lower[cols_low]]
        cones.append(clarabel.NonnegativeConeT(n_nonneg))
    cone_maps = []  # (kind, index or row block, T); T None for the identity

    def add_cone(cone, operator, offset):
        T = sp.csr_matrix(_rsoc_matrix(cone.dim)) if cone.type == "RSOC" else None
        matrices.append(-operator if T is None else -(T @ operator))
        rhs.append(offset if T is None else T @ offset)
        cones.append(clarabel_cone(clarabel, cone))
        return T

    for cone in model.cones:
        if cone.type == "NONNEGATIVE":
            continue
        T = add_cone(cone, identity[cone.index], np.zeros(cone.dim))
        cone_maps.append(("direct", cone.index, T))
    if model.G is not None:
        start = 0
        G = model.G.tocsr()
        for cone in model.affine:
            block = slice(start, start + cone.dim)
            T = add_cone(cone, G[block], model.h[block])
            cone_maps.append(("affine", block, T))
            start += cone.dim

    if matrices:
        big = sp.vstack(matrices, format="csc")
        b = np.concatenate(rhs)
    else:
        big = sp.csc_matrix((0, n))
        b = np.zeros(0)
    hessian = model.hessian()
    P = sp.triu(hessian if hessian is not None else sp.csr_matrix((n, n)), format="csc")
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = tolerance
    settings.tol_feas = tolerance
    settings.tol_infeas_abs = settings.tol_infeas_rel = CLARABEL_INFEASIBILITY_TOLERANCE
    settings.max_iter = max_iter
    if time_limit is not None:
        settings.time_limit = float(time_limit)
    if threads is not None:
        settings.max_threads = int(threads)
    for key, value in (overrides or {}).items():
        setattr(settings, key, value)
    start_time = time.perf_counter()
    solver = clarabel.DefaultSolver(P, model.c, big, b, cones, settings)
    result = solver.solve()
    seconds = time.perf_counter() - start_time
    status_text = str(result.status).rsplit(".", 1)[-1]
    status = CLARABEL_STATUS.get(status_text, "error")
    out = Solution(status=status, seconds=seconds, iterations=int(result.iterations),
                   solver="clarabel", detail=status_text)
    if status == "unbounded":
        # Clarabel's dual infeasibility certificate: P x = 0, q'x < 0, -A x in K, which
        # for the blocks below is a recession direction of the rows, bounds and cones.
        out.ray = np.asarray(result.x, dtype=np.float64)
        return out
    if status not in ("optimal", "infeasible"):
        return out
    # Clarabel's z: the multipliers of a solution, or, primal infeasible, a certificate
    # A'z = 0, b'z < 0, z in K*; the blocks map both to PreFOS 2 normals alike, b'z
    # becoming the support value.
    w = np.asarray(result.z, dtype=np.float64)
    if status == "optimal":
        out.x = np.asarray(result.x, dtype=np.float64)
        out.objective = model.objective(out.x)
    y = np.zeros(m)
    z = np.zeros(n)
    affine_z = np.zeros(model.G.shape[0]) if model.G is not None else None
    position = 0

    def take(count):
        nonlocal position
        part = w[position:position + count]
        position += count
        return part

    if len(rows_eq) + len(cols_eq):
        y[rows_eq] = take(len(rows_eq))
        z[cols_eq] = take(len(cols_eq))
    if n_nonneg:
        y[rows_up] += take(len(rows_up))
        y[rows_low] -= take(len(rows_low))
        z[cols_up] += take(len(cols_up))
        z[cols_low] -= take(len(cols_low))
    for kind, index, T in cone_maps:
        size = len(index) if kind == "direct" else index.stop - index.start
        part = take(size)
        part = -part if T is None else -(T.T @ part)
        if kind == "direct":
            z[index] = part
        else:
            affine_z[index] = part
    if status == "infeasible":
        out.certificate = {"y": y, "z": z, "affine_z": affine_z}
    else:
        out.y, out.z, out.affine_z = y, z, affine_z
    return out
