# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Optimality measures of a point on a model, in numpy and independent of any C library.

Dual convention (include/PreFOS/PreFOS.h): grad f(x) + A'y + z + G'affine_z = 0 with
grad f(x) = Hx + c, H = Q + R'diag(D)R. y is a normal to [row_lower, row_upper] at Ax
(y_i <= 0 at a lower side, >= 0 at an upper side), z a normal to the variable domain at x
(same signs for bounds; -z restricted to a direct cone lies in its dual cone), and
-affine_z lies in the dual of K_G.

Measures (all relative, zero for an exact solution). With r = Ax, |.|_f the absolute value
of a finite number and 0 for an infinite one, and |A| the entrywise absolute value:

primal_residual  max of
    rows     max(l_i - r_i, r_i - u_i, 0) / (1 + max(|l_i|_f, |u_i|_f, (|A||x|)_i))
    bounds   max(l_j - x_j, x_j - u_j, 0) / (1 + max(|l_j|_f, |u_j|_f, |x_j|))
    cones    dist(x_K, K) / (1 + ||x_K||)
    affine   dist(v_k, K_k) / (1 + max(||h_k||, || |G_k||x| ||)),  v = Gx + h
dual_residual    max_j |(Hx + c + A'y + z + G'w)_j|
                     / (1 + max(|c_j|, (|H||x|)_j, (|A|'|y|)_j, |z_j|, (|G|'|w|)_j))
dual_cone_residual
    max of the wrong-signed normals -- y_i > 0 with u_i = +inf, y_i < 0 with
    l_i = -inf, the same for z_j and the bounds of columns outside cones,
    dist(-z_K, K*) and dist(-w_k, K_k*) -- divided by 1 + max(||c||_inf, ||Hx||_inf)
complementarity  (sum_i |y_i| gap_i + sum_j |z_j| gap_j + sum_K |x_K'z_K| + sum_k |v_k'w_k|)
                     / (1 + |primal| + |dual|)
    where gap_i = |u_i - r_i| for y_i > 0 and |r_i - l_i| for y_i < 0 (finite sides only;
    a normal towards an infinite side is counted in dual_cone_residual instead), and
    likewise for bounds. For a feasible point with exact stationarity the numerator equals
    primal - dual, so this is the duality gap the normals certify.
objective_gap    |primal - dual| / (1 + |primal| + |dual|)
    primal = c0 + c'x + 1/2 x'Hx
    dual   = c0 - 1/2 x'Hx - sum_i s_i(y_i) - sum_j s_j(z_j) + h'w,
    s(t) = t*u for t > 0 and t*l for t < 0, over finite sides only (support function of
    the row interval or box); columns in cones contribute nothing.

Nonnegative direct cones are folded into lower bounds max(l, 0). Supported cones: the
nonnegative orthant, SOC, RSOC (||x||^2 <= 2uv), PSD (row-major lower svec, sqrt(2)
off-diagonals), EXP ((x, y, z): y exp(x/y) <= z) and POW ((x, y, z): x^a y^(1-a) >= |z|),
in the conventions of include/PreFOS/PreFOS.h. The first four are self-dual. For EXP and
POW the distance to the cone is |v - P(v)| with P the Euclidean projection (Friberg's
univariate root for EXP, Hien's for POW, as src/verify/cones.c computes them), and the
distance to the dual cone follows from Moreau's decomposition: dist(v, K*) = |P(-v)|.

If y is given and z is not, z is derived from stationarity (as PreFOS 2 derives it), so
dual_residual is zero and the sign conditions carry the dual check. With neither y nor
z only the primal measures are computed and the dual ones are NaN.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp

MEASURES = ("primal_residual", "dual_residual", "dual_cone_residual", "complementarity",
            "objective_gap")


@dataclass
class Audit:
    primal_objective: float
    dual_objective: float
    objective_gap: float
    primal_residual: float
    dual_residual: float
    dual_cone_residual: float
    complementarity: float
    # absolute diagnostics
    max_row_violation: float
    max_bound_violation: float
    max_cone_violation: float
    max_stationarity: float
    max_wrong_sign: float

    def measures(self):
        return {name: getattr(self, name) for name in MEASURES}

    def max_measure(self):
        values = [v for v in self.measures().values() if not math.isnan(v)]
        return max(values) if values else math.nan

    def as_dict(self):
        out = asdict(self)
        out["max_measure"] = self.max_measure()
        return out


def _finite_abs(values):
    return np.where(np.isfinite(values), np.abs(values), 0.0)


def _max(values, default=0.0):
    return float(np.max(values)) if len(values) else default


# ---- cones ----------------------------------------------------------------------------


def _soc_projection(v):
    t, x = v[0], v[1:]
    norm = float(np.linalg.norm(x))
    if norm <= t:
        return v.copy()
    if norm <= -t:
        return np.zeros_like(v)
    a = 0.5 * (t + norm)
    return np.concatenate([[a], (a / norm) * x])


def _rsoc_to_soc(v):
    u, w, x = v[0], v[1], v[2:]
    return np.concatenate([[(u + w) / math.sqrt(2.0), (u - w) / math.sqrt(2.0)], x])


def _smat(v, order):
    """The symmetric matrix of a row-major lower svec (off-diagonals divided by sqrt 2)."""
    rows, cols = np.tril_indices(order)  # row-major order of the lower triangle
    values = np.where(rows == cols, v, v / math.sqrt(2.0))
    matrix = np.zeros((order, order))
    matrix[rows, cols] = values
    matrix[cols, rows] = values
    return matrix


# ---- exponential and power cones (ports of src/verify/cones.c) -------------------------

_BISECTIONS = 4096  # bisections stop at adjacent doubles long before this
_EXP_RANGE = 1e100  # boundary rays beyond |rho| = 1e100 lie within 1e-100 of an edge


def _exp(t):
    try:
        return math.exp(t)
    except OverflowError:
        return math.inf


def in_exp(v):
    """(x, y, z) in cl{y exp(x/y) <= z, y > 0} = that set and {x <= 0, y = 0, z >= 0}."""
    x, y, z = (float(t) for t in v)
    if y > 0.0:
        if not z > 0.0:
            return False
        ratio = z / y
        log_ratio = (math.log(ratio) if 0.0 < ratio < math.inf
                     else math.log(z) - math.log(y))
        return x <= y * log_ratio
    return y == 0.0 and x <= 0.0 and z >= 0.0


def in_exp_dual(v):
    """(u, v, w) in the dual exponential cone: (u - v, -u, w) in the cone."""
    u, w_, w = (float(t) for t in v)
    return in_exp((u - w_, -u, w))


def _exp_equation(v, rho):
    """Friberg's (2023) projection equation h(rho) exp(-|rho|) at v = (r0, s0, t0), |v| <= 1."""
    a = (rho - 1.0) * v[0] + v[1]
    b = v[0] - rho * v[1]
    q = rho * rho - rho + 1.0
    if rho >= 0.0:
        e = math.exp(-rho)
        return a - b * e * e - q * e * v[2]
    e = math.exp(rho)
    return a * e * e - b - q * e * v[2]


def _exp_boundary_point(v, rho):
    y = ((rho - 1.0) * v[0] + v[1]) / (rho * rho - rho + 1.0)
    if not y > 0.0:
        return None
    e = _exp(rho)
    z = y * e if math.isfinite(e) else _exp(math.log(y) + rho)
    point = (rho * y, y, z)
    return point if math.isfinite(point[0]) and math.isfinite(point[2]) else None


def _closer(v, candidate, best, distance):
    d = math.dist(v, candidate)
    return (candidate, d) if d < distance else (best, distance)


def _exp_project_boundary(v):
    """Projection of v (|v|_inf <= 1, outside the cone and its polar, v[0] > 0 or v[1] > 0)
    onto y (rho, 1, e^rho): bisection on the bracket the optimality conditions give."""
    lo = 1.0 - v[1] / v[0] if v[0] > 0.0 else -_EXP_RANGE
    hi = v[0] / v[1] if v[1] > 0.0 else _EXP_RANGE
    if not v[1] > 0.0:
        step = 1.0
        while True:
            hi = lo + step
            if not hi < _EXP_RANGE or _exp_equation(v, hi) > 0.0:
                break
            step *= 2.0
    if not v[0] > 0.0:
        step = 1.0
        while True:
            lo = hi - step
            if not lo > -_EXP_RANGE or _exp_equation(v, lo) < 0.0:
                break
            step *= 2.0
    lo, hi = max(lo, -_EXP_RANGE), min(hi, _EXP_RANGE)
    for _ in range(_BISECTIONS):
        if not lo < hi:
            break
        mid = lo + 0.5 * (hi - lo)
        if mid <= lo or mid >= hi:
            break
        if _exp_equation(v, mid) < 0.0:
            lo = mid
        else:
            hi = mid
    best, distance = (0.0, 0.0, 0.0), math.hypot(*v)
    best, distance = _closer(v, (min(v[0], 0.0), 0.0, max(v[2], 0.0)), best, distance)
    if lo <= hi:
        for rho in (lo, hi):
            point = _exp_boundary_point(v, rho)
            if point is not None:
                best, distance = _closer(v, point, best, distance)
    return best


def project_exp(v):
    """Euclidean projection onto the exponential cone (src/verify/cones.c)."""
    v = np.asarray(v, dtype=np.float64)
    scale = float(np.max(np.abs(v)))
    if scale == 0.0:
        return np.zeros(3)
    u = tuple(float(t) / scale for t in v)
    if in_exp(u):
        q = u
    elif in_exp_dual(tuple(-t for t in u)):  # u in the polar cone
        q = (0.0, 0.0, 0.0)
    elif u[0] <= 0.0 and u[1] <= 0.0:  # onto the face {x <= 0, y = 0, z >= 0}
        q = (u[0], 0.0, max(u[2], 0.0))
    else:
        q = _exp_project_boundary(u)
    return scale * np.array(q)


def in_pow(v, alpha):
    x, y, z = (float(t) for t in v)
    return x >= 0.0 and y >= 0.0 and x ** alpha * y ** (1.0 - alpha) >= abs(z)


def in_pow_dual(v, alpha):
    """(u, v, w) in the dual power cone: (u / alpha, v / (1 - alpha), w) in the cone."""
    return in_pow((v[0] / alpha, v[1] / (1.0 - alpha), v[2]), alpha)


def _positive_root(b, c):
    """The positive root of t^2 - b t - c = 0 for c >= 0, without cancellation."""
    d = math.sqrt(b * b + 4.0 * c)
    return 0.5 * (b + d) if b >= 0.0 else (2.0 * c / (d - b) if c > 0.0 else 0.0)


def _pow_boundary_point(v, alpha, r):
    """Hien (2015): at a projection (x, y, +-r) onto x^a y^(1-a) = r, x and y are the
    positive roots of x^2 - x0 x - a r (|z0| - r) and y^2 - y0 y - (1-a) r (|z0| - r)."""
    c = r * (abs(v[2]) - r)
    return (_positive_root(v[0], alpha * c), _positive_root(v[1], (1.0 - alpha) * c), r)


def _pow_project_boundary(v, alpha):
    lo, hi = 0.0, abs(v[2])
    for _ in range(_BISECTIONS):
        mid = lo + 0.5 * (hi - lo)
        if mid <= lo or mid >= hi:
            break
        x, y, r = _pow_boundary_point(v, alpha, mid)
        if x ** alpha * y ** (1.0 - alpha) - r > 0.0:
            lo = mid
        else:
            hi = mid
    best, distance = (0.0, 0.0, 0.0), math.hypot(*v)
    best, distance = _closer(v, (max(v[0], 0.0), max(v[1], 0.0), 0.0), best, distance)
    for r in (lo, hi):
        x, y, z = _pow_boundary_point(v, alpha, r)
        mean = x ** alpha * y ** (1.0 - alpha)  # clip |z| so the candidate is in the cone
        best, distance = _closer(v, (x, y, math.copysign(min(z, mean), v[2])), best, distance)
    return best


def project_pow(v, alpha):
    """Euclidean projection onto the power cone of exponent alpha (src/verify/cones.c)."""
    v = np.asarray(v, dtype=np.float64)
    scale = float(np.max(np.abs(v)))
    if scale == 0.0:
        return np.zeros(3)
    u = tuple(float(t) / scale for t in v)
    if in_pow(u, alpha):
        q = u
    elif in_pow_dual(tuple(-t for t in u), alpha):  # u in the polar cone
        q = (0.0, 0.0, 0.0)
    elif u[2] == 0.0:  # the cone meets z = 0 in the nonnegative quadrant
        q = (max(u[0], 0.0), max(u[1], 0.0), 0.0)
    else:
        q = _pow_project_boundary(u, alpha)
    return scale * np.array(q)


def cone_distance(cone, v, dual=False):
    """Euclidean distance of v to the cone (dual=False) or to its dual cone (dual=True); for
    PSD, of the svec image. The nonnegative, second-order and PSD cones are self-dual; for
    EXP and POW the dual distance is |P(-v)| (Moreau)."""
    v = np.asarray(v, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        return math.nan
    if cone.type == "NONNEGATIVE":
        return float(np.linalg.norm(np.minimum(v, 0.0)))
    if cone.type == "SOC":
        return float(np.linalg.norm(v - _soc_projection(v)))
    if cone.type == "RSOC":
        w = _rsoc_to_soc(v)  # an orthogonal map of RSOC onto SOC
        return float(np.linalg.norm(w - _soc_projection(w)))
    if cone.type == "PSD":
        if cone.order == 0:
            return 0.0
        eigenvalues = np.linalg.eigvalsh(_smat(v, cone.order))
        return float(np.linalg.norm(np.minimum(eigenvalues, 0.0)))
    if cone.type == "EXP":
        if in_exp_dual(v) if dual else in_exp(v):
            return 0.0
        return (float(np.linalg.norm(project_exp(-v))) if dual
                else float(np.linalg.norm(v - project_exp(v))))
    if cone.type == "POW":
        if in_pow_dual(v, cone.alpha) if dual else in_pow(v, cone.alpha):
            return 0.0
        return (float(np.linalg.norm(project_pow(-v, cone.alpha))) if dual
                else float(np.linalg.norm(v - project_pow(v, cone.alpha))))
    raise NotImplementedError(f"the audit does not handle {cone.type} cones")


# ---- the audit ------------------------------------------------------------------------


def _abs_hessian_times(model, ax):
    out = np.zeros(model.n)
    if model.Q is not None:
        out += abs(model.Q) @ ax
    if model.R is not None:
        absR = abs(model.R)
        out += absR.T @ (np.abs(model.D) * (absR @ ax))
    return out


def _normal_terms(values, normal, lower, upper):
    """Wrong-sign magnitudes, complementarity terms and support values of normals to
    intervals [lower, upper] at ``values``."""
    positive = normal > 0
    negative = normal < 0
    upper_finite = np.isfinite(upper)
    lower_finite = np.isfinite(lower)
    wrong = np.where(positive & ~upper_finite, normal, 0.0)
    wrong = np.where(negative & ~lower_finite, -normal, wrong)
    use_upper = positive & upper_finite
    use_lower = negative & lower_finite
    gap = np.zeros_like(values)
    gap[use_upper] = np.abs(upper[use_upper] - values[use_upper])
    gap[use_lower] = np.abs(values[use_lower] - lower[use_lower])
    support = np.zeros_like(values)
    support[use_upper] = normal[use_upper] * upper[use_upper]
    support[use_lower] = normal[use_lower] * lower[use_lower]
    return wrong, np.abs(normal) * gap, support


def audit(model, x, y=None, z=None, affine_z=None):
    """Measures of the point (x, y, z, affine_z) on ``model``; see the module docstring."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (model.n,):
        raise ValueError(f"x has shape {x.shape}, expected ({model.n},)")
    col_lower = model.col_lower.copy()
    cone_columns = np.zeros(model.n, dtype=bool)
    cones = []
    for cone in model.cones:
        if cone.type == "NONNEGATIVE":
            col_lower[cone.index] = np.maximum(col_lower[cone.index], 0.0)
        else:
            cone_columns[cone.index] = True
            cones.append(cone)
    box = ~cone_columns
    col_upper = model.col_upper

    A = model.A
    absA = abs(A)
    ax = np.abs(x)
    r = A @ x
    hx = model.hessian_times(x)
    primal = model.objective(x)

    # primal residual
    row_violation = np.maximum(np.maximum(model.row_lower - r, r - model.row_upper), 0.0)
    row_scale = 1.0 + np.maximum(np.maximum(_finite_abs(model.row_lower),
                                            _finite_abs(model.row_upper)), absA @ ax)
    bound_violation = np.maximum(np.maximum(col_lower - x, x - col_upper), 0.0)
    bound_scale = 1.0 + np.maximum(np.maximum(_finite_abs(col_lower), _finite_abs(col_upper)), ax)
    cone_violation, cone_relative = [], []
    for cone in cones:
        point = x[cone.index]
        distance = cone_distance(cone, point)
        cone_violation.append(distance)
        cone_relative.append(distance / (1.0 + float(np.linalg.norm(point))))
    v = None
    affine_blocks = []
    if model.G is not None:
        v = model.G @ x + model.h
        g_terms = abs(model.G) @ ax
        start = 0
        for cone in model.affine:
            block = slice(start, start + cone.dim)
            affine_blocks.append((cone, block))
            distance = cone_distance(cone, v[block])
            scale = 1.0 + max(float(np.linalg.norm(model.h[block])),
                              float(np.linalg.norm(g_terms[block])))
            cone_violation.append(distance)
            cone_relative.append(distance / scale)
            start += cone.dim
    primal_residual = max(_max(row_violation / row_scale), _max(bound_violation / bound_scale),
                          _max(cone_relative))

    nan = math.nan
    result = dict(
        primal_objective=primal, dual_objective=nan, objective_gap=nan,
        primal_residual=primal_residual, dual_residual=nan, dual_cone_residual=nan,
        complementarity=nan, max_row_violation=_max(row_violation),
        max_bound_violation=_max(bound_violation), max_cone_violation=_max(cone_violation),
        max_stationarity=nan, max_wrong_sign=nan,
    )
    if y is None and z is None:
        return Audit(**result)
    if y is None:
        raise ValueError("z without y is not a dual point")

    y = np.asarray(y, dtype=np.float64)
    if y.shape != (model.m,):
        raise ValueError(f"y has shape {y.shape}, expected ({model.m},)")
    w = None
    if model.G is not None:
        w = np.zeros(model.G.shape[0]) if affine_z is None else np.asarray(affine_z, dtype=np.float64)
    gradient = hx + model.c + A.T @ y
    if w is not None:
        gradient = gradient + model.G.T @ w
    z = -gradient if z is None else np.asarray(z, dtype=np.float64)
    if z.shape != (model.n,):
        raise ValueError(f"z has shape {z.shape}, expected ({model.n},)")

    # stationarity
    stationarity = gradient + z
    terms = np.maximum(np.abs(model.c), _abs_hessian_times(model, ax))
    terms = np.maximum(terms, absA.T @ np.abs(y))
    terms = np.maximum(terms, np.abs(z))
    if w is not None:
        terms = np.maximum(terms, abs(model.G).T @ np.abs(w))
    dual_residual = _max(np.abs(stationarity) / (1.0 + terms))

    # signs, complementarity and support values
    row_wrong, row_comp, row_support = _normal_terms(r, y, model.row_lower, model.row_upper)
    col_wrong, col_comp, col_support = _normal_terms(x[box], z[box], col_lower[box], col_upper[box])
    wrong = [_max(row_wrong), _max(col_wrong)]
    complementarity_sum = float(np.sum(row_comp) + np.sum(col_comp))
    for cone in cones:
        wrong.append(cone_distance(cone, -z[cone.index], dual=True))
        complementarity_sum += abs(float(x[cone.index] @ z[cone.index]))
    dual = model.c0 - 0.5 * float(x @ hx) - float(np.sum(row_support)) - float(np.sum(col_support))
    if w is not None:
        for cone, block in affine_blocks:
            wrong.append(cone_distance(cone, -w[block], dual=True))
            complementarity_sum += abs(float(v[block] @ w[block]))
        dual += float(model.h @ w)
    dual_scale = 1.0 + max(_max(np.abs(model.c)), _max(np.abs(hx)))
    objective_scale = 1.0 + abs(primal) + abs(dual)
    result.update(
        dual_objective=dual,
        objective_gap=abs(primal - dual) / objective_scale,
        dual_residual=dual_residual,
        dual_cone_residual=max(wrong) / dual_scale,
        complementarity=complementarity_sum / objective_scale,
        max_stationarity=_max(np.abs(stationarity)),
        max_wrong_sign=max(wrong),
    )
    return Audit(**result)


# ---- certificates ---------------------------------------------------------------------


CERTIFICATE_MEASURES = ("residual", "cone_residual", "value")


def _box_columns(model):
    """Bounds with nonnegative direct cones folded in, and the columns in other cones."""
    col_lower = model.col_lower.copy()
    cone_columns = np.zeros(model.n, dtype=bool)
    for cone in model.cones:
        if cone.type == "NONNEGATIVE":
            col_lower[cone.index] = np.maximum(col_lower[cone.index], 0.0)
        else:
            cone_columns[cone.index] = True
    return col_lower, cone_columns


def farkas_audit(model, y, z, affine_z=None):
    """Measures of a Farkas certificate (y, z, affine_z) of infeasibility, scaled to
    ||y||_inf + ||z||_inf + ||affine_z||_inf = 1 (as prefos_evaluate's FARKAS):

    residual       ||A'y + z + G'affine_z||_inf / (1 + the largest |term|)
    cone_residual  the wrong-signed normals of rows and box columns, dist(-z_K, K*),
                   dist(-affine_z_k, K_k*)
    value          sum_i s_i(y_i) + sum_box s_j(z_j) - affine_z'h, the support value:
                   negative for a certificate, which proves that the rows, bounds and
                   cones have no common point once residual and cone_residual vanish.
    """
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    w = (np.zeros(0) if model.G is None
         else np.zeros(model.G.shape[0]) if affine_z is None
         else np.asarray(affine_z, dtype=np.float64))
    length = _max(np.abs(y)) + _max(np.abs(z)) + _max(np.abs(w))
    length = length if length > 0 else 1.0
    y, z, w = y / length, z / length, w / length
    col_lower, cone_columns = _box_columns(model)
    box = ~cone_columns
    aty = model.A.T @ y
    gtw = model.G.T @ w if model.G is not None else np.zeros(model.n)
    terms = max(_max(np.abs(aty)), _max(np.abs(z)), _max(np.abs(gtw)))
    residual = _max(np.abs(aty + z + gtw)) / (1.0 + terms)
    zeros_m, zeros_n = np.zeros(model.m), np.zeros(int(np.sum(box)))
    row_wrong, _, row_support = _normal_terms(zeros_m, y, model.row_lower, model.row_upper)
    col_wrong, _, col_support = _normal_terms(zeros_n, z[box], col_lower[box],
                                              model.col_upper[box])
    wrong = [_max(row_wrong), _max(col_wrong)]
    for cone in model.cones:
        if cone.type != "NONNEGATIVE":
            wrong.append(cone_distance(cone, -z[cone.index], dual=True))
    start = 0
    for cone in model.affine:
        wrong.append(cone_distance(cone, -w[start:start + cone.dim], dual=True))
        start += cone.dim
    value = float(np.sum(row_support) + np.sum(col_support))
    if model.G is not None:
        value -= float(model.h @ w)
    return {"residual": residual, "cone_residual": max(wrong), "value": value}


def ray_audit(model, d):
    """Measures of a ray d of unboundedness, scaled to ||d||_inf = 1 (as
    prefos_evaluate's RAY):

    residual       the recession conditions: A d within the recession cones of the row
                   intervals (a finite lower side asks (A d)_i >= 0, an upper one <= 0),
                   d within those of the bounds, d_K in K and G d in K_G, each relative
                   to 1 + the magnitude of its terms; and H d = 0, relative to 1 +
                   max (|H||d|)
    cone_residual  0 (kept for the shape of farkas_audit)
    value          c'd / ||c||_inf, the slope: negative for a certificate, which proves
                   the problem unbounded if it is feasible.
    """
    d = np.asarray(d, dtype=np.float64)
    length = _max(np.abs(d))
    if length == 0:
        return {"residual": 0.0, "cone_residual": 0.0, "value": 0.0}
    d = d / length
    col_lower, cone_columns = _box_columns(model)
    ad = model.A @ d
    ad_terms = abs(model.A) @ np.abs(d)
    violation = [0.0]
    finite_lower, finite_upper = np.isfinite(model.row_lower), np.isfinite(model.row_upper)
    violation.append(_max(np.where(finite_lower, -ad, 0.0) / (1.0 + ad_terms)))
    violation.append(_max(np.where(finite_upper, ad, 0.0) / (1.0 + ad_terms)))
    box = ~cone_columns
    violation.append(_max(np.where(np.isfinite(col_lower) & box, -d, 0.0)))
    violation.append(_max(np.where(np.isfinite(model.col_upper) & box, d, 0.0)))
    for cone in model.cones:
        if cone.type != "NONNEGATIVE":
            block = d[cone.index]
            violation.append(cone_distance(cone, block) / (1.0 + float(np.linalg.norm(block))))
    if model.G is not None:
        gd = model.G @ d
        gd_terms = abs(model.G) @ np.abs(d)
        start = 0
        for cone in model.affine:
            block = slice(start, start + cone.dim)
            violation.append(cone_distance(cone, gd[block])
                             / (1.0 + float(np.linalg.norm(gd_terms[block]))))
            start += cone.dim
    hd = model.hessian_times(d)
    violation.append(_max(np.abs(hd)) / (1.0 + _max(_abs_hessian_times(model, np.abs(d)))))
    c_scale = _max(np.abs(model.c))
    value = float(model.c @ d) / (c_scale if c_scale > 0 else 1.0)
    return {"residual": max(violation), "cone_residual": 0.0, "value": value}


def certificate_passes(measures, tolerance):
    """Residuals within the tolerance, and a value negative beyond them (and beyond
    rounding, 1e-12): the certificate then proves what it claims up to its residuals.
    The value is not held to the tolerance itself: weakly infeasible problems (the
    Liu-Pataki SDPs of CBLIB) have exact certificates whose support values are 1e-7 to
    1e-9 of their length."""
    worst = max(measures["residual"], measures["cone_residual"], 1e-12)
    return (measures["residual"] <= tolerance and measures["cone_residual"] <= tolerance
            and measures["value"] < -worst)


def relative_difference(value, reference):
    """|value - reference| / max(1, |reference|): the objective agreement measure."""
    if value is None or reference is None:
        return math.nan
    return abs(value - reference) / max(1.0, abs(reference))


# ---- ChainSDP's audit -----------------------------------------------------------------

CHAINSDP_MEASURES = ("relative_objective_gap", "relative_primal_cone_distance",
                     "relative_dual_cone_distance", "relative_primal_equality_l2",
                     "relative_dual_equality_l2", "relative_unaveraged_complementarity")


def chainsdp_form(model):
    """Whether ``model`` has the form ChainSDP solves and audits: equality rows, free
    columns and direct PSD or nonnegative cones (bounds (-inf, inf)), no Q, R or G."""
    if model.Q is not None or model.R is not None or model.G is not None or not model.cones:
        return False
    if any(cone.type not in ("PSD", "NONNEGATIVE") for cone in model.cones):
        return False
    if not np.array_equal(model.row_lower, model.row_upper):
        return False
    return bool(np.all(model.col_lower == -np.inf) and np.all(model.col_upper == np.inf))


def chainsdp_audit(model, x, y):
    """The canonical measures of GIPM tools/original_audit.py for the point (x, y) of a
    model in chainsdp_form, with S derived from y as ChainSDP writes it.

    In the stored minimization, min c'x s.t. Ax = b, x_K in K (PSD blocks, nonnegative
    coordinates as 1x1 blocks), x_F free, with the multiplier y (grad + A'y + z = 0):
    S = c_K + A_K'y, and ChainSDP's multiplier is -y (its sign on the maximization it reads
    is the opposite again; the measures are the same). Then

        relative_objective_gap        |c'x + b'y| / (1 + |c'x| + |b'y|)
        relative_primal_cone_distance |negative eigenvalues of X| / (1 + |X|_F)
        relative_dual_cone_distance   the same for S
        relative_primal_equality_l2   |Ax - b| / (1 + |b|)
        relative_dual_equality_l2     |c_F + A_F'y| / (1 + |c|)
        relative_unaveraged_complementarity  |<X, S>| / (1 + |c'x| + |b'y|)

    over all blocks together (svec norms are Frobenius norms). ChainSDP's symmetry residuals
    are zero for svec points. ChainSDP passes a point when every measure is below the
    tolerance; ``max`` is the largest.
    """
    if not chainsdp_form(model):
        raise ValueError("the model is not in ChainSDP's form")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    b = model.row_lower
    reduced_cost = model.c + model.A.T @ y
    in_cone = np.zeros(model.n, dtype=bool)
    negative_x = negative_s = norm_x = norm_s = 0.0
    for cone in model.cones:
        in_cone[cone.index] = True
        X, S = x[cone.index], reduced_cost[cone.index]
        if cone.type == "PSD" and cone.order >= 2:
            ex = np.linalg.eigvalsh(_smat(X, cone.order))
            es = np.linalg.eigvalsh(_smat(S, cone.order))
        else:
            ex, es = X, S
        negative_x = math.hypot(negative_x, float(np.linalg.norm(np.minimum(ex, 0.0))))
        negative_s = math.hypot(negative_s, float(np.linalg.norm(np.minimum(es, 0.0))))
        norm_x = math.hypot(norm_x, float(np.linalg.norm(X)))
        norm_s = math.hypot(norm_s, float(np.linalg.norm(S)))
    primal = float(model.c @ x)
    dual = -float(b @ y)
    scale = 1.0 + abs(primal) + abs(dual)
    complementarity = abs(float(x[in_cone] @ reduced_cost[in_cone]))
    out = {
        "relative_objective_gap": abs(primal - dual) / scale,
        "relative_primal_cone_distance": negative_x / (1.0 + norm_x),
        "relative_dual_cone_distance": negative_s / (1.0 + norm_s),
        "relative_primal_equality_l2": float(np.linalg.norm(model.A @ x - b))
        / (1.0 + float(np.linalg.norm(b))),
        "relative_dual_equality_l2": float(np.linalg.norm(reduced_cost[~in_cone]))
        / (1.0 + float(np.linalg.norm(model.c))),
        "relative_unaveraged_complementarity": complementarity / scale,
    }
    out["max"] = max(out.values())
    return out
