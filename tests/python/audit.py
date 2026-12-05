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
nonnegative orthant, SOC, RSOC (||x||^2 <= 2uv) and PSD (row-major lower svec, sqrt(2)
off-diagonals). Exponential and power cones raise NotImplementedError.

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
    matrix = np.zeros((order, order))
    position = 0
    for i in range(order):
        for j in range(i + 1):
            value = v[position] if i == j else v[position] / math.sqrt(2.0)
            matrix[i, j] = matrix[j, i] = value
            position += 1
    return matrix


def cone_distance(cone, v):
    """Euclidean distance of v to the cone (to its svec image for PSD). The supported
    cones are self-dual, so this is also the distance to the dual cone."""
    v = np.asarray(v, dtype=np.float64)
    if cone.type == "NONNEGATIVE":
        return float(np.linalg.norm(np.minimum(v, 0.0)))
    if cone.type == "SOC":
        return float(np.linalg.norm(v - _soc_projection(v)))
    if cone.type == "RSOC":
        w = _rsoc_to_soc(v)  # an orthogonal map of RSOC onto SOC
        return float(np.linalg.norm(w - _soc_projection(w)))
    if cone.type == "PSD":
        eigenvalues = np.linalg.eigvalsh(_smat(v, cone.order))
        return float(np.linalg.norm(np.minimum(eigenvalues, 0.0)))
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
        wrong.append(cone_distance(cone, -z[cone.index]))
        complementarity_sum += abs(float(x[cone.index] @ z[cone.index]))
    dual = model.c0 - 0.5 * float(x @ hx) - float(np.sum(row_support)) - float(np.sum(col_support))
    if w is not None:
        for cone, block in affine_blocks:
            wrong.append(cone_distance(cone, -w[block]))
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


def relative_difference(value, reference):
    """|value - reference| / max(1, |reference|): the objective agreement measure."""
    if value is None or reference is None:
        return math.nan
    return abs(value - reference) / max(1.0, abs(reference))
