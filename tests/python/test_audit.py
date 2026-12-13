# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""audit.py on hand-checkable points and on perturbations of planted KKT points."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit import (audit, cone_distance, in_exp, in_exp_dual, in_pow, in_pow_dual,  # noqa: E402
                   project_exp, project_pow, relative_difference)
from models import Cone, Model, planted_conic, planted_lp, planted_qp, tiny_lp  # noqa: E402


class HandChecked(unittest.TestCase):
    def setUp(self):
        self.model = tiny_lp()
        p = self.model.planted
        self.x, self.y, self.z = p["x"], p["y"], p["z"]

    def test_exact_point(self):
        result = audit(self.model, self.x, self.y, self.z)
        self.assertEqual(result.max_measure(), 0.0)
        self.assertEqual(result.primal_objective, 4.0)
        self.assertEqual(result.dual_objective, 4.0)

    def test_primal_violation_value(self):
        x = self.x.copy()
        x[0] = 1.5  # bound [0, 1]: violation 0.5, scale 1 + max(0, 1, 1.5) = 2.5
        result = audit(self.model, x)
        # row 0 is satisfied more; row 1 too; the bound gives 0.5 / 2.5
        self.assertAlmostEqual(result.primal_residual, 0.2)
        self.assertEqual(result.max_bound_violation, 0.5)
        self.assertTrue(math.isnan(result.dual_residual))

    def test_row_violation_value(self):
        x = self.x.copy()
        x[3] = 2.0  # row 3: x3 <= 1.5 -> 0.5 over; scale 1 + max(1.5, |1*2|) = 3
        x[1] = 2.0  # keep row 2 (x1 - x3 = 0) satisfied
        result = audit(self.model, x)
        self.assertAlmostEqual(result.max_row_violation, 0.5)
        self.assertAlmostEqual(result.primal_residual, 0.5 / 3.0)

    def test_wrong_sign_towards_infinite_side(self):
        y = self.y.copy()
        y[0] = 1.0  # row 0 has no upper side; stationarity is then off as well
        result = audit(self.model, self.x, y, self.z)
        self.assertGreater(result.dual_cone_residual, 0.0)
        self.assertEqual(result.max_wrong_sign, 1.0)
        # ||c||_inf = 3: dual scale 4
        self.assertAlmostEqual(result.dual_cone_residual, 0.25)

    def test_complementarity(self):
        # a multiplier on the inactive row 3 (x3 = 1 < 1.5): gap 0.5 times |y| = 0.5;
        # x3 is free so z3 absorbs nothing: put the compensation into y2 (row 2, equality)
        y = self.y.copy()
        y[3] = 1.0
        y[2] = 0.0  # x3: -1 - y2 + y3 = 0
        z = self.z.copy()
        z[1] = -(2 + y[0] + y[2])  # x1 at 1 (interior) -> stationarity puts z1 = -1
        result = audit(self.model, self.x, y, z)
        self.assertEqual(result.dual_residual, 0.0)
        self.assertGreater(result.complementarity, 0.0)

    def test_derived_z(self):
        result = audit(self.model, self.x, self.y)
        self.assertEqual(result.dual_residual, 0.0)
        self.assertEqual(result.max_measure(), 0.0)

    def test_stationarity_scale(self):
        z = self.z.copy()
        z[2] += 1e-3  # column 2: terms |c|=3, |A'y| = 1, |z| ~ 2 -> scale 4
        result = audit(self.model, self.x, self.y, z)
        self.assertAlmostEqual(result.dual_residual, 1e-3 / (1 + 3.0), places=12)

    def test_shapes_checked(self):
        with self.assertRaises(ValueError):
            audit(self.model, np.zeros(3))
        with self.assertRaises(ValueError):
            audit(self.model, self.x, np.zeros(2))
        with self.assertRaises(ValueError):
            audit(self.model, self.x, None, self.z)


class Perturbations(unittest.TestCase):
    def test_lp_and_qp_detect_changes(self):
        for model in [planted_lp(2), planted_qp(3, form="Q"), planted_qp(4, form="R")]:
            p = model.planted
            self.assertEqual(audit(model, p["x"], p["y"], p["z"]).max_measure(), 0.0)
            moved = audit(model, p["x"] + 0.1, p["y"], p["z"])
            self.assertGreater(moved.primal_residual + moved.dual_residual, 1e-4)
            flipped = audit(model, p["x"], -p["y"], -p["z"])
            if np.any(p["y"]) or np.any(p["z"]):
                self.assertGreater(flipped.max_measure(), 1e-4, model.name)

    def test_conic(self):
        model = planted_conic(5)
        p = model.planted
        self.assertEqual(audit(model, p["x"], p["y"], p["z"]).max_measure(), 0.0)
        z = p["z"].copy()
        cone = model.cones[0]
        z[cone.index] = -z[cone.index]  # -z leaves the dual cone
        result = audit(model, p["x"], p["y"], z)
        self.assertGreater(result.dual_cone_residual, 0.0)

    def test_affine_cone_point(self):
        # minimize t subject to (t, x1, x2) = (t, 3, 4) in SOC via G x + h, x = (t, a, b),
        # with a = 3 and b = 4 fixed: optimum t = 5.
        G = sp.identity(3, format="csr")
        model = Model(A=sp.csr_matrix((0, 3)), row_lower=[], row_upper=[],
                      col_lower=[-np.inf, 3.0, 4.0], col_upper=[np.inf, 3.0, 4.0],
                      c=[1.0, 0.0, 0.0], G=G, h=np.zeros(3), affine=[Cone("SOC", 3)])
        x = np.array([5.0, 3.0, 4.0])
        # stationarity: c + z + G'w = 0 with -w in SOC, complementary: w = -(1, -0.6, -0.8)
        w = np.array([-1.0, 0.6, 0.8])
        z = -(model.c + w)
        result = audit(model, x, np.zeros(0), z, w)
        self.assertLess(result.max_measure(), 1e-15)
        self.assertAlmostEqual(result.dual_objective, 5.0)


class Cones(unittest.TestCase):
    def test_distances(self):
        self.assertEqual(cone_distance(Cone("SOC", 3), [5.0, 3.0, 4.0]), 0.0)
        self.assertAlmostEqual(cone_distance(Cone("SOC", 3), [0.0, 3.0, 4.0]), 5.0 / math.sqrt(2))
        self.assertAlmostEqual(cone_distance(Cone("SOC", 2), [-1.0, 0.0]), 1.0)
        self.assertEqual(cone_distance(Cone("RSOC", 3), [1.0, 0.5, 1.0]), 0.0)
        self.assertGreater(cone_distance(Cone("RSOC", 3), [1.0, 0.4, 1.0]), 0.0)
        # PSD svec (row-major lower, sqrt2 off-diagonal) of [[1, 2], [2, 1]]: eigenvalues 3, -1
        self.assertAlmostEqual(cone_distance(Cone("PSD", 3, order=2), [1.0, 2 * math.sqrt(2), 1.0]), 1.0)
        self.assertEqual(cone_distance(Cone("NONNEGATIVE", 2), [1.0, 0.0]), 0.0)
        # EXP (x, y, z): y exp(x/y) <= z; (0, 1, 1) is on its boundary, (1, 1, 1) outside
        self.assertEqual(cone_distance(Cone("EXP", 3), [0.0, 1.0, 1.0]), 0.0)
        self.assertGreater(cone_distance(Cone("EXP", 3), [1.0, 1.0, 1.0]), 0.0)
        # POW(1/2) (x, y, z): sqrt(xy) >= |z|; its dual scales by (1/alpha, 1/(1-alpha), 1)
        self.assertEqual(cone_distance(Cone("POW", 3, alpha=0.5), [4.0, 1.0, -2.0]), 0.0)
        self.assertEqual(cone_distance(Cone("POW", 3, alpha=0.5), [2.0, 0.5, 2.0], dual=True),
                         0.0)
        self.assertGreater(cone_distance(Cone("POW", 3, alpha=0.5), [2.0, 0.5, 2.0]), 0.0)

    def test_exp_pow_points(self):
        # the face {x <= 0, y = 0, z >= 0} of EXP and its dual's {u = 0, v >= 0, w >= 0}
        self.assertTrue(in_exp((-1.0, 0.0, 2.0)) and not in_exp((1.0, 0.0, 2.0)))
        self.assertTrue(in_exp_dual((0.0, 1.0, 1.0)) and not in_exp_dual((1.0, 1.0, 1.0)))
        # (-1, 0, e^-1): -u exp(v/u) = 1 <= e w = 1, on the dual boundary
        self.assertTrue(in_exp_dual((-1.0, 0.0, math.exp(-1.0) * (1 + 1e-15))))
        self.assertFalse(in_exp_dual((-1.0, 0.0, 0.9 * math.exp(-1.0))))
        np.testing.assert_array_equal(project_exp([0.0, 0.0, 0.0]), np.zeros(3))
        np.testing.assert_allclose(project_exp([-2.0, -1.0, 3.0]), [-2.0, 0.0, 3.0])
        np.testing.assert_allclose(project_pow([-1.0, 2.0, 0.0], 0.3), [0.0, 2.0, 0.0])
        self.assertTrue(in_pow((1.0, 1.0, -1.0), 0.4) and not in_pow((1.0, 1.0, 1.1), 0.4))
        self.assertTrue(in_pow_dual((0.4, 0.6, 1.0), 0.4))

    def test_relative_difference(self):
        self.assertEqual(relative_difference(101.0, 100.0), 0.01)
        self.assertEqual(relative_difference(0.5, 0.0), 0.5)
        self.assertTrue(math.isnan(relative_difference(None, 1.0)))



def _brute_boundary(v, surface, ranges, candidates):
    """min |v - p| over p = surface(s, t) on a grid of ``ranges``, polished by Nelder-Mead
    from the three best grid points, and over the explicit ``candidates``."""
    from scipy.optimize import minimize

    def squared(point):
        return float(np.sum((surface(*point) - v) ** 2))

    grid = [(s, t) for s in np.linspace(*ranges[0], 45) for t in np.linspace(*ranges[1], 35)]
    best = min(float(np.linalg.norm(v - c)) for c in candidates)
    for _, start in sorted((squared(g), g) for g in grid)[:3]:
        result = minimize(squared, start, method="Nelder-Mead",
                          options={"xatol": 1e-12, "fatol": 1e-18, "maxiter": 4000})
        best = min(best, math.sqrt(result.fun))
    return best


class ExpPowProjections(unittest.TestCase):
    """The EXP and POW projections against brute force over a parametrization of the cone
    boundary, the Moreau conditions, and the dual distances (Moreau) against brute force over
    the dual cone's boundary."""

    def points(self, seed, count=10):
        rng = np.random.default_rng(seed)
        return [rng.normal(size=3) * rng.choice([0.01, 1.0, 100.0]) for _ in range(count)]

    def check_projection(self, cone, v, p):
        """Moreau: p in K, p - v in K*, p orthogonal to v - p (to rounding)."""
        scale = 1.0 + float(np.linalg.norm(v))
        self.assertLess(cone_distance(cone, p), 1e-12 * scale)
        self.assertLess(cone_distance(cone, p - v, dual=True), 1e-9 * scale)
        self.assertLess(abs(float(p @ (v - p))), 1e-9 * scale * scale)

    def test_exp(self):
        cone = Cone("EXP", 3)
        for v in self.points(11):
            p = project_exp(v)
            self.check_projection(cone, v, p)
            brute = 0.0 if in_exp(v) else _brute_boundary(
                v, lambda rho, t: math.exp(t) * np.array([rho, 1.0, math.exp(rho)]),
                [(-15.0, 6.0), (-14.0, 6.0)],
                [np.zeros(3), np.array([min(v[0], 0.0), 0.0, max(v[2], 0.0)])])
            scale = 1.0 + float(np.linalg.norm(v))
            self.assertAlmostEqual(cone_distance(cone, v), brute, delta=1e-7 * scale)
            # dual: boundary (-s, s r, s e^(-r-1)), s > 0, and the face {0} x R+ x R+
            brute_dual = 0.0 if in_exp_dual(v) else _brute_boundary(
                v, lambda r, t: math.exp(t) * np.array([-1.0, r, math.exp(-r - 1.0)]),
                [(-6.0, 15.0), (-14.0, 6.0)],
                [np.zeros(3), np.array([0.0, max(v[1], 0.0), max(v[2], 0.0)])])
            self.assertAlmostEqual(cone_distance(cone, v, dual=True), brute_dual,
                                   delta=1e-7 * scale)

    def test_pow(self):
        rng = np.random.default_rng(5)
        for v in self.points(12):
            alpha = float(rng.uniform(0.05, 0.95))
            cone = Cone("POW", 3, alpha=alpha)
            p = project_pow(v, alpha)
            self.check_projection(cone, v, p)
            sign = 1.0 if v[2] >= 0 else -1.0
            corners = [np.zeros(3), np.array([max(v[0], 0.0), max(v[1], 0.0), 0.0])]
            brute = 0.0 if in_pow(v, alpha) else _brute_boundary(
                v, lambda s, t: np.array([math.exp(s), math.exp(t),
                                          sign * math.exp(alpha * s + (1 - alpha) * t)]),
                [(-14.0, 6.0), (-14.0, 6.0)], corners)
            scale = 1.0 + float(np.linalg.norm(v))
            self.assertAlmostEqual(cone_distance(cone, v), brute, delta=1e-7 * scale)
            brute_dual = 0.0 if in_pow_dual(v, alpha) else _brute_boundary(
                v, lambda s, t: np.array([math.exp(s), math.exp(t), sign * math.exp(
                    alpha * (s - math.log(alpha)) + (1 - alpha) * (t - math.log(1 - alpha)))]),
                [(-14.0, 6.0), (-14.0, 6.0)], corners)
            self.assertAlmostEqual(cone_distance(cone, v, dual=True), brute_dual,
                                   delta=1e-7 * scale)

    def test_audit_of_exp_and_pow_normals(self):
        """-z on EXP and POW members is checked against the dual cones, not the cones."""
        A = sp.csr_matrix((0, 3))
        free = np.full(3, np.inf)
        for cone, x, z in [
            # x = 0 with -z = (-1, -1, 1) on the boundary of EXP* (-u e^(v/u) = e = e w),
            # outside EXP (y < 0)
            (Cone("EXP", 3, index=np.arange(3)), np.zeros(3), np.array([1.0, 1.0, -1.0])),
            (Cone("POW", 3, index=np.arange(3), alpha=0.5), np.zeros(3),
             np.array([-2.0, -0.5, -2.0])),
        ]:
            model = Model(A=A, row_lower=[], row_upper=[], col_lower=-free, col_upper=free,
                          c=-z, cones=[cone])
            self.assertEqual(audit(model, x, np.zeros(0), z).dual_cone_residual, 0.0)
            # the same normals are outside the primal cones: a self-dual check would fail
            self.assertGreater(cone_distance(cone, -z), 0.0)


if __name__ == "__main__":
    unittest.main()
