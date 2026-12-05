# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""HiGHS' dual signs mapped to the PreFOS 2 convention, checked by the audit.

Every case solves a model whose optimal value is known (planted KKT point) and requires
the mapped point to pass the audit: minimization and maximization, LP and QP, models
passed in memory and read from MPS files."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit import audit  # noqa: E402
from models import Model, load_mps, planted_conic, planted_lp, planted_qp, tiny_lp, write_mps  # noqa: E402
from solve import highs_duals_to_prefos, solve_clarabel, solve_highs, solve_highs_file  # noqa: E402
from test_models import drop_free_rows  # noqa: E402

LP_TOLERANCE = 1e-9
QP_TOLERANCE = 1e-6  # HiGHS' QP solver stops at about 1e-7


def check(case, model, solution, tolerance, label):
    case.assertEqual(solution.status, "optimal", label)
    result = audit(model, solution.x, solution.y, solution.z, solution.affine_z)
    case.assertLess(result.max_measure(), tolerance, (label, result.measures()))
    expected = model.planted["objective"]
    case.assertLess(abs(solution.objective - expected), tolerance * max(1.0, abs(expected)), label)
    case.assertLess(abs(model.objective(solution.x) - expected),
                    tolerance * max(1.0, abs(expected)), label)
    return result


class ExplicitSigns(unittest.TestCase):
    """minimize x1 + 2 x2 s.t. x1 + x2 >= 1, 0 <= x1 <= 0.5, 0 <= x2: the row is at its
    lower side (y <= 0) and x1 at its upper bound (z1 >= 0)."""

    def setUp(self):
        self.model = Model(A=sp.csr_matrix([[1.0, 1.0]]), row_lower=[1.0], row_upper=[np.inf],
                           col_lower=[0.0, 0.0], col_upper=[0.5, 10.0], c=[1.0, 2.0])

    def test_both_senses(self):
        for maximize in (False, True):
            solution = solve_highs(self.model, maximize=maximize)
            np.testing.assert_allclose(solution.x, [0.5, 0.5])
            np.testing.assert_allclose(solution.y, [-2.0])
            np.testing.assert_allclose(solution.z, [1.0, 0.0], atol=1e-15)
            self.assertAlmostEqual(solution.objective, 1.5)

    def test_mapping_function(self):
        # HiGHS minimization reports row_dual = 2, col_dual = (-1, 0) here
        y, z = highs_duals_to_prefos([2.0], [-1.0, 0.0], maximize=False)
        np.testing.assert_array_equal(y, [-2.0])
        np.testing.assert_array_equal(z, [1.0, -0.0])
        # and for maximizing -f: row_dual = -2, col_dual = (1, 0)
        y, z = highs_duals_to_prefos([-2.0], [1.0, 0.0], maximize=True)
        np.testing.assert_array_equal(y, [-2.0])
        np.testing.assert_array_equal(z, [1.0, 0.0])


class InMemory(unittest.TestCase):
    def test_lp_min_and_max(self):
        for seed in range(6):
            model = planted_lp(seed)
            for maximize in (False, True):
                check(self, model, solve_highs(model, maximize=maximize), LP_TOLERANCE,
                      (model.name, maximize))

    def test_lp_without_presolve_and_with_ipm(self):
        model = planted_lp(3)
        check(self, model, solve_highs(model, presolve="off"), LP_TOLERANCE, "no presolve")
        check(self, model, solve_highs(model, solver="ipm"), 1e-7, "ipm")

    def test_qp_min_and_max(self):
        for seed in range(3):
            for form in ("Q", "R"):
                model = planted_qp(seed, form=form)
                for maximize in (False, True):
                    check(self, model, solve_highs(model, maximize=maximize), QP_TOLERANCE,
                          (model.name, maximize))

    def test_tiny_lp(self):
        model = tiny_lp()
        check(self, model, solve_highs(model), LP_TOLERANCE, "tiny")

    def test_statuses(self):
        self.assertEqual(solve_highs(planted_lp(1, kind="infeasible")).status, "infeasible")
        self.assertIn(solve_highs(planted_lp(1, kind="unbounded")).status,
                      ("unbounded", "infeasible_or_unbounded"))

    def test_no_columns(self):
        empty = Model(A=sp.csr_matrix((2, 0)), row_lower=[-1.0, 0.0], row_upper=[1.0, 0.0],
                      col_lower=[], col_upper=[], c=[], c0=3.0)
        solution = solve_highs(empty)
        self.assertEqual((solution.status, solution.objective), ("optimal", 3.0))
        bad = empty.replace(row_lower=[1.0, 0.0], row_upper=[2.0, 0.0])
        self.assertEqual(solve_highs(bad).status, "infeasible")


class FromFiles(unittest.TestCase):
    """HiGHS reads the file in its own sense (OBJSENSE MAX for maximize=True); the point
    is audited on load_mps' minimization form."""

    def test_lp_and_qp_files(self):
        with tempfile.TemporaryDirectory() as directory:
            cases = [(drop_free_rows(planted_lp(seed)), LP_TOLERANCE) for seed in range(4)]
            cases += [(drop_free_rows(planted_qp(seed, form="Q")), QP_TOLERANCE) for seed in range(2)]
            for model, tolerance in cases:
                for maximize in (False, True):
                    path = Path(directory) / f"{model.name}-{int(maximize)}.mps"
                    write_mps(model, path, maximize=maximize)
                    loaded = load_mps(path)
                    loaded.planted = model.planted
                    self.assertEqual(loaded.objective_sign, -1.0 if maximize else 1.0)
                    check(self, loaded, solve_highs_file(path), tolerance, (model.name, maximize))


class Clarabel(unittest.TestCase):
    def test_conic_and_qp(self):
        for seed in range(4):
            model = planted_conic(seed)
            check(self, model, solve_clarabel(model), 1e-7, model.name)
        model = planted_qp(1, form="R")
        check(self, model, solve_clarabel(model), 1e-7, model.name)
        model = planted_lp(2)
        check(self, model, solve_clarabel(model), 1e-7, model.name)


if __name__ == "__main__":
    unittest.main()
