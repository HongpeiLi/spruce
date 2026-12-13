# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Model loading (MPS through HiGHS) and the seeded generators."""

from __future__ import annotations

import gzip
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit import audit  # noqa: E402
from models import (Cone, Model, data_path, load_mps, planted_conic,  # noqa: E402
                    planted_lp, planted_qp, read_model_list, tiny_lp, write_mps)

INF = np.inf

HAND_WRITTEN = """NAME          TESTMPS
OBJSENSE
    MAX
ROWS
 N  COST
 L  LIM1
 G  LIM2
 E  MYEQN
 E  MYEQN2
COLUMNS
    X1        COST         1.0   LIM1         1.0
    X1        LIM2         1.0
    X2        COST         2.0   LIM1         1.0
    X2        MYEQN       -1.0
    X3        COST        -1.0   MYEQN        1.0
    X3        MYEQN2       1.0
    X4        COST         1.0   MYEQN2       1.0
RHS
    RHS       COST        -2.5
    RHS       LIM1         4.0   LIM2         1.0
    RHS       MYEQN        7.0   MYEQN2       3.0
RANGES
    RNG       LIM1         2.5   LIM2         3.0
    RNG       MYEQN        2.0   MYEQN2      -1.5
BOUNDS
 UP BND       X1           4.0
 MI BND       X2
 UP BND       X2           1.0
 FR BND       X3
 FX BND       X4           2.0
 UP BND       X5           1e30
ENDATA
"""


def drop_free_rows(model):
    """HiGHS drops free (N) rows when it reads MPS; remove them before a round trip."""
    keep = np.isfinite(model.row_lower) | np.isfinite(model.row_upper)
    planted = dict(model.planted)
    planted["y"] = planted["y"][keep]
    return model.replace(A=model.A[keep], row_lower=model.row_lower[keep],
                         row_upper=model.row_upper[keep], planted=planted)


class MPS(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_hand_written_maximization(self):
        text = HAND_WRITTEN.replace(" UP BND       X5           1e30\n", "")
        (self.path / "t.mps").write_text(text)
        with gzip.open(self.path / "t.mps.gz", "wt") as handle:
            handle.write(text)
        for name in ("t.mps", "t.mps.gz"):
            model = load_mps(self.path / name)
            self.assertEqual(model.name, "t")
            self.assertEqual(model.objective_sign, -1.0)
            # maximize x1 + 2x2 - x3 + x4 + 2.5 (the objective RHS is minus the constant)
            np.testing.assert_array_equal(model.c, [-1.0, -2.0, 1.0, -1.0])
            self.assertEqual(model.c0, -2.5)
            # L: [rhs - |R|, rhs]; G: [rhs, rhs + |R|]; E: R > 0 [rhs, rhs + R], R < 0 [rhs + R, rhs]
            np.testing.assert_array_equal(model.row_lower, [1.5, 1.0, 7.0, 1.5])
            np.testing.assert_array_equal(model.row_upper, [4.0, 4.0, 9.0, 3.0])
            np.testing.assert_array_equal(model.col_lower, [0.0, -INF, -INF, 2.0])
            np.testing.assert_array_equal(model.col_upper, [4.0, 1.0, INF, 2.0])
            np.testing.assert_array_equal(model.A.toarray(), [[1, 1, 0, 0], [1, 0, 0, 0],
                                                              [0, -1, 1, 0], [0, 0, 1, 1]])
            self.assertTrue(model.is_lp)

    def test_infinite_bounds_mapped(self):
        text = HAND_WRITTEN.replace("    X4        COST         1.0   MYEQN2       1.0\n",
                                    "    X4        COST         1.0   MYEQN2       1.0\n"
                                    "    X5        COST         1.0   LIM2         1.0\n")
        (self.path / "u.mps").write_text(text)
        model = load_mps(self.path / "u.mps")
        self.assertEqual(model.col_upper[4], INF)

    def test_round_trip_min_and_max(self):
        for seed in range(3):
            model = drop_free_rows(planted_lp(seed))
            for maximize in (False, True):
                path = self.path / f"m{seed}{int(maximize)}.mps"
                write_mps(model, path, maximize=maximize)
                loaded = load_mps(path)
                self.assertEqual(loaded.objective_sign, -1.0 if maximize else 1.0)
                self.assertEqual(loaded.size(), model.size())
                self.assertEqual(abs(loaded.A - model.A).sum(), 0.0)
                np.testing.assert_array_equal(loaded.c, model.c)
                self.assertEqual(loaded.c0, model.c0)
                for name in ("row_lower", "row_upper", "col_lower", "col_upper"):
                    np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))

    def test_quadratic_objective(self):
        model = planted_qp(1, form="Q")
        model = drop_free_rows(model)
        for maximize in (False, True):
            path = self.path / f"q{int(maximize)}.mps"
            write_mps(model, path, maximize=maximize)
            loaded = load_mps(path)
            self.assertIsNotNone(loaded.Q)
            self.assertAlmostEqual(abs(loaded.Q - model.Q).sum(), 0.0)
            np.testing.assert_array_equal(loaded.c, model.c)

    def test_list_file(self):
        (self.path / "a.mps").write_text("")
        list_file = self.path / "list.txt"
        list_file.write_text("# Copyright header\n\n/abs/x.mps.gz\na.mps  # trailing\n")
        self.assertEqual(read_model_list(list_file), [Path("/abs/x.mps.gz"), self.path / "a.mps"])

    def test_data_root(self):
        copy = self.path / "projects" / "corpus" / "x.mps.gz"
        copy.parent.mkdir(parents=True)
        copy.write_text("")
        saved = os.environ.get("PREFOS_DATA_ROOT")
        os.environ["PREFOS_DATA_ROOT"] = str(self.path)
        try:
            self.assertEqual(data_path("/projects/corpus/x.mps.gz"), copy)
            missing = Path("/projects/corpus/y.mps.gz")
            self.assertEqual(data_path(missing), missing)
            self.assertEqual(data_path(copy), copy)
        finally:
            if saved is None:
                del os.environ["PREFOS_DATA_ROOT"]
            else:
                os.environ["PREFOS_DATA_ROOT"] = saved


class Generators(unittest.TestCase):
    def test_seeded(self):
        a, b = planted_lp(11), planted_lp(11)
        self.assertEqual(abs(a.A - b.A).sum(), 0.0)
        np.testing.assert_array_equal(a.c, b.c)
        self.assertNotEqual(planted_lp(12).A.nnz, 0)

    def test_planted_points_are_exact_kkt_points(self):
        models = [tiny_lp()]
        models += [planted_lp(seed) for seed in range(8)]
        models += [planted_lp(seed, structure=False) for seed in range(3)]
        models += [planted_qp(seed, form=form) for seed in range(4) for form in ("Q", "R")]
        models += [planted_conic(seed) for seed in range(6)]
        for model in models:
            p = model.planted
            result = audit(model, p["x"], p["y"], p["z"])
            self.assertEqual(result.max_measure(), 0.0, model.name)
            self.assertEqual(result.primal_objective, p["objective"])

    def test_structure_present(self):
        model = planted_lp(5, m=40, n=60)
        A = model.A.tocsr()
        row_counts = np.diff(A.indptr)
        col_counts = np.diff(A.tocsc().indptr)
        self.assertIn(0, row_counts)
        self.assertIn(1, row_counts)
        self.assertIn(0, col_counts)
        self.assertIn(1, col_counts)
        self.assertTrue(np.any(model.col_lower == model.col_upper))
        self.assertTrue(np.any(np.isinf(model.col_lower) & np.isinf(model.col_upper)))

    def test_kinds(self):
        self.assertEqual(planted_lp(1, kind="infeasible").planted["status"], "infeasible")
        unbounded = planted_lp(1, kind="unbounded")
        self.assertEqual(unbounded.planted["status"], "unbounded")
        self.assertEqual(unbounded.c[-1], -1.0)
        self.assertEqual(unbounded.A.tocsc()[:, -1].nnz, 0)
        with self.assertRaises(ValueError):
            planted_lp(1, kind="nonsense")

    def test_conic_members_are_free(self):
        model = planted_conic(2)
        for cone in model.cones:
            self.assertTrue(np.all(np.isinf(model.col_lower[cone.index])))
            self.assertTrue(np.all(np.isinf(model.col_upper[cone.index])))


class ModelValidation(unittest.TestCase):
    def test_canonical_storage(self):
        A = sp.coo_matrix(([1.0, 2.0, 0.0], ([0, 0, 1], [1, 1, 0])), shape=(2, 2))
        model = Model(A=A, row_lower=[-1e30, 0], row_upper=[1e20, 1], col_lower=[0, 0],
                      col_upper=[1, 1], c=[1, 1])
        self.assertEqual(model.A.nnz, 1)
        self.assertEqual(model.A[0, 1], 3.0)
        self.assertEqual(model.row_lower[0], -INF)
        self.assertEqual(model.row_upper[0], INF)

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            Model(A=sp.csr_matrix((2, 2)), row_lower=[0], row_upper=[1, 1], col_lower=[0, 0],
                  col_upper=[1, 1], c=[1, 1])
        with self.assertRaises(ValueError):
            Cone("PSD", 4, order=2)
        with self.assertRaises(ValueError):
            Cone("SOC", 3, index=[0, 1])


if __name__ == "__main__":
    unittest.main()
