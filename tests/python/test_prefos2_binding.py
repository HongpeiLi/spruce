# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""The PreFOS 2 binding against include/PreFOS/PreFOS.h, and its behaviour without the
library. Library round trips run when the library exports the presolve API."""

from __future__ import annotations

import ctypes as ct
import ctypes.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

import header_probe  # noqa: E402
import prefos2  # noqa: E402
from audit import audit  # noqa: E402
from models import Cone, Model, planted_conic, planted_lp, planted_qp, tiny_lp  # noqa: E402
from oracles import PreFOS2Oracle, run_pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HEADER = ROOT / "include" / "PreFOS" / "PreFOS.h"


class HeaderText(unittest.TestCase):
    """Parsed from the header text; needs no compiler."""

    @classmethod
    def setUpClass(cls):
        cls.text = HEADER.read_text()

    def test_struct_fields_in_order(self):
        fields = header_probe.struct_fields(self.text)
        for name, py_type in prefos2.STRUCTS.items():
            self.assertEqual([f for f, _ in py_type._fields_], fields[name], name)
        self.assertEqual(set(fields), set(prefos2.STRUCTS))

    def test_enum_values(self):
        parsed = header_probe.enums(self.text)
        self.assertEqual(set(parsed), set(prefos2.ENUMS))
        for name, (py_enum, prefix) in prefos2.ENUMS.items():
            expected = {key[len(prefix):]: value for key, value in parsed[name].items()}
            self.assertEqual({m.name: m.value for m in py_enum}, expected, name)

    def test_functions(self):
        parsed = header_probe.prototypes(self.text)
        self.assertEqual(set(parsed), set(prefos2.FUNCTIONS))
        for name, (_, argtypes) in prefos2.FUNCTIONS.items():
            self.assertEqual(len(argtypes), parsed[name], name)


@unittest.skipIf(header_probe.find_compiler() is None, "no C compiler for the layout probe")
class CompiledLayout(unittest.TestCase):
    def test_sizes_and_offsets(self):
        probed = header_probe.probe_layout(prefos2.STRUCTS, ["PreFOS/PreFOS.h"],
                                           [str(ROOT / "include")])
        bound = header_probe.ctypes_layout(prefos2.STRUCTS)
        self.assertEqual(set(probed), set(bound))
        mismatches = {key: (probed[key], bound[key]) for key in probed if probed[key] != bound[key]}
        self.assertEqual(mismatches, {})

    def test_known_x86_64_sizes(self):
        if ct.sizeof(ct.c_void_p) != 8:
            self.skipTest("LP64 only")
        sizes = {name: ct.sizeof(t) for name, t in prefos2.STRUCTS.items()}
        self.assertEqual(sizes, {"PreFOSSparse": 40, "PreFOSCone": 32, "PreFOSProblem": 264,
                                 "PreFOSFreeReport": 64, "PreFOSRequest": 32,
                                 "PreFOSPoint": 32, "PreFOSPointView": 32,
                                 "PreFOSResiduals": 64, "PreFOSFace": 24})


def assert_models_equal(case, a, b):
    case.assertEqual((a.m, a.n), (b.m, b.n))
    case.assertEqual((a.A != b.A).nnz, 0)
    for name in ("row_lower", "row_upper", "col_lower", "col_upper", "c"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    case.assertEqual(a.c0, b.c0)
    for name in ("Q", "R", "G"):
        x, y = getattr(a, name), getattr(b, name)
        case.assertEqual(x is None, y is None, name)
        if x is not None:
            case.assertEqual(abs(x - y).sum(), 0.0, name)
    for name in ("D", "h"):
        x, y = getattr(a, name), getattr(b, name)
        case.assertEqual(x is None, y is None, name)
        if x is not None:
            np.testing.assert_array_equal(x, y)
    for left, right in ((a.cones, b.cones), (a.affine, b.affine)):
        case.assertEqual(len(left), len(right))
        for p, q in zip(left, right):
            case.assertEqual((p.type, p.dim, p.order, p.alpha), (q.type, q.dim, q.order, q.alpha))
            if p.index is None:
                case.assertIsNone(q.index)
            else:
                np.testing.assert_array_equal(p.index, q.index)


class ProblemRoundTrip(unittest.TestCase):
    """Problem (Model -> PreFOSProblem) and read_problem (back), without the library."""

    def check(self, model):
        problem = prefos2.Problem(model)
        assert_models_equal(self, model, prefos2.read_problem(problem.struct))
        assert_models_equal(self, model, prefos2.read_problem(problem.pointer))

    def test_lp(self):
        self.check(planted_lp(3))
        self.check(tiny_lp())

    def test_qp_with_q_and_r(self):
        self.check(planted_qp(1, form="Q"))
        model = planted_qp(2, form="R")
        self.check(model.replace(Q=planted_qp(2, form="Q").Q))

    def test_cones_and_affine_cones(self):
        self.check(planted_conic(4))
        G = sp.csr_matrix(np.array([[1.0, 0, 2], [0, 1, 0], [3, 0, 0], [0, 0, 1], [1, 1, 0],
                                    [0, 2, 0]]))
        model = Model(A=sp.csr_matrix((0, 3)), row_lower=[], row_upper=[], col_lower=[0, 0, 0],
                      col_upper=[1, 1, 1], c=[1.0, 2, 3], G=G,
                      h=[1.0, 0, 0, 2, 0, 1],
                      affine=[Cone("SOC", 3), Cone("PSD", 3, order=2)])
        self.check(model)

    def test_upper_triangle_and_types(self):
        model = planted_qp(5, form="Q")
        problem = prefos2.Problem(model)
        s = problem.struct
        self.assertEqual((s.n, s.A.rows, s.A.cols, s.A.nnz), (model.n, model.m, model.n, model.nnz))
        upper = sp.triu(model.Q)
        self.assertEqual(s.Q.nnz, upper.nnz)
        cols = np.ctypeslib.as_array(s.Q.col, shape=(s.Q.nnz,))
        starts = np.ctypeslib.as_array(s.Q.row_start, shape=(s.Q.rows + 1,))
        rows = np.repeat(np.arange(s.Q.rows), np.diff(starts))
        self.assertTrue(np.all(cols >= rows))
        self.assertEqual(s.R.rows, 0)
        self.assertEqual(s.G.rows, 0)
        self.assertFalse(bool(s.cones))

    def test_absent_rows(self):
        model = Model(A=sp.csr_matrix((0, 2)), row_lower=[], row_upper=[], col_lower=[0, 0],
                      col_upper=[1, 1], c=[1.0, -1.0])
        problem = prefos2.Problem(model)
        self.assertEqual((problem.struct.A.rows, problem.struct.A.cols), (0, 2))
        self.check(model)


class WithoutLibrary(unittest.TestCase):
    def test_missing_file(self):
        library = prefos2.Library("/nonexistent/libPreFOS.so")
        self.assertFalse(library.available)
        self.assertFalse(library.complete)
        self.assertIn("cannot load", library.reason())
        self.assertEqual(set(library.missing), set(prefos2.FUNCTIONS))
        with self.assertRaises(prefos2.PreFOS2Unavailable):
            prefos2.Presolver(library, tiny_lp())
        with self.assertRaises(prefos2.PreFOS2Unavailable):
            prefos2.evaluate(library, tiny_lp(), x=np.zeros(5))
        self.assertEqual(library.status_string(3), "INVALID")

    def test_library_without_symbols(self):
        path = ctypes.util.find_library("m")
        if path is None:
            self.skipTest("no libm to stand in for a library without the API")
        library = prefos2.Library(path)
        self.assertIsNone(library.error)
        self.assertFalse(library.available)
        self.assertEqual(set(library.missing), set(prefos2.FUNCTIONS))
        self.assertIn("lacks", library.reason())

    def test_environment_variable(self):
        saved = os.environ.get("PREFOS2_LIB")
        os.environ["PREFOS2_LIB"] = "/nonexistent/from-env.so"
        try:
            self.assertEqual(prefos2.Library().path, "/nonexistent/from-env.so")
        finally:
            if saved is None:
                del os.environ["PREFOS2_LIB"]
            else:
                os.environ["PREFOS2_LIB"] = saved

    def test_pipeline_records_unavailable(self):
        record = run_pipeline(PreFOS2Oracle("ipm", "/nonexistent/libPreFOS.so"), tiny_lp(),
                              reference={"status": "optimal", "objective": 4.0})
        self.assertEqual(record["outcome"], "unavailable")


LIBRARY = prefos2.Library()


@unittest.skipUnless(LIBRARY.available, f"PreFOS 2 presolve API unavailable: {LIBRARY.reason()}")
class WithLibrary(unittest.TestCase):
    """End-to-end on small LPs through the real library (skipped until it exists)."""

    def test_round_trip_tiny_and_planted(self):
        for preset in ("ipm", "fo"):
            oracle = PreFOS2Oracle(preset)
            for model in [tiny_lp()] + [planted_lp(seed) for seed in range(3)]:
                record = run_pipeline(oracle, model)
                self.assertEqual(record["outcome"], "pass", (preset, model.name, record.get("error")))

    def test_reduced_problem_reads_back(self):
        model = planted_lp(7)
        with prefos2.Presolver(LIBRARY, model, prefos2.Preset.IPM) as presolver:
            self.assertEqual(presolver.presolve(), prefos2.Status.OK)
            reduced = presolver.reduced()
            self.assertLessEqual(reduced.n, model.n)
            self.assertLessEqual(reduced.m, model.m)
            self.assertTrue(reduced.is_lp)


@unittest.skipUnless(LIBRARY.has("prefos_evaluate"), "prefos_evaluate not in the library yet")
class EvaluateAgainstAudit(unittest.TestCase):
    """prefos_evaluate cross-checked with audit.py (activates when the symbol appears)."""

    def test_planted_points(self):
        for model in [tiny_lp(), planted_lp(1), planted_qp(2, form="R"), planted_conic(3)]:
            p = model.planted
            ours = audit(model, p["x"], p["y"], p["z"])
            theirs = prefos2.evaluate(LIBRARY, model, x=p["x"], y=p["y"], z=p["z"])
            self.assertAlmostEqual(theirs["primal_objective"], ours.primal_objective, delta=1e-9)
            self.assertAlmostEqual(theirs["dual_objective"], ours.dual_objective, delta=1e-9)
            for name in ("objective_gap", "primal_residual", "dual_residual",
                         "dual_cone_residual", "complementarity"):
                self.assertLess(theirs[name], 1e-12, (model.name, name))

    def test_perturbed_point_objectives(self):
        model = planted_lp(4)
        p = model.planted
        x = p["x"] + 0.01
        ours = audit(model, x, p["y"], p["z"])
        theirs = prefos2.evaluate(LIBRARY, model, x=x, y=p["y"], z=p["z"])
        self.assertAlmostEqual(theirs["primal_objective"], ours.primal_objective, delta=1e-9)
        self.assertGreater(theirs["primal_residual"], 0.0)


if __name__ == "__main__":
    unittest.main()
