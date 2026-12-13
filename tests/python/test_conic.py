# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Conic models: the CBF, SDPA and SOS readers on small models with known optima (solved
with Clarabel), EXP and POW cones in the solve, the cone sizes, ChainSDP's audit, and the
conic pipeline through PreFOS v1 and PreFOS 2."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import prefos2  # noqa: E402
import prefos_v1  # noqa: E402
from audit import (audit, certificate_passes, chainsdp_audit, chainsdp_form,  # noqa: E402
                   farkas_audit, ray_audit)
from models import (CERTIFICATE_CONES, Cone, Model, Unsupported,  # noqa: E402
                    data_path, load_model, model_name, planted_conic,
                    planted_conic_certificate, read_cbf, read_sdpa, read_sos_npz, svec_index)
from oracles import NoPresolve, PreFOS2Oracle, PreFOSv1Oracle, run_pipeline  # noqa: E402
import run_corpus  # noqa: E402
from solve import psd_load, solve_clarabel, solve_model  # noqa: E402

V1_LIB = os.environ.get("PREFOS_V1_LIB") or prefos_v1.DEFAULT_LIBRARY
HAVE_V1 = os.path.exists(V1_LIB)
HAVE_PREFOS2 = prefos2.Library().available
TOLERANCE = 1e-6
THETA1 = data_path("/projects/p53143/tqd3850/datasets/sdplib/data/theta1.dat-s")


def cbf(text):
    """CBF text with one keyword or record per line (blank lines and indentation ignored)."""
    return "\n".join(line.strip() for line in text.strip().splitlines()) + "\n"


# Each case: (CBF text, the optimal value in the file's own sense). Hand-solved:
CASES = {
    # min t s.t. x1 + x2 = 2, t >= |(x1, x2)|: sqrt(2)
    "soc_var": (cbf("""
        VER
        1
        OBJSENSE
        MIN
        VAR
        3 1
        Q 3
        CON
        1 1
        L= 1
        OBJACOORD
        1
        0 1.0
        ACOORD
        2
        0 1 1.0
        0 2 1.0
        BCOORD
        1
        0 -2.0
        """), math.sqrt(2.0)),
    # min t s.t. (t, 1, 2) in QR: 2 t >= 4 -> 2 (an affine RSOC); a free row is dropped
    "rsoc_con": (cbf("""
        VER
        2
        OBJSENSE
        MIN
        VAR
        1 1
        F 1
        CON
        4 2
        QR 3
        F 1
        OBJACOORD
        1
        0 1.0
        ACOORD
        2
        0 0 1.0
        3 0 5.0
        BCOORD
        2
        1 1.0
        2 2.0
        """), 2.0),
    # min t s.t. (t, s, r) in EXP (t >= s exp(r/s)), s = 1, r = 1: e
    "exp_var": (cbf("""
        VER
        3
        OBJSENSE
        MIN
        VAR
        3 1
        EXP 3
        CON
        2 1
        L= 2
        OBJACOORD
        1
        0 1.0
        ACOORD
        2
        0 1 1.0
        1 2 1.0
        BCOORD
        2
        0 -1.0
        1 -1.0
        """), math.e),
    # min a s.t. (a, 0, -1) in EXP* (a >= -x3 e^-1 exp(x2/x3)): 1/e
    "exp_dual_con": (cbf("""
        VER
        3
        OBJSENSE
        MIN
        VAR
        1 1
        F 1
        CON
        3 1
        EXP* 3
        OBJACOORD
        1
        0 1.0
        ACOORD
        1
        0 0 1.0
        BCOORD
        1
        2 -1.0
        """), math.exp(-1.0)),
    # max x3 s.t. (x1, x2, x3) in POW(1, 1) (sqrt(x1 x2) >= |x3|), x1 = 4, x2 = 1: 2
    "pow_var": (cbf("""
        VER
        3
        OBJSENSE
        MAX
        POWCONES
        1 2
        2
        1.0
        1.0
        VAR
        3 1
        @0:POW 3
        CON
        2 1
        L= 2
        OBJACOORD
        1
        2 1.0
        ACOORD
        2
        0 0 1.0
        1 1 1.0
        BCOORD
        2
        0 -4.0
        1 -1.0
        """), 2.0),
    # max w s.t. (1/4, 3/4, w) in POW*(1, 3) ((4u)^(1/4) (4v/3)^(3/4) >= |w|): 1
    "pow_dual_con": (cbf("""
        VER
        3
        OBJSENSE
        MAX
        POW*CONES
        1 2
        2
        1.0
        3.0
        VAR
        1 1
        F 1
        CON
        3 1
        @0:POW* 3
        OBJACOORD
        1
        0 1.0
        ACOORD
        1
        2 0 1.0
        BCOORD
        2
        0 0.25
        1 0.75
        """), 1.0),
    # min <[[1, 2], [2, 3]], X> s.t. trace X = 1, X psd: the least eigenvalue 2 - sqrt(5)
    "psd_var": (cbf("""
        VER
        2
        OBJSENSE
        MIN
        PSDVAR
        1
        2
        VAR
        0 0
        CON
        1 1
        L= 1
        OBJFCOORD
        3
        0 0 0 1.0
        0 1 0 2.0
        0 1 1 3.0
        FCOORD
        2
        0 0 0 0 1.0
        0 0 1 1 1.0
        BCOORD
        1
        0 -1.0
        """), 2.0 - math.sqrt(5.0)),
    # max t s.t. [[1, t], [t, 4]] psd (HCOORD, DCOORD): 2; and x in Q 1 (x >= 0) with cost 1
    "psd_con": (cbf("""
        VER
        2
        OBJSENSE
        MAX
        VAR
        2 2
        F 1
        Q 1
        PSDCON
        1
        2
        OBJACOORD
        2
        0 1.0
        1 -1.0
        HCOORD
        1
        0 0 1 0 1.0
        DCOORD
        2
        0 0 0 1.0
        0 1 1 4.0
        """), 2.0),
    # dual cones on variables: min v1 s.t. (v1, 0, -1) in EXP*: 1/e; and min u3 s.t.
    # (u1, u2, u3) in POW*(1, 1), u1 = u2 = 1/2: (2 u1)^(1/2) (2 u2)^(1/2) = 1 >= |u3|: -1
    "dual_vars": (cbf("""
        VER
        3
        OBJSENSE
        MIN
        POW*CONES
        1 2
        2
        1.0
        1.0
        VAR
        6 2
        EXP* 3
        @0:POW* 3
        CON
        4 1
        L= 4
        OBJACOORD
        2
        0 1.0
        5 1.0
        ACOORD
        4
        0 1 1.0
        1 2 1.0
        2 3 1.0
        3 4 1.0
        BCOORD
        3
        1 1.0
        2 -0.5
        3 -0.5
        """), math.exp(-1.0) - 1.0),
}


def write_sos_model(path):
    """max t + u over X (2x2 psd), y (an order-1 block) and free t, u subject to
    2 X01 - t = 0 (the off-diagonal value counts twice), trace X = 2, y + u = 3:
    t <= 2 sqrt(X00 X11) <= 2, u <= 3, so the optimum is 5."""
    A = [(0, 0, 0, 1, 1.0), (1, 0, 0, 0, 1.0), (1, 0, 1, 1, 1.0), (2, 1, 0, 0, 1.0)]
    a = [(0, 0, -1.0), (2, 1, 1.0)]
    np.savez(path, A=np.array(A, dtype=float), a=np.array(a, dtype=float),
             b=np.array([0.0, 2.0, 3.0]), c=np.array([[1], [1]], dtype=np.uint8),
             tI_size=np.array([2, 1]))
    return path


class Readers(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def write(self, name, text):
        path = self.path / name
        path.write_text(text)
        return path

    def solve_and_check(self, model, optimum, label):
        solution = solve_clarabel(model, tolerance=1e-10)
        self.assertEqual(solution.status, "optimal", label)
        value = model.objective_sign * solution.objective
        self.assertAlmostEqual(value, optimum, delta=1e-7 * max(1.0, abs(optimum)), msg=label)
        result = audit(model, solution.x, solution.y, solution.z, solution.affine_z)
        self.assertLess(result.max_measure(), 1e-7, (label, result.measures()))
        return solution

    def test_cbf_known_optima(self):
        for name, (text, optimum) in CASES.items():
            model = read_cbf(self.write(f"{name}.cbf", text))
            self.assertEqual(model.name, name)
            self.solve_and_check(model, optimum, name)

    def test_cbf_structure(self):
        exp = read_cbf(self.write("e.cbf", CASES["exp_var"][0]))
        # CBF (t, s, r) is PreFOS 2's (x, y, z) = (r, s, t)
        self.assertEqual([c.type for c in exp.cones], ["EXP"])
        np.testing.assert_array_equal(exp.cones[0].index, [2, 1, 0])
        rsoc = read_cbf(self.write("r.cbf", CASES["rsoc_con"][0]))
        self.assertEqual(rsoc.meta["free_rows"], 1)
        self.assertEqual([c.type for c in rsoc.affine], ["RSOC"])
        np.testing.assert_array_equal(rsoc.h, [0.0, 1.0, 2.0])
        dual = read_cbf(self.write("d.cbf", CASES["exp_dual_con"][0]))
        # (g1, g2, g3) in EXP* -> PreFOS order (u, v, w) = (g3, g2, g1) -> (u - v, -u, w)
        np.testing.assert_array_equal(dual.G.toarray().ravel(), [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(dual.h, [-1.0, 1.0, 0.0])
        self.assertEqual(dual.meta["dual_cones"], 1)
        powv = read_cbf(self.write("p.cbf", CASES["pow_var"][0]))
        self.assertEqual((powv.cones[0].type, powv.cones[0].alpha), ("POW", 0.5))
        self.assertEqual(powv.objective_sign, -1.0)
        psd = read_cbf(self.write("s.cbf", CASES["psd_var"][0]))
        self.assertEqual((psd.cones[0].type, psd.cones[0].order, psd.n), ("PSD", 2, 3))
        # objective svec: (1, 2 sqrt2, 3); the trace row (1, 0, 1)
        np.testing.assert_allclose(psd.c, [1.0, 2.0 * math.sqrt(2.0), 3.0])
        np.testing.assert_array_equal(psd.A.toarray(), [[1.0, 0.0, 1.0]])
        con = read_cbf(self.write("c.cbf", CASES["psd_con"][0]))
        self.assertEqual(con.col_lower[1], 0.0)  # Q of dimension 1
        np.testing.assert_allclose(con.G.toarray(), [[0.0, 0.0], [math.sqrt(2.0), 0.0],
                                                     [0.0, 0.0]])
        np.testing.assert_allclose(con.h, [1.0, 0.0, 4.0])

    def test_cbf_unsupported(self):
        integer = CASES["soc_var"][0].replace("CON\n", "INT\n1\n0\nCON\n")
        with self.assertRaisesRegex(Unsupported, "integer"):
            read_cbf(self.write("i.cbf", integer))
        four = (CASES["pow_var"][0].replace("3 1\n@0:POW 3", "4 1\n@0:POW 4")
                .replace("2 1.0\nACOORD", "3 1.0\nACOORD"))
        with self.assertRaisesRegex(Unsupported, "dimension 4"):
            read_cbf(self.write("g.cbf", four))
        with self.assertRaisesRegex(Unsupported, "SVECPSD"):
            read_cbf(self.write("u.cbf", CASES["soc_var"][0].replace("Q 3", "SVECPSD 3")))

    def test_gzip_and_load_model(self):
        import gzip

        path = self.path / "soc.cbf.gz"
        with gzip.open(path, "wt") as handle:
            handle.write(CASES["soc_var"][0])
        model = load_model(path)
        self.assertEqual(model.name, "soc")
        self.assertEqual(model_name("theta1.dat-s"), "theta1")
        self.assertEqual(model_name("PushT_N_10.npz"), "PushT_N_10")

    def test_sdpa(self):
        # max <F0, X> s.t. <I, X1> = 1, x_d1 + x_d2 = 3 over a 2x2 PSD block and a diagonal
        # block: the largest eigenvalue of [[1, 2], [2, 3]] plus max(1, 2) * 3
        text = '''"a comment
            * another
            2 =mdim
            2 =nblocks
            {2, -2}
            1.0 3.0
            0 1 1 1 1.0
            0 1 1 2 2.0
            0 1 2 2 3.0
            0 2 1 1 1.0
            0 2 2 2 2.0
            1 1 1 1 1.0
            1 1 2 2 1.0
            2 2 1 1 1.0
            2 2 2 2 1.0
            '''
        path = self.write("small.dat-s", "\n".join(line.strip() for line in text.splitlines()))
        model = read_sdpa(path)
        self.assertEqual([c.type for c in model.cones], ["PSD", "NONNEGATIVE"])
        self.assertEqual(model.objective_sign, -1.0)
        self.assertEqual(model.size()["psd_order_sq_sum"], 4)
        self.assertTrue(chainsdp_form(model))
        solution = self.solve_and_check(model, 2.0 + math.sqrt(5.0) + 6.0, "sdpa")
        self.assertLess(chainsdp_audit(model, solution.x, solution.y)["max"], 1e-7)
        # the LMI form: min x1 + 3 x2 s.t. x1 I2 - F0_1 psd, diag(x2 - 1, x2 - 2) >= 0
        lmi_path = self.path / "small.lmi.dat-s"
        lmi_path.symlink_to(path)
        lmi = load_model(lmi_path)
        self.assertEqual(lmi.name, "small.lmi")
        self.assertEqual((lmi.n, lmi.m, lmi.G.shape[0]), (2, 0, 5))
        self.assertEqual([c.type for c in lmi.affine], ["PSD", "NONNEGATIVE"])
        np.testing.assert_allclose(lmi.h, [-1.0, -2.0 * math.sqrt(2.0), -3.0, -1.0, -2.0])
        self.assertEqual(lmi.size()["affine_dim"], 5)
        self.solve_and_check(lmi, 2.0 + math.sqrt(5.0) + 6.0, "sdpa lmi")

    @unittest.skipUnless(THETA1.exists(), "SDPLIB not available")
    def test_sdplib_theta1(self):
        model = load_model(THETA1)
        self.solve_and_check(model, 23.0, "theta1")  # SDPLIB's optimal value

    def sos_model(self):
        return write_sos_model(self.path / "sos.npz")

    def test_sos_npz(self):
        model = read_sos_npz(self.sos_model())
        self.assertEqual(model.n, 2 + 3 + 1)
        self.assertEqual([c.type for c in model.cones], ["PSD", "NONNEGATIVE"])
        np.testing.assert_array_equal(model.cones[1].index, [5])
        # row 0: -t + sqrt2 * svec(X)_01
        np.testing.assert_allclose(model.A.toarray()[0], [-1, 0, 0, math.sqrt(2.0), 0, 0])
        self.assertTrue(chainsdp_form(model))
        solution = self.solve_and_check(model, 5.0, "sos")
        measures = chainsdp_audit(model, solution.x, solution.y)
        self.assertLess(measures["max"], 1e-7)
        x = solution.x.copy()
        x[2:5] = [1.0, 2.0 * math.sqrt(2.0), 1.0]  # [[1, 2], [2, 1]]: eigenvalue -1
        self.assertGreater(chainsdp_audit(model, x, solution.y)["relative_primal_cone_distance"],
                           0.1)
        nonzero = self.path / "c.npz"
        with np.load(self.sos_model()) as data:
            np.savez(nonzero, **dict(data), C=np.array([1.0]))
        with self.assertRaisesRegex(Unsupported, "PSD objective"):
            read_sos_npz(nonzero)

    def test_svec_index(self):
        self.assertEqual(list(svec_index([0, 1, 1, 2, 2, 2], [0, 0, 1, 0, 1, 2])), list(range(6)))
        self.assertEqual(int(svec_index(0, 2)), 3)  # either triangle


class Sizes(unittest.TestCase):
    def test_cone_sizes(self):
        model = Model(A=sp.csr_matrix((1, 12)), row_lower=[0.0], row_upper=[0.0],
                      col_lower=np.full(12, -np.inf), col_upper=np.full(12, np.inf),
                      c=np.zeros(12),
                      cones=[Cone("PSD", 6, index=np.arange(6), order=3),
                             Cone("PSD", 1, index=[6], order=1),
                             Cone("NONNEGATIVE", 2, index=[7, 8]),
                             Cone("SOC", 3, index=[9, 10, 11])],
                      G=sp.csr_matrix(np.ones((4, 12))), h=np.zeros(4),
                      affine=[Cone("PSD", 3, order=2), Cone("NONNEGATIVE", 1)])
        size = model.size()
        self.assertEqual(size["nnz_g"], 48)
        self.assertEqual(size["nnz_total"], 48)
        self.assertEqual((size["cone_dim"], size["affine_dim"], size["psd_order_sum"],
                          size["psd_order_sq_sum"]), (9, 4, 5, 13))
        self.assertNotIn("cone_dim", planted_conic(0).replace(cones=[]).size())


class ExpPowSolve(unittest.TestCase):
    def test_direct_and_affine(self):
        inf = np.inf
        # min -x s.t. (x, y, z) in EXP, y = 1, z = e: x = 1
        direct = Model(A=sp.csr_matrix([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                       row_lower=[1.0, math.e], row_upper=[1.0, math.e],
                       col_lower=np.full(3, -inf), col_upper=np.full(3, inf),
                       c=[-1.0, 0.0, 0.0], cones=[Cone("EXP", 3, index=[0, 1, 2])])
        # min -t s.t. (4, 1, t) in POW(1/2) as an affine cone: t = 2
        affine = Model(A=sp.csr_matrix((0, 1)), row_lower=[], row_upper=[], col_lower=[-inf],
                       col_upper=[inf], c=[-1.0], G=sp.csr_matrix([[0.0], [0.0], [1.0]]),
                       h=[4.0, 1.0, 0.0], affine=[Cone("POW", 3, alpha=0.5)])
        for model, value in ((direct, -1.0), (affine, -2.0)):
            solution = solve_model(model, clarabel_tolerance=1e-10)
            self.assertEqual(solution.solver, "clarabel")
            self.assertAlmostEqual(solution.objective, value, delta=1e-8)
            result = audit(model, solution.x, solution.y, solution.z, solution.affine_z)
            self.assertLess(result.max_measure(), 1e-8)


class PsdLoad(unittest.TestCase):
    def test_large_psd_models_are_sized_not_solved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "s.cbf"
            path.write_text(CASES["psd_var"][0])
            model = read_cbf(path)
        self.assertEqual(psd_load(model), 9)  # one 2x2 block: svec dimension 3
        solution = solve_model(model, max_psd_load=8)
        self.assertEqual(solution.status, "skipped")
        record = run_pipeline(NoPresolve(), model, solve_options={"max_psd_load": 8})
        self.assertEqual((record["outcome"], record["reference_status"]), ("sized", "skipped"))
        self.assertEqual(record["reduced_psd_order_sq_sum"], 4)
        record = run_pipeline(NoPresolve(), model, solve_options={"max_psd_load": 9})
        self.assertEqual(record["outcome"], "pass")


class ConicPipeline(unittest.TestCase):
    """v1 and PreFOS 2 on conic models: sizes, recovery with affine_z, the audit."""

    def models(self):
        out = [planted_conic(seed) for seed in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            for name in ("rsoc_con", "exp_var", "exp_dual_con", "pow_var", "psd_var", "psd_con",
                         "dual_vars"):
                path = Path(directory) / f"{name}.cbf"
                path.write_text(CASES[name][0])
                out.append(read_cbf(path))
        return out

    def run_all(self, oracles):
        options = {"clarabel_tolerance": 1e-10}
        for model in self.models():
            reference = run_pipeline(NoPresolve(), model, solve_options=options)
            self.assertEqual(reference["outcome"], "pass", (model.name, reference.get("error")))
            for oracle in oracles:
                record = run_pipeline(oracle, model, reference, solve_options=options)
                self.assertEqual(record["outcome"], "pass",
                                 (oracle.name, model.name, record.get("error")))
                self.assertIn("reduced_cone_dim", record)

    @unittest.skipUnless(HAVE_V1, f"PreFOS v1 library {V1_LIB} not found")
    def test_v1(self):
        self.run_all([PreFOSv1Oracle("ipm"), PreFOSv1Oracle("fo")])

    @unittest.skipUnless(HAVE_V1, f"PreFOS v1 library {V1_LIB} not found")
    def test_v1_problem_round_trip(self):
        """A conic model passed to v1 with every reduction off comes back unchanged."""
        library = prefos_v1.Library(V1_LIB)
        off = {key: 0 for key in ("linear_propagation", "cone_propagation", "remove_empty_rows",
                                  "remove_redundant_rows", "free_column_substitution",
                                  "remove_empty_columns", "singleton_column_reduction",
                                  "bounded_doubleton_substitution", "dual_fixing",
                                  "parallel_column_reduction", "remove_redundant_bounds",
                                  "fix_close_box_bounds", "rsoc_face_reduction",
                                  "psd_face_reduction", "exponential_face_reduction",
                                  "power_face_reduction", "psd_block_decomposition")}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "d.cbf"
            path.write_text(CASES["dual_vars"][0])
            model = read_cbf(path)
        problem = prefos_v1.Problem(model)
        self.assertEqual(problem.struct.n_cones, 0)
        self.assertEqual(problem.struct.n_affine_cones, 2)
        self.assertEqual(problem.struct.affine_cones[1].type, 5)  # POW
        self.assertEqual(problem.struct.affine_cones[1].power_alpha, 0.5)
        planted = planted_conic(1)
        problem = prefos_v1.Problem(planted)
        self.assertEqual(problem.struct.n_box + sum(c.dim for c in planted.cones), planted.n)
        self.assertEqual([problem.struct.cones[k].type for k in range(problem.struct.n_cones)],
                         [1, 1, 1, 2])

        settings = library.default_settings(**off)
        with prefos_v1.Presolver(library, planted, settings) as presolver:
            presolver.run()
            reduced = presolver.reduced()
        self.assertEqual([(c.type, c.dim) for c in reduced.cones],
                         [(c.type, c.dim) for c in planted.cones])

    @unittest.skipUnless(HAVE_V1, f"PreFOS v1 library {V1_LIB} not found")
    def test_v1_as_chainsdp_runs_it(self):
        with tempfile.TemporaryDirectory() as directory:
            model = read_sos_npz(write_sos_model(Path(directory) / "sos.npz"))
        reference = run_pipeline(NoPresolve(), model, solve_options={"clarabel_tolerance": 1e-10})
        record = run_pipeline(PreFOSv1Oracle("chainsdp"), model, reference,
                              solve_options={"clarabel_tolerance": 1e-10})
        self.assertEqual(record["outcome"], "pass", record.get("error"))
        self.assertLess(record["chainsdp_max"], 1e-7)

    @unittest.skipUnless(HAVE_PREFOS2, "PreFOS 2 library unavailable")
    def test_prefos2(self):
        self.run_all([PreFOS2Oracle("ipm"), PreFOS2Oracle("fo")])


class Certificates(unittest.TestCase):
    """Infeasible and unbounded conic models (models.planted_conic_certificate): Clarabel's
    Farkas certificates and rays of the reduced problems recover through PreFOS 2 (FARKAS,
    RAY) and pass the certificate audit on the original model (audit.farkas_audit,
    ray_audit)."""

    def test_audits_of_planted_certificates(self):
        model = planted_conic_certificate(1, "infeasible", "SOC")
        solution = solve_clarabel(model, tolerance=1e-10)
        self.assertEqual(solution.status, "infeasible")
        measures = farkas_audit(model, **solution.certificate)
        self.assertTrue(certificate_passes(measures, 1e-8), measures)
        wrong = dict(solution.certificate, y=-solution.certificate["y"])
        self.assertFalse(certificate_passes(farkas_audit(model, **wrong), 1e-8))
        model = planted_conic_certificate(1, "unbounded", "EXP")
        solution = solve_clarabel(model, tolerance=1e-10)
        self.assertEqual(solution.status, "unbounded")
        self.assertTrue(certificate_passes(ray_audit(model, solution.ray), 1e-8))
        self.assertFalse(certificate_passes(ray_audit(model, -solution.ray), 1e-8))

    @unittest.skipUnless(HAVE_PREFOS2, "PreFOS 2 library unavailable")
    def test_prefos2_recovers_certificates(self):
        options = {"clarabel_tolerance": 1e-10}
        for kind in ("infeasible", "unbounded"):
            recovered = 0
            for cone in CERTIFICATE_CONES:
                model = planted_conic_certificate(1, kind, cone)
                reference = run_pipeline(NoPresolve(), model, solve_options=options)
                self.assertEqual(reference["reference_status"], kind, model.name)
                for preset in ("ipm", "fo"):
                    record = run_pipeline(PreFOS2Oracle(preset), model, reference,
                                          solve_options=options)
                    self.assertEqual(record["outcome"], "pass", (preset, model.name,
                                                                 record.get("error")))
                    if record["presolve_status"] == "unbounded_or_infeasible":
                        # the presolve decides it: a direct cone in no row whose cost
                        # leaves K* (empty cones, design §8)
                        continue
                    self.assertEqual(record["presolve_status"], "reduced")
                    self.assertTrue(record["certificate_passed"], (preset, model.name))
                    self.assertEqual(record["certificate_variant"], "standard")
                    recovered += 1
            self.assertGreater(recovered, 0, kind)

    @unittest.skipUnless(HAVE_PREFOS2 and prefos2.Library().has("prefos_faces"),
                         "PreFOS 2 library without faces")
    def test_faces_and_affine_rows(self):
        library = prefos2.Library()
        model = planted_conic_certificate(2, "infeasible", "RSOC")
        with prefos2.Presolver(library, model) as presolver:
            self.assertEqual(presolver.presolve(), prefos2.Status.OK)
            reduced = presolver.reduced()
            rows = presolver.reduced_affine_indices()
            self.assertEqual(len(rows), reduced.G.shape[0])
            self.assertTrue(np.all(rows >= 0) and np.all(np.diff(rows) > 0))
            faces = presolver.faces()
            self.assertEqual(faces, [])
            self.assertEqual(presolver.stat("faces"), 0.0)
            self.assertGreaterEqual(presolver.stat("fix.records"), 1.0)  # f, at least
        # an RSOC face u = 0 (slots 0 and 2 of the input's affine cone 0) admits
        # -affine_z = (-1, 1, 0, 0), which K* does not
        model = Model(A=sp.identity(2, format="csr"), row_lower=[0.0, 0.0],
                      row_upper=[0.0, 0.0], col_lower=[-np.inf] * 2,
                      col_upper=[np.inf] * 2, c=[0.0, 0.0],
                      G=sp.csr_matrix(np.array([[1.0, 0], [0, 1], [0, 0], [0, 0]])),
                      h=np.zeros(4), affine=[Cone("RSOC", 4)])
        point = {"y": np.array([-1.0, 1.0]), "z": np.zeros(2),
                 "affine_z": np.array([1.0, -1.0, 0.0, 0.0])}
        whole = prefos2.evaluate(library, model, kind=prefos2.Recovery.FARKAS, **point)
        face = prefos2.evaluate(library, model, kind=prefos2.Recovery.FARKAS,
                                faces=[(True, 0, [0, 2])], **point)
        self.assertGreater(whole["dual_cone_residual"], 1e-3)
        self.assertLess(face["dual_cone_residual"], 1e-15)
        self.assertLess(face["dual_residual"], 1e-15)


class CorpusRunner(unittest.TestCase):
    """run_corpus on conic files: skipped models, --no-solve, the conic summary."""

    def test_skip_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "soc.cbf").write_text(CASES["soc_var"][0])
            (directory / "int.cbf").write_text(
                CASES["soc_var"][0].replace("CON\n", "INT\n1\n0\nCON\n"))
            (directory / "corpus_x.txt").write_text("soc.cbf\nint.cbf\n")
            out = directory / "out.jsonl"
            command = [sys.executable, str(HERE / "run_corpus.py"), "--list",
                       str(directory / "corpus_x.txt"), "--presolvers", "none", "--no-solve",
                       "--out", str(out)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            records = [json.loads(line) for line in out.read_text().splitlines()]
            by_model = {r["model"]: r for r in records}
            self.assertEqual(by_model["int"]["outcome"], "skipped")
            self.assertIn("integer", by_model["int"]["error"])
            self.assertEqual(by_model["soc"]["outcome"], "sized")
            self.assertEqual(by_model["soc"]["corpus"], "corpus_x")
            self.assertEqual(by_model["soc"]["reduced_cone_dim"], 3)
            self.assertIn("Conic models", result.stdout)
            self.assertIn("| none | 1 | 2 -> 2 | 3 -> 3 | 0 -> 0 |", result.stdout)
            # several corpora: aggregates per corpus, and presolvers only where they ran
            records = [{**r, "corpus": "corpus_y", "model": r["model"] + "_y"}
                       for r in records if r["outcome"] == "sized"]
            records += [{**records[0], "presolver": "v1-ipm"}]
            records += [json.loads(line) for line in out.read_text().splitlines()]
            text = run_corpus.summarize(records)
            self.assertIn("| corpus_y | v1-ipm | 0 |", text)
            self.assertNotIn("| corpus_x | v1-ipm |", text)
            self.assertIn("| corpus_x | none | 1 | 2 -> 2 |", text)


if __name__ == "__main__":
    unittest.main()
