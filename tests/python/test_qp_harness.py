# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""The harness on QPs: outcomes without a reference, the QP solver choice and Clarabel's
retries, nnz(Q) in records and summaries, PSLP on QPs, MPS files under QPS names and with
an RHS set named like a row, and the corpus runner on a QP."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import oracles  # noqa: E402
import prefos_v1  # noqa: E402
from audit import audit  # noqa: E402
from models import Model, load_mps, planted_lp, planted_qp, tiny_lp, write_mps  # noqa: E402
from oracles import (IdentityRun, NoPresolve, Oracle, PresolveRun, PreFOSv1Oracle,  # noqa: E402
                     PSLPOracle, Unavailable, run_pipeline)
from run_corpus import compare, summarize  # noqa: E402
from solve import Solution, solve_highs_file, solve_model  # noqa: E402
from test_models import drop_free_rows  # noqa: E402

V1_LIB = os.environ.get("PREFOS_V1_LIB") or prefos_v1.DEFAULT_LIBRARY
HAVE_V1 = os.path.exists(V1_LIB)


class Identity(NoPresolve):
    """A presolver that changes nothing (so not the reference)."""

    name = "identity"


class PerturbedRun(IdentityRun):
    def postsolve(self, x, y, z):
        return np.asarray(x) + 1.0, y, z


class Perturbed(Oracle):
    """Postsolve moves x off the optimum: the audit must fail."""

    name = "perturbed"

    def presolve(self, model):
        return PerturbedRun(model)


class SaysInfeasible(Oracle):
    name = "says-infeasible"

    def presolve(self, model):
        run = PresolveRun(self.name, model)
        run.status = "infeasible"
        return run


def solver_returning(status):
    """A stand-in for solve_model that ends every solve with ``status``."""
    return mock.patch.object(oracles, "solve_model",
                             lambda model, **options: Solution(status=status, solver="mock",
                                                               detail=status))


class UnsolvedReference(unittest.TestCase):
    """A reference solve that does not settle the model gives 'unsolved', never 'pass'."""

    def setUp(self):
        self.model = planted_lp(1)
        self.optimal = {"status": "optimal", "objective": self.model.planted["objective"]}

    def test_reference_error(self):
        for status in ("error", "iteration_limit", "time_limit"):
            with solver_returning(status):
                record = run_pipeline(NoPresolve(), self.model)
            self.assertEqual(record["outcome"], "unsolved", status)
            self.assertEqual(record["reference_status"], status)
            self.assertIn(status, record["error"])

    def test_both_solves_error(self):
        """The case that used to pass: the same error on both sides."""
        for status in ("error", "iteration_limit"):
            with solver_returning(status):
                reference = run_pipeline(NoPresolve(), self.model)
                record = run_pipeline(Identity(), self.model, reference)
            self.assertEqual(record["outcome"], "unsolved", status)

    def test_reduced_solve_error_against_a_reference(self):
        with solver_returning("error"):
            record = run_pipeline(Identity(), self.model, self.optimal)
        self.assertEqual(record["outcome"], "fail")

    def test_reduced_solve_time_limit(self):
        with solver_returning("time_limit"):
            record = run_pipeline(Identity(), self.model, self.optimal)
        self.assertEqual(record["outcome"], "timeout")

    def test_recovered_point_without_reference(self):
        unsolved = {"status": "error", "objective": None}
        record = run_pipeline(Identity(), self.model, unsolved)
        self.assertEqual(record["outcome"], "unsolved")
        self.assertLess(record["audit_max_measure"], 1e-9)
        self.assertIn("passes the audit", record["error"])
        record = run_pipeline(Perturbed(), self.model, unsolved)
        self.assertEqual(record["outcome"], "fail")
        self.assertIn("audit", record["error"])

    def test_inaccurate_reduced_point(self):
        """A failure is the solver's when the reduced point fails its own audit."""
        exact = oracles.solve_model

        def off(model, **options):
            solution = exact(model, **options)
            solution.x = np.asarray(solution.x) + 1.0
            return solution

        with mock.patch.object(oracles, "solve_model", off):
            record = run_pipeline(Identity(), self.model, self.optimal)
        self.assertEqual(record["outcome"], "inaccurate")
        self.assertGreater(record["reduced_audit_max_measure"], 1e-6)
        record = run_pipeline(Perturbed(), self.model, self.optimal)
        self.assertEqual(record["outcome"], "fail")
        self.assertLess(record["reduced_audit_max_measure"], 1e-9)

    def test_presolve_infeasibility(self):
        cases = {"error": "unsolved", "infeasible": "pass", "optimal": "fail"}
        for reference_status, outcome in cases.items():
            record = run_pipeline(SaysInfeasible(), self.model,
                                  {"status": reference_status, "objective": None})
            self.assertEqual(record["outcome"], outcome, reference_status)

    def test_settled_statuses_unchanged(self):
        record = run_pipeline(Identity(), self.model, self.optimal)
        self.assertEqual(record["outcome"], "pass")
        infeasible = planted_lp(1, kind="infeasible")
        reference = run_pipeline(NoPresolve(), infeasible)
        self.assertEqual((reference["outcome"], reference["reference_status"]),
                         ("pass", "infeasible"))
        self.assertEqual(run_pipeline(Identity(), infeasible, reference)["outcome"], "pass")
        with solver_returning("infeasible"):
            record = run_pipeline(Identity(), self.model, self.optimal)
        self.assertEqual(record["outcome"], "fail")


class QPSolverChoice(unittest.TestCase):
    def test_solve_model_dispatch(self):
        for form in ("Q", "R"):
            model = planted_qp(2, form=form)
            for qp_solver, tolerance in (("clarabel", 1e-7), ("highs", 1e-6)):
                solution = solve_model(model, qp_solver=qp_solver)
                self.assertEqual((solution.status, solution.solver), ("optimal", qp_solver))
                result = audit(model, solution.x, solution.y, solution.z)
                self.assertLess(result.max_measure(), tolerance, (form, qp_solver))
                self.assertLess(abs(solution.objective - model.planted["objective"]),
                                tolerance * max(1.0, abs(model.planted["objective"])))
        self.assertEqual(solve_model(planted_lp(2)).solver, "highs")
        with self.assertRaises(ValueError):
            solve_model(planted_lp(2), qp_solver="gurobi")

    def test_clarabel_statuses(self):
        self.assertEqual(solve_model(planted_qp(1, kind="infeasible")).status, "infeasible")
        self.assertEqual(solve_model(planted_qp(1, kind="unbounded")).status, "unbounded")
        from solve import solve_clarabel
        limited = solve_clarabel(planted_qp(3), max_iter=1)
        self.assertEqual((limited.status, limited.detail), ("iteration_limit", "MaxIterations"))

    def attempts(self, *details):
        """solve_clarabel_qp with Clarabel ending the attempts in ``details``."""
        import solve

        calls = []

        def fake(model, *, tolerance, time_limit, threads, overrides):
            calls.append((tolerance, overrides))
            detail = details[len(calls) - 1]
            return Solution(status=solve.CLARABEL_STATUS.get(detail, "error"), detail=detail,
                            iterations=10, solver="clarabel")

        with mock.patch.object(solve, "solve_clarabel", fake):
            return solve.solve_clarabel_qp(planted_qp(1), tolerance=1e-12), calls

    def test_clarabel_attempts(self):
        solution, calls = self.attempts("Solved")
        self.assertEqual((solution.detail, solution.iterations, calls),
                         ("Solved", 10, [(1e-12, {})]))
        solution, calls = self.attempts("AlmostSolved", "Solved")
        self.assertEqual(solution.detail, "AlmostSolved -> Solved (equilibration off)")
        self.assertEqual(calls, [(1e-12, {}), (1e-12, {"equilibrate_enable": False})])
        self.assertEqual(solution.iterations, 20)
        solution, calls = self.attempts("InsufficientProgress", "NumericalError", "Solved")
        self.assertEqual((solution.status, calls[2]), ("optimal", (1e-8, {})))
        # no relaxed attempt after an AlmostSolved point
        solution, calls = self.attempts("AlmostSolved", "InsufficientProgress")
        self.assertEqual((solution.detail, len(calls)),
                         ("AlmostSolved -> InsufficientProgress (equilibration off); kept 1", 2))
        # a late certificate does not replace a point the audit can check
        solution, _ = self.attempts("AlmostSolved", "PrimalInfeasible")
        self.assertEqual(solution.status, "optimal")
        self.assertTrue(solution.detail.endswith("; kept 1"))
        solution, calls = self.attempts("PrimalInfeasible")
        self.assertEqual((solution.status, len(calls)), ("infeasible", 1))
        solution, calls = self.attempts("MaxTime")
        self.assertEqual((solution.status, len(calls)), ("time_limit", 1))
        solution, calls = self.attempts("MaxIterations", "InsufficientProgress",
                                        "NumericalError")
        self.assertEqual((solution.status, len(calls)), ("iteration_limit", 3))

    def test_pipeline_uses_the_choice(self):
        model = planted_qp(4)
        for options, solver in (({}, "clarabel"), ({"qp_solver": "highs"}, "highs")):
            record = run_pipeline(NoPresolve(), model, solve_options=options)
            self.assertEqual(record["outcome"], "pass", record.get("error"))
            self.assertEqual(record["reduced_solver"], solver)
        record = run_pipeline(NoPresolve(), tiny_lp(), solve_options={"qp_solver": "clarabel"})
        self.assertEqual(record["reduced_solver"], "highs")

    @unittest.skipUnless(HAVE_V1, "PreFOS v1 is not built")
    def test_v1_on_planted_qps(self):
        for seed in range(3):
            model = planted_qp(seed)
            reference = run_pipeline(NoPresolve(), model)
            for preset in ("ipm", "fo"):
                record = run_pipeline(PreFOSv1Oracle(preset), model, reference)
                self.assertEqual(record["outcome"], "pass", (seed, preset, record.get("error")))
                self.assertEqual(record["reduced_solver"],
                                 "clarabel" if record["reduced_nnz_q"] else "highs")


class QSizes(unittest.TestCase):
    def test_model_size(self):
        Q = sp.csr_matrix(np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]))
        model = Model(A=sp.csr_matrix(np.ones((1, 3))), row_lower=[1.0], row_upper=[1.0],
                      col_lower=np.zeros(3), col_upper=np.full(3, np.inf), c=np.zeros(3), Q=Q)
        self.assertEqual(model.size(), {"rows": 1, "cols": 3, "nnz": 3, "nnz_q": 4,
                                        "nnz_total": 7})
        lp = tiny_lp().size()
        self.assertEqual((lp["nnz_q"], lp["nnz_total"]), (0, lp["nnz"]))

    def test_records(self):
        model = planted_qp(1)
        record = run_pipeline(NoPresolve(), model)
        self.assertEqual(record["nnz_q"], sp.triu(model.Q).nnz)
        self.assertEqual(record["nnz_total"], model.nnz + record["nnz_q"])
        self.assertEqual(record["reduced_nnz_q"], record["nnz_q"])
        self.assertEqual(record["reduced_nnz_total"], record["nnz_total"])

    def records(self):
        base = {"model": "m", "rows": 2, "cols": 3, "nnz": 4, "nnz_q": 4, "nnz_total": 8}
        return [
            {**base, "presolver": "none", "outcome": "pass", "reference_objective": 1.0,
             "audit_max_measure": 0.0},
            {**base, "presolver": "v1-ipm", "reduced_rows": 1, "reduced_cols": 2,
             "reduced_nnz": 1, "reduced_nnz_q": 1, "reduced_nnz_total": 2,
             "presolve_seconds": 0.5, "objective_rel_diff": 0.0, "audit_max_measure": 1e-12,
             "outcome": "pass"},
            {**base, "presolver": "prefos2-ipm", "reduced_rows": 1, "reduced_cols": 2,
             "reduced_nnz": 0, "reduced_nnz_q": 3, "reduced_nnz_total": 3,
             "presolve_seconds": 0.1, "objective_rel_diff": 0.0, "audit_max_measure": 1e-12,
             "outcome": "unsolved"},
        ]

    def test_summary(self):
        text = summarize(self.records())
        self.assertIn("| m | 2x3 (4+4) | 1 |", text)
        self.assertIn("| 1x2 (1+1) | 0.500 |", text)
        self.assertIn("| v1-ipm | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.250 | 0.250 | 0.50 |", text)
        self.assertIn("| prefos2-ipm | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0.375 | 0.375 | 0.10 |", text)

    def test_summary_of_records_without_nnz_q(self):
        records = [{key: value for key, value in record.items() if "nnz_q" not in key
                    and "nnz_total" not in key} for record in self.records()]
        text = summarize(records)
        self.assertIn("| m | 2x3 (4) | 1 |", text)
        self.assertIn("| v1-ipm | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.250 | 0.250 |", text)

    def test_compare(self):
        text = compare(self.records(), "v1-ipm", "prefos2-ipm")
        self.assertIn("| m | 2 | 3 | 4 | 4 | 8 | 1 | 2 | 1 | 1 | 2 | pass | 0.500 "
                      "| 1 | 2 | 0 | 3 | 3 | unsolved | 0.100 | +1 |", text)
        self.assertIn("smaller on 0, equal on 0, larger on 1 models", text)
        self.assertIn("Larger: m (+1).", text)
        text = compare(self.records(), "prefos2-ipm", "v1-ipm")
        self.assertIn("smaller on 1, equal on 0, larger on 0 models", text)
        self.assertNotIn("Larger:", text)


class PSLPOnQPs(unittest.TestCase):
    def test_unavailable(self):
        oracle = PSLPOracle("/nonexistent/libPSLP.so")
        with self.assertRaisesRegex(Unavailable, "LPs only"):
            oracle.presolve(planted_qp(1))
        record = run_pipeline(oracle, planted_qp(1), {"status": "optimal", "objective": 0.0})
        self.assertEqual(record["outcome"], "unavailable")
        self.assertIn("LPs only", record["error"])


class QPSFileNames(unittest.TestCase):
    """Maros-Meszaros ships NAME.QPS, QPLIB name.qps.gz: HiGHS reads neither name."""

    def test_names(self):
        model = drop_free_rows(planted_qp(1))
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            write_mps(model, directory / "a.mps")
            shutil.copy(directory / "a.mps", directory / "B.QPS")
            for name in ("c.qps.gz", "d.mps.gz"):
                with open(directory / "a.mps", "rb") as source, \
                        gzip.open(directory / name, "wb") as target:
                    shutil.copyfileobj(source, target)
            for name, short in (("a.mps", "a"), ("B.QPS", "B"), ("c.qps.gz", "c"),
                                ("d.mps.gz", "d")):
                loaded = load_mps(directory / name)
                self.assertEqual(loaded.name, short)
                self.assertEqual(loaded.size(), model.size())
                self.assertAlmostEqual(abs(loaded.Q - model.Q).sum(), 0.0)
            self.assertEqual(solve_highs_file(directory / "B.QPS").status, "optimal")
            self.assertEqual(sorted(p.name for p in directory.iterdir()),
                             ["B.QPS", "a.mps", "c.qps.gz", "d.mps.gz"])


def fixed_field(name, row, value):
    """One fixed-format MPS data line: fields at columns 5-12, 15-22 and 25-36."""
    return f"{'':4}{name:>8}{'':2}{row:>8}{'':2}{value:>12}\n"


class MPSSetNameClash(unittest.TestCase):
    """An RHS set named like a row (DPKLO1 names its RHS set "1"): HiGHS' free-format
    parser reads the sides wrong, the fixed-format one right."""

    TEXT = ("NAME          CLASH\nROWS\n N  obj\n E         1\n E         2\nCOLUMNS\n"
            + fixed_field("x", "1", "1.0") + fixed_field("x", "obj", "1.0")
            + fixed_field("y", "1", "1.0") + fixed_field("y", "2", "1.0")
            + fixed_field("y", "obj", "2.0")
            + "RHS\n" + fixed_field("1", "1", "3.0") + fixed_field("1", "2", "1.0")
            + "BOUNDS\n FR        0         x\n FR        0         y\n"
            + "QUADOBJ\n" + fixed_field("x", "x", "1.0") + fixed_field("y", "y", "1.0")
            + "ENDATA\n")

    def test_sides(self):
        from models import mps_set_name_clash

        with tempfile.TemporaryDirectory() as directory:
            for name in ("clash.mps", "CLASH.QPS", "clash.qps.gz"):
                path = Path(directory) / name
                if name.endswith(".gz"):
                    with gzip.open(path, "wt") as handle:
                        handle.write(self.TEXT)
                else:
                    path.write_text(self.TEXT)
                self.assertTrue(mps_set_name_clash(path))
                model = load_mps(path)
                np.testing.assert_array_equal(model.row_lower, [3.0, 1.0])
                np.testing.assert_array_equal(model.row_upper, [3.0, 1.0])
                np.testing.assert_array_equal(model.Q.toarray(), np.eye(2))
                solution = solve_model(model)
                np.testing.assert_allclose(solution.x, [2.0, 1.0], atol=1e-8)
            renamed = Path(directory) / "plain.mps"
            renamed.write_text(self.TEXT.replace(fixed_field("1", "1", "3.0"),
                                                 fixed_field("RHS", "1", "3.0"))
                               .replace(fixed_field("1", "2", "1.0"),
                                        fixed_field("RHS", "2", "1.0")))
            self.assertFalse(mps_set_name_clash(renamed))
            np.testing.assert_array_equal(load_mps(renamed).row_lower, [3.0, 1.0])


class CorpusRunnerOnQPs(unittest.TestCase):
    def run_cli(self, *extra):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "planted.QPS"
            write_mps(drop_free_rows(planted_qp(2)), Path(directory) / "planted.mps")
            os.rename(Path(directory) / "planted.mps", path)
            out = Path(directory) / "out.jsonl"
            command = [sys.executable, str(HERE / "run_corpus.py"), "--models", str(path),
                       "--out", str(out), "--presolvers", "none,pslp,v1-fo", *extra]
            done = subprocess.run(command, capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr)
            records = [json.loads(line) for line in out.read_text().splitlines()]
            return {record["presolver"]: record for record in records}, done.stdout

    def test_qp_model(self):
        records, summary = self.run_cli("--compare", "none:v1-fo")
        self.assertEqual(records["none"]["outcome"], "pass", records["none"].get("error"))
        self.assertEqual(records["none"]["reduced_solver"], "clarabel")
        self.assertGreater(records["none"]["nnz_q"], 0)
        self.assertEqual(records["pslp"]["outcome"], "unavailable")
        self.assertIn(records["v1-fo"]["outcome"], ("pass", "unavailable"))
        self.assertIn("v1-fo against none, total nnz(A)+nnz(Q)", summary)

    def test_timeout_record_named_like_the_model(self):
        records, _ = self.run_cli("--model-timeout", "0.01")
        self.assertEqual(records["none"]["outcome"], "timeout")
        self.assertEqual(records["none"]["model"], "planted")

    def test_highs_for_qps(self):
        records, _ = self.run_cli("--qp-solver", "highs")
        self.assertEqual(records["none"]["reduced_solver"], "highs")
        self.assertEqual(records["none"]["outcome"], "pass", records["none"].get("error"))


if __name__ == "__main__":
    unittest.main()
