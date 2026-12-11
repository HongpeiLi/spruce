# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""PSLP and PreFOS v1 as oracles on tiny LPs, and the corpus runner's process handling."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import oracles  # noqa: E402
import prefos_v1  # noqa: E402
from audit import audit  # noqa: E402
from models import planted_lp, tiny_lp, write_mps  # noqa: E402
from oracles import PSLPOracle, PreFOSv1Oracle, run_pipeline  # noqa: E402
from run_corpus import summarize  # noqa: E402
from solve import solve_highs  # noqa: E402
from test_models import drop_free_rows  # noqa: E402

PSLP_LIB = os.environ.get("PSLP_LIB") or oracles.DEFAULT_PSLP_LIBRARY
V1_LIB = os.environ.get("PREFOS_V1_LIB") or prefos_v1.DEFAULT_LIBRARY
HAVE_PSLP = os.path.exists(PSLP_LIB)
HAVE_V1 = os.path.exists(V1_LIB)


def oracle_list():
    out = []
    if HAVE_PSLP:
        out.append(PSLPOracle())
    if HAVE_V1:
        out += [PreFOSv1Oracle("ipm"), PreFOSv1Oracle("fo")]
    return out


@unittest.skipUnless(HAVE_PSLP or HAVE_V1, "neither PSLP nor PreFOS v1 is built")
class TinyLPs(unittest.TestCase):
    def test_tiny_lp(self):
        model = tiny_lp()
        for oracle in oracle_list():
            record = run_pipeline(oracle, model)
            self.assertEqual(record["outcome"], "pass", (oracle.name, record.get("error")))
            self.assertEqual(record["presolve_status"], "reduced")
            self.assertLess(record["reduced_nnz"], model.nnz)
            self.assertAlmostEqual(record["recovered_objective"], 4.0, places=12)

    def test_planted_lps(self):
        for seed in range(5):
            model = planted_lp(seed)
            reference = run_pipeline(oracles.NoPresolve(), model)
            self.assertAlmostEqual(reference["reference_objective"], model.planted["objective"],
                                   places=9)
            for oracle in oracle_list():
                record = run_pipeline(oracle, model, reference)
                self.assertEqual(record["outcome"], "pass", (oracle.name, seed, record.get("error")))
                self.assertLess(record["audit_max_measure"], 1e-9)

    def test_infeasible_and_unbounded(self):
        for kind in ("infeasible", "unbounded"):
            for seed in range(3):
                model = planted_lp(seed, kind=kind)
                reference = run_pipeline(oracles.NoPresolve(), model)
                for oracle in oracle_list():
                    record = run_pipeline(oracle, model, reference)
                    self.assertEqual(record["outcome"], "pass", (oracle.name, kind, seed))


@unittest.skipUnless(HAVE_PSLP, "PSLP is not built (run build_pslp.sh)")
class PSLPSigns(unittest.TestCase):
    def test_postsolve_signs(self):
        """PSLP's postsolve with flipped signs returns our convention; feeding it our
        signs unflipped breaks the audit, which shows the flip is needed."""
        model = tiny_lp()
        with PSLPOracle().presolve(model) as run:
            solution = solve_highs(run.reduced)
            x, y, z = run.postsolve(solution.x, solution.y, solution.z)
            self.assertLess(audit(model, x, y, z).max_measure(), 1e-12)
            np.testing.assert_allclose(y, model.planted["y"], atol=1e-12)
            lib = run.library.lib
            xs, ys, zs = (np.ascontiguousarray(v, dtype=np.float64) for v in
                          (solution.x, solution.y, solution.z))
            lib.postsolve(run.handle, *(v.ctypes.data_as(oracles._double_p) for v in (xs, ys, zs)))
            sol = run.handle.contents.sol.contents
            y_raw = oracles._dense(sol.y, model.m)
            z_raw = oracles._dense(sol.z, model.n)
            self.assertGreater(audit(model, x, y_raw, z_raw).max_measure(), 0.1)

    def test_reduced_offset_includes_c0(self):
        model = planted_lp(1)
        self.assertNotEqual(model.c0, 0.0)
        reference = run_pipeline(oracles.NoPresolve(), model)
        record = run_pipeline(PSLPOracle(), model, reference)
        self.assertLess(record["reduced_objective_rel_diff"], 1e-12)


class CorpusRunner(unittest.TestCase):
    def run_cli(self, *extra):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "planted.mps"
            write_mps(drop_free_rows(planted_lp(2)), path)
            out = Path(directory) / "out.jsonl"
            command = [sys.executable, str(HERE / "run_corpus.py"), "--models", str(path),
                       "--out", str(out), "--presolvers", "none,pslp,v1-fo,prefos2-ipm", *extra]
            done = subprocess.run(command, capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr)
            records = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertTrue(Path(str(out) + ".meta.json").exists())
            return records, done.stdout

    def test_records_per_presolver(self):
        records, summary = self.run_cli()
        self.assertEqual([r["presolver"] for r in records], ["none", "pslp", "v1-fo", "prefos2-ipm"])
        self.assertEqual(records[0]["outcome"], "pass")
        for record in records[1:3]:
            if record["outcome"] != "unavailable":
                self.assertEqual(record["outcome"], "pass", record.get("error"))
        self.assertIn("| presolver | pass |", summary)

    def test_timeout_is_recorded(self):
        records, _ = self.run_cli("--model-timeout", "0.01")
        self.assertEqual(records[0]["outcome"], "timeout")
        self.assertTrue(all(r["outcome"] == "error" for r in records[1:]))
        self.assertEqual(len(records), 4)

    def test_summary_of_synthetic_records(self):
        records = [
            {"model": "m", "presolver": "none", "rows": 2, "cols": 3, "nnz": 4,
             "outcome": "pass", "reference_objective": 1.0, "audit_max_measure": 0.0},
            {"model": "m", "presolver": "pslp", "rows": 2, "cols": 3, "nnz": 4,
             "reduced_rows": 1, "reduced_cols": 1, "reduced_nnz": 1, "presolve_seconds": 0.5,
             "objective_rel_diff": 0.0, "audit_max_measure": 1e-12, "outcome": "pass"},
        ]
        text = summarize(records)
        self.assertIn("| m | 2x3 (4) | 1 |", text)
        self.assertIn("| pslp | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.250 | 0.250 | 0.50 |", text)


if __name__ == "__main__":
    unittest.main()
