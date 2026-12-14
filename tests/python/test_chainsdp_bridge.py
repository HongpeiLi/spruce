# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""chainsdp_bridge: a reduced model written as ChainSDP's input and its point read back.

Clarabel stands in for ChainSDP: it solves the written NPZ as ChainSDP reads it
(chainsdp_bridge.read_npz, after src/io/pdsdp_parser.c), its point is written in ChainSDP's
output format and read back; the result must be an optimum of the reduced model. With
CHAINSDP_BIN naming a ChainSDP binary the same round trip runs through ChainSDP itself.
GIPM's original_audit.py (GIPM_TOOLS, default the GIPM checkout beside this repository or
on Quest) audits the recovered SOS point when it is found.
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainsdp_bridge as bridge  # noqa: E402
import prefos2  # noqa: E402
from audit import audit, chainsdp_audit  # noqa: E402
from models import Cone, Model, read_sos_npz, svec_index  # noqa: E402
from solve import solve_clarabel  # noqa: E402

HAVE_PREFOS2 = prefos2.Library().available
CHAINSDP_BIN = os.environ.get("CHAINSDP_BIN", "")
GIPM_TOOLS = [Path(p) for p in (os.environ.get("GIPM_TOOLS", ""),
                                "/Users/sevan/Projects/GIPM/tools", "/home/tqd3850/GIPM/tools") if p]


def original_audit_module():
    for directory in GIPM_TOOLS:
        path = directory / "original_audit.py"
        if path.exists():
            spec = importlib.util.spec_from_file_location("original_audit", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    return None


ORIGINAL_AUDIT = original_audit_module()


def smat_svec(matrix):
    order = matrix.shape[0]
    r, c = bridge.svec_pairs(order)
    return matrix[r, c] * np.where(r == c, 1.0, math.sqrt(2.0))


def reduced_model(seed=0, with_free=True):
    """A model of every kind write_npz maps: free columns, PSD cones of order 3 and 2, a
    nonnegative cone (one member also bounded above), columns bounded below, above and on
    both sides; equality, >=, <= and ranged rows; a nonzero offset. Built around a strictly
    feasible x0 and a strictly feasible dual (y0, z0), so it has an optimum."""
    rng = np.random.default_rng(seed)
    n_free = 3 if with_free else 0
    psd3 = np.arange(n_free, n_free + 6)
    psd2 = np.arange(psd3[-1] + 1, psd3[-1] + 4)
    nonneg = np.arange(psd2[-1] + 1, psd2[-1] + 4)
    lower, upper, boxed = psd2[-1] + 4, psd2[-1] + 5, psd2[-1] + 6
    n = boxed + 1
    m = 9
    A = sp.random(m, n, density=0.5, random_state=rng, data_rvs=lambda k: rng.uniform(-2, 2, k))
    A = sp.csr_matrix(A.toarray() + np.eye(m, n, k=n - m))  # every row and column touched
    A = sp.csr_matrix(A.toarray() + np.eye(m, n))
    col_lower = np.full(n, -np.inf)
    col_upper = np.full(n, np.inf)
    col_upper[nonneg[0]] = 4.0
    col_lower[lower], col_upper[upper] = 1.0, 2.0
    col_lower[boxed], col_upper[boxed] = -1.0, 3.0
    x0 = np.zeros(n)
    x0[:n_free] = rng.uniform(-1, 1, n_free)
    x0[psd3] = smat_svec(np.eye(3) + 0.1 * np.ones((3, 3)))
    x0[psd2] = smat_svec(np.array([[1.0, 0.2], [0.2, 0.7]]))
    x0[nonneg] = [1.0, 0.5, 2.0]
    x0[lower], x0[upper], x0[boxed] = 1.5, 1.0, 0.5
    r = A @ x0
    row_lower, row_upper = r.copy(), r.copy()
    row_upper[[4, 5]] = np.inf          # >= rows
    row_lower[[4, 5]] -= 1.0
    row_lower[[6]] = -np.inf            # <= row
    row_upper[[6]] += 0.5
    row_lower[[7, 8]] -= 1.0            # ranged rows
    row_upper[[7, 8]] += 2.0
    y0 = rng.uniform(-1, 1, m)
    y0[[4, 5]] = -np.abs(y0[[4, 5]]) - 0.1  # normals at lower sides
    y0[6] = abs(y0[6]) + 0.1
    z0 = np.zeros(n)
    z0[psd3] = -smat_svec(np.eye(3) * 0.8 + 0.1)
    z0[psd2] = -smat_svec(np.array([[0.6, -0.1], [-0.1, 0.9]]))
    z0[nonneg] = [-0.5, -1.0, -0.25]
    z0[lower], z0[upper], z0[boxed] = -0.75, 0.5, 0.3
    c = -(A.T @ y0) - z0
    cones = [Cone("PSD", 6, index=psd3, order=3), Cone("PSD", 3, index=psd2, order=2),
             Cone("NONNEGATIVE", 3, index=nonneg)]
    return Model(A=A, row_lower=row_lower, row_upper=row_upper, col_lower=col_lower,
                 col_upper=col_upper, c=c, c0=1.25, cones=cones, name=f"bridge{seed}")


def clarabel_as_chainsdp(npz, solution):
    """Solve the NPZ as ChainSDP reads it and write the point as ChainSDP writes it."""
    model = bridge.read_npz(npz)
    result = solve_clarabel(model, tolerance=1e-11)
    assert result.status == "optimal", result.detail
    with np.load(npz) as data:
        orders = np.asarray(data["tI_size"]).astype(np.int64)
    bridge.write_solution(solution, orders, model.meta["free_columns"], result.x, result.y,
                          result.z)
    return model, result


class WriterReader(unittest.TestCase):
    def round_trip(self, model):
        reference = solve_clarabel(model, tolerance=1e-11)
        self.assertEqual(reference.status, "optimal", reference.detail)
        with tempfile.TemporaryDirectory() as directory:
            npz, solution = Path(directory) / "reduced.npz", Path(directory) / "point.npz"
            layout = bridge.write_npz(model, npz)
            written, _ = clarabel_as_chainsdp(npz, solution)
            x, y, z = bridge.read_solution(layout, solution)
        result = audit(model, x, y, z)
        self.assertLess(result.max_measure(), 1e-7, result.as_dict())
        self.assertAlmostEqual(model.objective(x), reference.objective,
                               delta=1e-7 * (1 + abs(reference.objective)))
        return layout, written

    def test_every_kind(self):
        for seed in range(4):
            layout, written = self.round_trip(reduced_model(seed))
            meta = layout.meta
            self.assertEqual(meta["kinds"], {"psd": 9, "free": 3, "lower": 3, "upper": 1,
                                             "boxed": 2})
            # Blocks: 2 PSD; 3 lower (2 nonnegative members, 1 column), 1 upper, 2 x 2 boxed
            # (the nonnegative member bounded above and the box); 3 one-sided and 2 x 2
            # ranged rows.
            self.assertEqual((meta["psd_blocks"], meta["scalar_blocks"], meta["free"]),
                             (2, 3 + 1 + 4 + 3 + 4, 3))
            self.assertEqual(layout.rows, 9 + 2 + 2)
            # Rows of unit 2-norm in svec coefficients, b and the cost of norm at most one.
            norms = np.sqrt(np.asarray(written.A.multiply(written.A).sum(axis=1)).ravel())
            np.testing.assert_allclose(norms, 1.0, rtol=1e-12)
            self.assertLessEqual(np.linalg.norm(written.row_lower), 1.0 + 1e-12)
            self.assertLessEqual(np.linalg.norm(written.c), 1.0 + 1e-12)

    def test_no_free_columns(self):
        layout, _ = self.round_trip(reduced_model(5, with_free=False))
        self.assertEqual(layout.n_free, 0)

    def test_signs_of_a_known_point(self):
        """read_solution inverts write_solution's ChainSDP signs for any point, not only an
        optimum: x, y and the PSD z come back exactly, bounded columns' z from stationarity."""
        model = reduced_model(7)
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as directory:
            npz, solution = Path(directory) / "reduced.npz", Path(directory) / "point.npz"
            layout = bridge.write_npz(model, npz)
            written = bridge.read_npz(npz)
            xw, yw = rng.normal(size=written.n), rng.normal(size=written.m)
            zw = -(written.c + written.A.T @ yw)
            with np.load(npz) as data:
                orders = np.asarray(data["tI_size"]).astype(np.int64)
            bridge.write_solution(solution, orders, layout.n_free, xw, yw, zw)
            x, y, z = bridge.read_solution(layout, solution)
        # The reduced point satisfies stationarity c + A'y + z = 0 on PSD and bounded columns
        # because the written one does on its own columns.
        residual = model.c + model.A.T @ y + z
        on = layout.kind != bridge.FREE
        np.testing.assert_allclose(residual[on], 0.0, atol=1e-12)

    def test_rejects_what_chainsdp_cannot_take(self):
        model = reduced_model(0)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                bridge.write_npz(model.replace(row_lower=np.r_[-np.inf, model.row_lower[1:]],
                                               row_upper=np.r_[np.inf, model.row_upper[1:]]),
                                 Path(directory) / "free_row.npz")
            bounded_psd = model.col_lower.copy()
            bounded_psd[model.cones[0].index[0]] = 0.0
            with self.assertRaises(ValueError):
                bridge.write_npz(model.replace(col_lower=bounded_psd),
                                 Path(directory) / "bounded_psd.npz")


def route_check_model(path):
    """GIPM tests/python/prefos_route_check.py's model: max t over X (4x4 psd) and free t, u,
    with a row that is the sum of the first three and u = t."""
    rows = [[(0, 0, 1.0), (1, 1, 1.0)], [(0, 1, 1.0), (2, 2, 1.0), (1, 3, 0.5)],
            [(3, 3, 2.0), (0, 2, 1.0), (1, 2, -1.0)], [(2, 3, 1.0), (0, 3, 1.0), (1, 1, 1.0)],
            [(0, 0, 1.0), (3, 3, -1.0), (1, 2, 2.0)]]
    rows = rows + [rows[0] + rows[1] + rows[2]]
    A = [(r, 0, i, j, v) for r, row in enumerate(rows) for i, j, v in row]
    b = [sum(v for i, j, v in row if i == j) for row in rows]
    b[0] += 1.0
    b[5] += 1.0
    a = [(0, 0, 1.0), (5, 0, 1.0), (6, 0, -1.0), (6, 1, 1.0)]
    np.savez(path, A=np.array(A, dtype=float), a=np.array(a, dtype=float),
             b=np.array(b + [0.0]), c=np.array([1.0, 0.0]), tI_size=np.array([4]))
    return path


def staged_sos_model(path, seed=0):
    """A small SOS model of PushT's shape: free columns, blocks of orders 1 to 4, rows that
    chain neighbouring blocks through free columns, one trace row per block and a row that
    is the sum of two others. Strictly feasible at X = I and, with the cost F'lam of a lam
    whose G'lam is positive definite, strictly dual feasible: it has an optimum."""
    rng = np.random.default_rng(seed)
    orders = [3, 1, 2, 4, 1, 3, 2]
    n_free = 6
    rows = []  # per row: ([(block, i, j, value)], [(free column, value)])
    for k, order in enumerate(orders):
        for _ in range(order):
            i, j = sorted(int(v) for v in rng.integers(0, order, 2))
            psd = [(k, i, j, float(rng.choice([-1.0, 1.0, 0.5])))]
            if k + 1 < len(orders):
                psd.append((k + 1, 0, 0, 1.0))
            rows.append((psd, [(int(rng.integers(0, n_free)), float(rng.choice([-1.0, 1.0])))]))
    traces = []
    for k, order in enumerate(orders):
        traces.append(len(rows))
        rows.append(([(k, i, i, 1.0) for i in range(order)], [(k % n_free, 1.0)]))
    rows.append((rows[0][0] + rows[1][0], rows[0][1] + rows[1][1]))  # dependent
    A = [(r, *e) for r, (psd, _) in enumerate(rows) for e in psd]
    a = [(r, *e) for r, (_, free) in enumerate(rows) for e in free]
    m = len(rows)
    z0 = rng.uniform(-1, 1, n_free)
    b = np.zeros(m)
    for r, block, i, j, v in A:
        b[r] += v if i == j else 0.0  # X = I
    F = np.zeros((m, n_free))
    for r, col, v in a:
        F[r, col] += v
    b += F @ z0
    lam = 0.01 * rng.uniform(-1, 1, m)
    lam[traces] = 1.0  # G'lam = I + 0.01 R, positive definite
    np.savez(path, A=np.array(A, dtype=float), a=np.array(a, dtype=float), b=b,
             c=F.T @ lam, tI_size=np.array(orders))
    return path


def chained_sos_model(path, seed=0, stages=6):
    """PushT's chain, in which every elimination grows the problem: free columns z_0..z_T,
    a PSD block of order 4 per stage, the dynamics z_t+1 - z_t + <E_t, X_t> = b_t over three
    off-diagonal entries of X_t, a trace row tr(X_t) + z_t = .. per stage, and an end block
    whose diagonal meets z_0 and z_T. Every z_t lies in three rows of four entries or more,
    so substituting it copies its row twice: +1 at least. Strictly feasible at X = I, and
    dual feasible with the cost F'lam of a lam whose G'lam is positive definite."""
    rng = np.random.default_rng(seed)
    orders = [4] * stages + [2]
    end = stages
    rows = []  # per row: ([(block, i, j, value)], [(free column, value)])
    for t in range(stages):
        psd = [(t, i, j, float(rng.choice([-1.0, 1.0, 0.5]))) for i, j in ((0, 1), (0, 2), (1, 3))]
        rows.append((psd, [(t + 1, 1.0), (t, -1.0)]))
    traces = []
    for t in range(stages):
        traces.append(len(rows))
        rows.append(([(t, i, i, 1.0) for i in range(4)], [(t, 1.0)]))
    for i, column in ((0, 0), (1, stages)):
        traces.append(len(rows))
        rows.append(([(end, i, i, 1.0)], [(column, 1.0)]))
    n_free = stages + 1
    A = [(r, *e) for r, (psd, _) in enumerate(rows) for e in psd]
    a = [(r, *e) for r, (_, free) in enumerate(rows) for e in free]
    m = len(rows)
    z0 = rng.uniform(-1, 1, n_free)
    b = np.zeros(m)
    for r, block, i, j, v in A:
        b[r] += v if i == j else 0.0  # X = I
    F = np.zeros((m, n_free))
    for r, col, v in a:
        F[r, col] += v
    b += F @ z0
    lam = 0.01 * rng.uniform(-1, 1, m)
    lam[traces] = 1.0  # G'lam = I + 0.01 R, positive definite
    np.savez(path, A=np.array(A, dtype=float), a=np.array(a, dtype=float), b=b,
             c=F.T @ lam, tI_size=np.array(orders))
    return path


@unittest.skipUnless(HAVE_PREFOS2, "PreFOS 2 library unavailable")
class SosChain(unittest.TestCase):
    """read_sos_npz -> PreFOS 2 (IPM preset) -> write_npz -> Clarabel as ChainSDP ->
    read_solution -> prefos_recover -> write_original_point -> ChainSDP's audit."""

    def chain(self, path, solver, options=None):
        model = read_sos_npz(path)
        reference = solve_clarabel(model, tolerance=1e-11)
        self.assertEqual(reference.status, "optimal")
        library = prefos2.Library()
        with prefos2.Presolver(library, model, prefos2.Preset.IPM, options=options) as presolver:
            self.assertEqual(presolver.presolve(), prefos2.Status.OK)
            reduced = presolver.reduced()
            with tempfile.TemporaryDirectory() as directory:
                npz, solution = Path(directory) / "reduced.npz", Path(directory) / "point.npz"
                layout = bridge.write_npz(reduced, npz)
                solver(npz, solution)
                xr, yr, zr = bridge.read_solution(layout, solution)
                reduced_audit = audit(reduced, xr, yr, zr)
                self.assertLess(reduced_audit.max_measure(), 1e-6, reduced_audit.as_dict())
                point = presolver.recover(x=xr, y=yr, z=zr, kind=prefos2.Recovery.PRIMAL_DUAL,
                                          tolerance=1e-6)
                x, y = point["x"], point["y"]
                measures = chainsdp_audit(model, x, y)
                self.assertLess(measures["max"], 1e-6, measures)
                self.assertAlmostEqual(model.objective(x), reference.objective,
                                       delta=1e-6 * (1 + abs(reference.objective)))
                if ORIGINAL_AUDIT is not None:
                    original = Path(directory) / "original_point.npz"
                    orders, n_free = bridge.sos_layout(path)
                    bridge.write_original_point(original, model, orders, n_free, x, y)
                    result = ORIGINAL_AUDIT.evaluate_original(
                        ORIGINAL_AUDIT.original_model(path), original, 1 << 20)
                    self.assertTrue(ORIGINAL_AUDIT.passed(result["canonical"], 1e-6),
                                    result["canonical"])
                    for key in ("relative_objective_gap", "relative_primal_equality_l2",
                                "relative_dual_equality_l2", "relative_dual_cone_distance"):
                        self.assertAlmostEqual(result["canonical"][key], measures[key],
                                               delta=1e-9, msg=key)
        return layout

    def clarabel(self, npz, solution):
        clarabel_as_chainsdp(npz, solution)

    def test_route_check_model(self):
        with tempfile.TemporaryDirectory() as directory:
            self.chain(route_check_model(Path(directory) / "route.npz"), self.clarabel)

    def test_staged_models(self):
        for seed in range(3):
            with tempfile.TemporaryDirectory() as directory:
                self.chain(staged_sos_model(Path(directory) / "staged.npz", seed), self.clarabel)

    def test_elimination_with_fill(self):
        """The interior-point preset's elimination with fill (design §8) on PushT's chain:
        fewer rows and free columns than without it, more nonzeros, and the chain's audits
        pass on the recovered point."""
        def sizes(layout):
            return layout.meta["rows"], layout.meta["free"], layout.meta["nnz_psd"] + layout.meta["nnz_free"]
        for seed in range(3):
            with tempfile.TemporaryDirectory() as directory:
                path = chained_sos_model(Path(directory) / "chained.npz", seed)
                rows, free, nnz = sizes(self.chain(path, self.clarabel))
                rows0, free0, nnz0 = sizes(self.chain(path, self.clarabel, {"elimination_fill": 0}))
                self.assertLess(rows, rows0)
                self.assertLess(free, free0)
                self.assertGreater(nnz, nnz0)

    def test_free_stationarity_matches_python(self):
        """prefos_recover with free_stationarity (design §10) against the harness's
        chainsdp_bridge.exact_free_dual before recovery, on chains whose reduced problem
        keeps free columns (no elimination with fill): the same recovered point within
        rounding, with the reduced free columns' stationarity exact."""
        for seed in range(2):
            with tempfile.TemporaryDirectory() as directory:
                path = chained_sos_model(Path(directory) / "chained.npz", seed)
                model = read_sos_npz(path)
                with prefos2.Presolver(prefos2.Library(), model, prefos2.Preset.IPM,
                                       options={"elimination_fill": 0}) as presolver:
                    self.assertEqual(presolver.presolve(), prefos2.Status.OK)
                    reduced = presolver.reduced()
                    npz = Path(directory) / "reduced.npz"
                    solution = Path(directory) / "point.npz"
                    layout = bridge.write_npz(reduced, npz)
                    self.assertGreater(layout.n_free, 0)
                    clarabel_as_chainsdp(npz, solution)
                    xr, yr, zr = bridge.read_solution(layout, solution)
                    # Clarabel leaves the free columns stationary to rounding: a residual
                    # of 1e-7 to remove, as a solver at its tolerance leaves.
                    yr = yr + 1e-7 * np.random.default_rng(seed).standard_normal(len(yr))
                    kind = prefos2.Recovery.PRIMAL_DUAL
                    c = presolver.recover(x=xr, y=yr, z=zr, kind=kind, tolerance=1e-6,
                                          free_stationarity=True)
                    report = c["free_report"]
                    self.assertEqual(report["columns"], layout.n_free)
                    self.assertTrue(report["applied"], report)
                    self.assertLess(report["residual_after"], 1e-12)
                    y2, z_all = bridge.exact_free_dual(layout, yr)
                    z2 = np.array(zr)
                    bounded = layout.kind >= bridge.LOWER
                    z2[bounded] = z_all[bounded]
                    python = presolver.recover(x=xr, y=y2, z=z2, kind=kind, tolerance=1e-6)
                    np.testing.assert_array_equal(c["x"], python["x"])
                    scale = max(1.0, float(np.abs(python["y"]).max()))
                    np.testing.assert_allclose(c["y"], python["y"], rtol=0, atol=1e-10 * scale)

    @unittest.skipUnless(CHAINSDP_BIN and Path(CHAINSDP_BIN).exists(), "CHAINSDP_BIN not set")
    def test_through_chainsdp(self):
        def chainsdp(npz, solution):
            subprocess.run([CHAINSDP_BIN, "-f", str(npz), "-o", str(solution), "-e", "1e-9",
                            "-i", "200", "-v", "0"], check=True, capture_output=True,
                           timeout=120)
        with tempfile.TemporaryDirectory() as directory:
            self.chain(route_check_model(Path(directory) / "route.npz"), chainsdp)
            for seed in range(3):
                self.chain(staged_sos_model(Path(directory) / f"staged{seed}.npz", seed),
                           chainsdp)


@unittest.skipUnless(CHAINSDP_BIN and Path(CHAINSDP_BIN).exists(), "CHAINSDP_BIN not set")
class ThroughChainSDP(unittest.TestCase):
    """The hand-made reduced models solved by ChainSDP itself."""

    def test_every_kind(self):
        for seed in range(3):
            model = reduced_model(seed)
            reference = solve_clarabel(model, tolerance=1e-11)
            with tempfile.TemporaryDirectory() as directory:
                npz, solution = Path(directory) / "reduced.npz", Path(directory) / "point.npz"
                layout = bridge.write_npz(model, npz)
                subprocess.run([CHAINSDP_BIN, "-f", str(npz), "-o", str(solution), "-e", "1e-9",
                                "-i", "200", "-v", "0"], check=True, capture_output=True,
                               timeout=120)
                x, y, z = bridge.read_solution(layout, solution)
            result = audit(model, x, y, z)
            self.assertLess(result.max_measure(), 1e-7, result.as_dict())
            self.assertAlmostEqual(model.objective(x), reference.objective,
                                   delta=1e-7 * (1 + abs(reference.objective)))


if __name__ == "__main__":
    unittest.main()
