# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

"""The Python package. Clarabel solves reduced problems, and what is recovered from its points must meet the
conditions of spruce.h on the problem that was given, computed here with NumPy."""

import contextlib
import gc
import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import clarabel
import numpy as np
import pytest
import scipy.sparse as sp

import spruce_presolve as spruce
from spruce_presolve import Cone, Point, Presolver, Problem
from spruce_presolve.problem import arrays_of

ROOT = Path(__file__).parents[2]
SQRT2 = np.sqrt(2)


# ---- Problems ----


def stacked(p):
    """A, the identity and G as one matrix, whose multipliers are y, z and affine_z, and their numbers of rows."""
    n = len(p.c)
    G = sp.csr_matrix((0, n)) if p.G is None else sp.csr_matrix(p.G)
    return sp.vstack([sp.csr_matrix(p.A), sp.identity(n), G], format="csr"), (len(p.row_lower), n, G.shape[0])


def hessian(p):
    H = sp.csr_matrix((len(p.c), len(p.c))) if p.Q is None else sp.csr_matrix(p.Q)
    return H if p.R is None else H + sp.csr_matrix(p.R).T @ sp.diags(p.D) @ sp.csr_matrix(p.R)


def linear(rng, extra=None):
    """An LP with the strictly feasible point `start`, and with rows and columns that a presolve removes. The
    columns of `extra` follow: free ones with costs, which the rows hold too."""
    start, cost = (np.zeros(0), np.zeros(0)) if extra is None else extra
    start = np.concatenate([rng.uniform(1, 2, 12), start])
    n = len(start)
    A = rng.integers(-3, 4, (6, n)) * (rng.random((6, n)) < 0.6)
    A = np.vstack([A, 2 * A[0], np.eye(1, n, 3), np.zeros((1, n))])
    activity = A @ start
    col_upper = np.full(n, np.inf)
    col_upper[:4] = 3
    col_lower = np.concatenate([np.zeros(12), np.full(n - 12, -np.inf)])
    col_lower[5] = col_upper[5] = start[5]
    p = Problem(
        c=np.concatenate([rng.integers(1, 9, 12).astype(float), cost]),
        A=sp.csr_matrix(A, dtype=float),
        row_lower=activity - [0, 0, 1, 1, np.inf, np.inf, 1, 0.5, 0],
        row_upper=activity + [0, 0, 1, np.inf, 1, 1, 1, np.inf, 1],
        col_lower=col_lower,
        col_upper=col_upper,
    )
    return p, start


def with_hessian(rng):
    p, _ = linear(rng)
    M = rng.integers(-2, 3, (5, 12))
    p.Q = sp.csr_matrix(M.T @ M + np.eye(12))
    return p


def with_factor(rng):
    p, _ = linear(rng)
    p.R = sp.csr_matrix(rng.integers(-2, 3, (5, 12)), dtype=float)
    p.D = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
    return p


INTERIOR = {"SOC": np.array([2, 0.3, -0.2, 0.4]), "PSD": np.array([1, 0.1, 1, 0.2, 0.1, 1])}


def with_direct_cone(type, rng):
    v = INTERIOR[type]
    p, _ = linear(rng, (v, v))
    p.cones = [Cone(type, order=3 if type == "PSD" else 0, index=12 + np.arange(len(v)))]
    return p


def with_affine_cone(type, rng):
    p, start = linear(rng)
    v = INTERIOR[type]
    p.G = sp.csr_matrix(rng.integers(-2, 3, (len(v), 12)), dtype=float)
    p.h = v - p.G @ start
    p.affine = [Cone(type, dim=len(v), order=3 if type == "PSD" else 0)]
    return p


PROBLEMS = {
    "linear": lambda rng: linear(rng)[0],
    "hessian": with_hessian,
    "factor": with_factor,
    "direct SOC": lambda rng: with_direct_cone("SOC", rng),
    "direct PSD": lambda rng: with_direct_cone("PSD", rng),
    "affine SOC": lambda rng: with_affine_cone("SOC", rng),
    "affine PSD": lambda rng: with_affine_cone("PSD", rng),
}


# ---- Clarabel ----


def solve(p):
    """The status of Clarabel, and its point or certificate in the convention of Spruce."""
    K, (m, n, g) = stacked(p)
    h = np.zeros(0) if p.h is None else p.h
    lower, upper = np.append(p.row_lower, p.col_lower), np.append(p.row_upper, p.col_upper)
    equal = np.flatnonzero(lower == upper)
    above = np.flatnonzero((lower < upper) & np.isfinite(upper))
    below = np.flatnonzero((lower < upper) & np.isfinite(lower))
    members = np.concatenate([np.zeros(0, int), *(m + np.asarray(cone.index) for cone in p.cones or [])])
    rows = np.concatenate([equal, above, below, members, m + n + np.arange(g)])
    b = np.concatenate([upper[equal], upper[above], -lower[below], np.zeros(len(members)), h])
    sign = np.where(np.arange(len(rows)) < len(equal) + len(above), 1.0, -1.0)
    S = sp.csr_matrix((sign, (np.arange(len(rows)), rows)), shape=(len(rows), K.shape[0]))
    cones = [clarabel.ZeroConeT(len(equal)), clarabel.NonnegativeConeT(len(above) + len(below))]
    for cone in [*(p.cones or []), *(p.affine or [])]:
        is_psd = cone.type == "PSD"
        cones.append(clarabel.PSDTriangleConeT(cone.order) if is_psd else clarabel.SecondOrderConeT(cone.dim))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_feas = settings.tol_gap_abs = settings.tol_gap_rel = 1e-10
    P = sp.triu(hessian(p), format="csc")
    solution = clarabel.DefaultSolver(P, p.c, sp.csc_matrix(S @ K), b, cones, settings).solve()
    y, z, affine_z = np.split(S.T @ np.array(solution.z), [m, m + n])
    return str(solution.status), Point(np.array(solution.x), y, z, affine_z)


# ---- The conditions of spruce.h ----


def violation(type, v):
    """How far v is from a cone that is its own dual."""
    if type == "SOC":
        return max(0, np.linalg.norm(v[1:]) - v[0])
    order = int(np.sqrt(2 * len(v)))
    X = np.zeros((order, order))
    X[np.tril_indices(order)] = v / SQRT2
    X = X + X.T
    X[np.diag_indices(order)] /= SQRT2
    return max(0, -np.linalg.eigvalsh(X)[0])


def parts(p, values, multipliers):
    """Values of the stacked rows and their multipliers: those with sides, and the pairs of every cone."""
    (m, n, _), sided = stacked(p)[1], np.ones(len(p.row_lower) + len(p.c), dtype=bool)
    cones, at = [], m + n
    for cone in p.cones or []:
        rows = m + np.asarray(cone.index)
        sided[rows] = False
        cones.append((cone.type, values[rows], -multipliers[rows]))
    for cone in p.affine or []:
        cones.append((cone.type, values[at : at + cone.dim], -multipliers[at : at + cone.dim]))
        at += cone.dim
    sides = np.append(p.row_lower, p.col_lower)[sided], np.append(p.row_upper, p.col_upper)[sided]
    return values[: m + n][sided], multipliers[: m + n][sided], *sides, cones


def check_optimal(p, point, tolerance):
    K, (m, n, g) = stacked(p)
    multipliers = np.concatenate([point.y, point.z, point.affine_z])
    gradient = hessian(p) @ point.x + p.c
    assert np.abs(gradient + K.T @ multipliers).max() < tolerance
    offset = np.concatenate([np.zeros(m + n), np.zeros(0) if p.h is None else p.h])
    values, normals, lower, upper, cones = parts(p, K @ point.x + offset, multipliers)
    assert (values > lower - tolerance).all() and (values < upper + tolerance).all()
    slack = np.where(normals > 0, upper - values, values - lower)
    assert (np.abs(normals) * np.minimum(slack, 1)).max() < tolerance
    for type, value, multiplier in cones:
        assert violation(type, value) < tolerance and violation(type, multiplier) < tolerance
        assert abs(value @ multiplier) < tolerance


def check_infeasible(p, point, tolerance):
    K, (m, n, g) = stacked(p)
    multipliers = np.concatenate([point.y, point.z, point.affine_z])
    assert np.abs(K.T @ multipliers).max() < tolerance
    _, normals, lower, upper, cones = parts(p, np.zeros(K.shape[0]), multipliers)
    normals = np.where(np.abs(normals) < tolerance, 0, normals)
    support = np.where(normals > 0, upper, lower)[normals != 0] @ normals[normals != 0]
    assert all(violation(type, multiplier) < tolerance for type, _, multiplier in cones)
    assert support - (0 if p.h is None else p.h @ point.affine_z) < -100 * tolerance


def check_unbounded(p, x, tolerance):
    K, _ = stacked(p)
    values, _, lower, upper, cones = parts(p, K @ x, np.zeros(K.shape[0]))
    assert (values[np.isfinite(lower)] > -tolerance).all() and (values[np.isfinite(upper)] < tolerance).all()
    assert all(violation(type, value) < tolerance for type, value, _ in cones)
    assert np.abs(hessian(p) @ x).max() < tolerance and p.c @ x < -100 * tolerance


# ---- Recovery ----


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("preset", ["IPM", "FIRST_ORDER"])
@pytest.mark.parametrize("name", PROBLEMS)
def test_optimal_points(name, preset, seed):
    p = PROBLEMS[name](np.random.default_rng(seed))
    presolver = Presolver(p, preset)
    reduced = presolver.reduced
    assert presolver.status == "OK" and 0 < len(reduced.c) < len(p.c) and reduced.A.shape[0] < p.A.shape[0]
    status, solution = solve(reduced)
    assert status == "Solved"
    point = presolver.recover("PRIMAL_DUAL", *solution, tolerance=1e-7)
    check_optimal(p, point, 1e-5)
    assert max(list(spruce.evaluate(p, "PRIMAL_DUAL", *point).values())[2:]) < 1e-6
    objective = [0.5 * x @ hessian(q) @ x + q.c @ x + q.c0 for q, x in ((p, point.x), (reduced, solution.x))]
    assert objective[0] == pytest.approx(objective[1], abs=1e-6)
    primal = presolver.recover("PRIMAL", solution.x, tolerance=1e-7)
    np.testing.assert_array_equal(primal.x, point.x)
    assert primal.y is primal.z is primal.affine_z is None


def infeasible(rng):
    """Rows and an affine cone of which a combination reads 0 <= -1, over free columns; two rows coincide."""
    A, G = rng.integers(-4, 5, (6, 5)).astype(float), rng.integers(-4, 5, (4, 5)).astype(float)
    upper, h = rng.integers(1, 9, 6).astype(float), rng.integers(-4, 5, 4).astype(float)
    weights, multiplier = rng.integers(1, 4, 6), INTERIOR["SOC"]
    A = np.vstack([A, multiplier @ G - weights @ A, 2 * A[0]])
    upper = np.concatenate([upper, [-weights @ upper - multiplier @ h - 1], 2 * upper[:1]])
    free = np.full(5, np.inf)
    return Problem(np.ones(5), A, np.full(8, -np.inf), upper, -free, free, G=G, h=h, affine=[Cone("SOC", 4)])


def unbounded(rng):
    """Rows, bounds and an affine cone that (1, ..., 1) keeps to, with a cost that falls along it; two rows
    coincide."""
    A, G = rng.integers(-4, 5, (4, 6)).astype(float), rng.integers(-4, 5, (4, 6)).astype(float)
    A[:, 5] = -1 - A[:, :5].sum(axis=1)
    G[:, 5] = INTERIOR["SOC"] - G[:, :5].sum(axis=1)
    c = rng.integers(-4, 5, 6).astype(float)
    c[5] = -1 - c[:5].sum()
    p = Problem(c, np.vstack([A, 2 * A[0]]), np.full(5, -np.inf), np.array([3, 2, 1, 2, 6.0]))
    p.col_lower, p.col_upper = np.zeros(6), np.full(6, np.inf)
    p.G, p.h, p.affine = G, INTERIOR["SOC"], [Cone("SOC", 4)]
    return p


@pytest.mark.parametrize("seed", range(4))
def test_certificates(seed):
    p = infeasible(np.random.default_rng(seed))
    presolver = Presolver(p)
    status, certificate = solve(presolver.reduced)
    assert presolver.status == "OK" and status == "PrimalInfeasible"
    point = presolver.recover("FARKAS", *certificate, tolerance=1e-7)
    assert point.x is None
    check_infeasible(p, point, 1e-6)
    assert spruce.evaluate(p, "FARKAS", *point)["certificate_value"] < 0

    p = unbounded(np.random.default_rng(seed))
    presolver = Presolver(p)
    status, certificate = solve(presolver.reduced)
    assert presolver.status == "OK" and status == "DualInfeasible"
    point = presolver.recover("RAY", certificate.x, tolerance=1e-7)
    assert point.y is None
    check_unbounded(p, point.x, 1e-6)
    assert spruce.evaluate(p, "RAY", *point)["certificate_value"] < 0


def test_faces():
    """min <C, X> with tr X = 1 and X_22 = 0, which leaves the face of the X whose last row vanishes."""
    C = np.array([2, SQRT2, 2, 0.5, 0.3, -1])
    A = np.array([[0, 0, 0, 0, 0, 1], [1, 0, 1, 0, 0, 1.0]])
    p = Problem(C, A, np.array([0, 1.0]), np.array([0, 1.0]), np.full(6, -np.inf), np.full(6, np.inf))
    p.cones = [Cone("PSD", order=3, index=range(6))]
    presolver = Presolver(p)
    (face,) = presolver.faces
    assert (face.affine, face.cone, face.zero.tolist()) == (False, 0, [3, 4, 5])
    assert presolver.columns.tolist() == [0, 1, 2] and presolver.rows.tolist() == [1]
    # the smallest eigenvalue of [2 1; 1 2] is 1, with the eigenvector (1, -1) / sqrt(2)
    x, y, z = [0.5, -0.5 * SQRT2, 0.5], [-1.0], [-1.0, -SQRT2, -1.0]
    point = presolver.recover("PRIMAL_DUAL", x, y, z, tolerance=1e-6, face_normals=True)
    np.testing.assert_allclose(point.x, [0.5, -0.5 * SQRT2, 0.5, 0, 0, 0], atol=1e-12)
    assert spruce.evaluate(p, "PRIMAL_DUAL", *point)["dual_cone_residual"] > 0.1
    assert max(list(spruce.evaluate(p, "PRIMAL_DUAL", *point, faces=presolver.faces).values())[2:]) < 1e-12
    # off the face C - I is not semidefinite for any multiplier of X_22 = 0
    with pytest.raises(spruce.RecoveryError) as error:
        presolver.recover("PRIMAL_DUAL", x, y, z, tolerance=1e-6)
    assert error.value.status == "NUMERICAL"


def test_free_stationarity():
    """An error in the reduced y leaves a gradient in the free column x0, which the correction takes away."""
    p = Problem([1.0, 3, 2], [[1, 1, 2], [1, -1, 3]], [1, 1], [1, 1], col_lower=[-np.inf, 0, 0])
    presolver = Presolver(p, rule_elimination=0, rule_block_elimination=0)
    assert len(presolver.columns) == 3
    solution, report = Point([1, 0, 0], [-1.5 + 1e-6, 0.5], [0, -1, -0.5]), {}
    point = presolver.recover("PRIMAL_DUAL", *solution, tolerance=1e-4)
    assert 1 + point.y.sum() == pytest.approx(1e-6)
    for _ in range(2):
        point = presolver.recover(
            "PRIMAL_DUAL", *solution, tolerance=1e-4, free_stationarity=True, free_report=report
        )
        assert 1 + point.y.sum() == pytest.approx(0, abs=1e-12)
        assert report["columns"] == 1 and report["applied"] and not report["refused"]
        assert report["residual"] == pytest.approx(1e-6) and report["residual_after"] < 1e-12
        presolver.release_reduced()


# ---- Input and output ----


def test_statuses():
    bounds = {"col_lower": [2.0], "col_upper": [1.0]}
    for p, status in ((Problem([1.0], **bounds), "INFEASIBLE"), (Problem([1.0]), "UNBOUNDED_OR_INFEASIBLE")):
        presolver = Presolver(p)
        assert presolver.status == status and presolver.reduced is presolver.rows is presolver.faces is None
        with pytest.raises(ValueError, match=status):
            presolver.recover("PRIMAL", tolerance=1e-8)


@pytest.mark.parametrize("name", PROBLEMS)
def test_matrix_types(name):
    """Every kind of matrix, with either type of index, gives the same reduced problem."""
    p = PROBLEMS[name](np.random.default_rng(0))
    expected = Presolver(p).reduced

    def wide(M):
        M = sp.csr_matrix(M)
        M.indptr, M.indices = M.indptr.astype(np.int64), M.indices.astype(np.int64)
        return M

    for convert in (wide, sp.csc_matrix, sp.coo_matrix, sp.csr_array, sp.csr_matrix.toarray):
        fields = {name: convert(getattr(p, name)) for name in "AQRG" if getattr(p, name) is not None}
        reduced = Presolver(Problem(**{**vars(p), **fields})).reduced
        np.testing.assert_equal(arrays_of(reduced), arrays_of(expected))
    # a reduced problem is a problem; the upper triangle of Q is all that counts
    assert expected.Q is None or abs(expected.Q - expected.Q.T).max() == 0
    assert Presolver(expected).status == "OK"


@pytest.mark.parametrize(
    "type, inside, outside",
    [
        ("NONNEGATIVE", [1, 0, 2], [1, -0.1, 2]),
        ("SOC", [1, 0.6, 0.8], [1, 0.7, 0.8]),
        ("RSOC", [1, 2, 2], [1, 2, 2.1]),
        ("PSD", [1, SQRT2, 1], [1, 1.1 * SQRT2, 1]),
        ("EXP", [1, 1, 2.8], [1, 1, 2.7]),
        ("POW", [1, 16, 8], [1, 16, 8.1]),
    ],
)
def test_cones(type, inside, outside):
    """Points in and out of every cone, direct and affine, and the cone in the reduced problem."""
    shape = {"order": 2 if type == "PSD" else 0, "alpha": 0.25 if type == "POW" else 0.0}
    order = [2, 0, 1]
    direct = Problem(np.ones(3), np.ones((1, 3)), [1], [9], cones=[Cone(type, index=order, **shape)])
    affine = Problem(np.ones(3), np.ones((1, 3)), [1], [9], G=np.eye(3)[order], h=np.zeros(3))
    affine.affine = [Cone(type, 3, **shape)]
    for p in (direct, affine):
        for v, is_inside in ((inside, True), (outside, False)):
            x = np.zeros(3)
            x[order] = v
            p.row_upper = [x.sum()]
            assert (spruce.evaluate(p, "PRIMAL", x)["primal_residual"] < 1e-12) == is_inside
        reduced = Presolver(p, rule_folding=0).reduced
        kept = [(cone.type, cone.dim, cone.order, cone.alpha) for cone in reduced.cones + reduced.affine]
        assert kept == ([] if type == "NONNEGATIVE" else [(type, 3, *shape.values())])  # orthants become bounds


@pytest.mark.parametrize(
    "p",
    [
        Problem([]),
        Problem([0.0, 0.0]),
        Problem([1.0, 0.0], np.zeros((0, 2)), col_lower=[0, 0]),
        Problem(G=sp.csc_matrix((2, 3)), h=[2, 1], affine=[Cone("SOC", 2)]),
    ],
)
def test_empty_parts(p):
    presolver = Presolver(p)
    assert presolver.status == "OK" and presolver.reduced.A.shape == (0, 0)
    x = presolver.recover("PRIMAL", tolerance=0).x
    assert len(x) == presolver.stat("columns") and not x.any()


def test_arrays_are_not_copied():
    """The library reads arrays of its own types where they are."""
    p = with_factor(np.random.default_rng(0))
    arrays = arrays_of(p)
    for name in ("c", "row_lower", "row_upper", "col_lower", "col_upper", "D"):
        assert arrays[name] is getattr(p, name)
    for name in "AR":
        _, _, col, val = arrays[name]
        assert np.shares_memory(col, getattr(p, name).indices) and np.shares_memory(val, getattr(p, name).data)
    strided = np.repeat(p.c, 2)[::2]
    np.testing.assert_equal(arrays_of(Problem(**{**vars(p), "c": strided})), arrays)


def test_arrays_outlive_the_presolver():
    p = with_affine_cone("PSD", np.random.default_rng(0))
    presolver = Presolver(p)
    point = presolver.recover("PRIMAL_DUAL", *solve(presolver.reduced)[1], tolerance=1e-7)
    arrays = [presolver.columns, presolver.rows, presolver.affine_rows, *point, *(f.zero for f in presolver.faces)]
    arrays += [v for v in vars(presolver.reduced).values() if isinstance(v, np.ndarray)]
    arrays += [presolver.reduced.A.data, presolver.reduced.A.indices, presolver.reduced.G.data]
    copies = [array.copy() for array in arrays]
    del presolver
    gc.collect()
    for _ in range(20):
        Presolver(with_hessian(np.random.default_rng(1)))
    for array, copy in zip(arrays, copies):
        np.testing.assert_array_equal(array, copy)
        array[:] = 0  # they belong to the caller


def test_threads():
    """Two threads, each with a presolver of its own, and then both with the same one."""

    def recovered(presolver):
        return presolver.recover("PRIMAL", np.ones(len(presolver.columns)), tolerance=1e-8).x

    problems = [with_direct_cone(type, np.random.default_rng(0)) for type in ("SOC", "PSD")]
    expected = [recovered(Presolver(p)) for p in problems]
    shared = Presolver(problems[0])
    with ThreadPoolExecutor(2) as pool:
        for k, x in enumerate(pool.map(lambda k: recovered(Presolver(problems[k % 2])), range(200))):
            np.testing.assert_array_equal(x, expected[k % 2])
        for x in pool.map(lambda _: recovered(shared), range(200)):
            np.testing.assert_array_equal(x, expected[0])


def raw(data, indices, indptr):
    """A matrix of two columns whose arrays SciPy has not looked at."""
    M = sp.csr_matrix((len(indptr) - 1, 2))
    M.data, M.indices, M.indptr = np.array(data, float), np.array(indices), np.array(indptr)
    return M


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"c": None}, "no c, no bounds of x and no matrix"),
        ({"c": [1, np.nan]}, "c has an entry that is not finite"),
        ({"c": [[1, 2]]}, r"c has the shape \(1, 2\)"),
        ({"c0": np.inf}, "c0 has an entry that is not finite"),
        ({"col_lower": [0]}, r"col_lower has the shape \(1,\), not \(2,\)"),
        ({"col_lower": [0, np.nan]}, "col_lower has an entry that is nan"),
        ({"A": np.ones((1, 3))}, r"A has the shape \(1, 3\), and the problem 2 columns"),
        ({"A": np.ones((1, 2)), "row_upper": [1, 1]}, "row_upper has the shape"),
        ({"A": [[1, np.inf]]}, "A has an entry that is not finite"),
        ({"A": raw([1, 1], [0, 2], [0, 2])}, "A has an entry in a column outside 0, ..., 1"),
        ({"A": raw([1, 1], [0, 2**32 + 1], [0, 2])}, "the columns of A must hold whole numbers below"),
        ({"A": raw([1, 1], [1, 1], [0, 2])}, "A has two entries at one place"),
        ({"A": raw([1, 1], [0, 1], [0, 2, 1, 2])}, "the row starts of A decrease"),
        ({"Q": np.ones((3, 2))}, r"Q has the shape \(3, 2\)"),
        ({"Q": [[1, np.nan], [0, 1]]}, "Q has an entry that is not finite"),
        ({"R": np.ones((1, 2))}, "the problem has R, but no D"),
        ({"G": np.ones((1, 2))}, "the problem has G, but no h"),
        ({"G": np.ones((3, 2)), "h": np.ones(3), "affine": [Cone("SOC", 2)]}, "G has 3 rows, and the cones of affine 2"),
        ({"affine": [Cone("SOC", index=[0, 1])]}, "affine cones take the rows of G"),
        ({"cones": [Cone("SOC", 2)]}, "must have an index of 2 columns"),
        ({"cones": [Cone("BALL", index=[0, 1])]}, "type of a cone is 'BALL', not one of NONNEGATIVE SOC"),
        ({"cones": [Cone("SOC", index=[0, 0.5])]}, "whole numbers"),
        ({"cones": [Cone("SOC", index=[0, 2])]}, "a cone has a column outside"),
        ({"cones": [Cone("SOC", index=[0, 0])]}, "a column is twice in the cones"),
        ({"cones": [Cone("SOC", index=[0, 1])], "col_lower": [0, 0]}, "other than NONNEGATIVE has a bound"),
        ({"cones": [Cone("PSD", 2, index=[0, 1])]}, r"cones\[0\] is a PSD cone with dim 2, order 0"),
    ],
)
def test_invalid_problems(arguments, message):
    p = Problem(**{"c": [1.0, 1.0], **arguments})
    with pytest.raises(ValueError, match=message):
        Presolver(p)
    with pytest.raises(ValueError, match=message):
        spruce.evaluate(p, "PRIMAL", [0.0, 0.0])


def test_invalid_arguments():
    p = linear(np.random.default_rng(0))[0]
    with pytest.raises(ValueError, match="the SOC cone has no dim"):
        Cone("SOC")
    with pytest.raises(ValueError, match="the PSD cone has no order"):
        Cone("PSD", index=[0, 1, 2])
    with pytest.raises(ValueError, match="there is no option 'speed'"):
        Presolver(p, speed=11)
    with pytest.raises(ValueError, match="the option rule_folding cannot be 2"):
        Presolver(p, rule_folding=2)
    with pytest.raises(ValueError, match="preset is 'GPU', not one of IPM FIRST_ORDER"):
        Presolver(p, "GPU")
    presolver = Presolver(p)
    with pytest.raises(ValueError, match="there is no statistic 'speed'"):
        presolver.stat("speed")
    x = np.zeros(len(presolver.columns))
    with pytest.raises(ValueError, match="kind is 'DUAL', not one of PRIMAL"):
        presolver.recover("DUAL", x, tolerance=1e-8)
    with pytest.raises(ValueError, match="a FARKAS point needs y"):
        presolver.recover("FARKAS", tolerance=1e-8)
    with pytest.raises(ValueError, match="x has the shape"):
        presolver.recover("PRIMAL", x[1:], tolerance=1e-8)
    for tolerance in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="the tolerance is"):
            presolver.recover("PRIMAL", x, tolerance=tolerance)
    with pytest.raises(ValueError, match="a face"):
        spruce.evaluate(p, "PRIMAL", np.zeros(len(p.c)), faces=[spruce.Face(False, 0, [0])])


def test_options_and_statistics():
    p = linear(np.random.default_rng(0))[0]
    presolver = Presolver(p, time_limit=60)
    assert presolver.stat("columns") == len(p.c) and presolver.stat("reduced_columns") == len(presolver.columns)
    assert presolver.stat("records") > 0 and presolver.stat("drop_row.records") > 0
    options = {"rule_parallel_rows": 0, "threads": 1}
    assert Presolver(p, "FIRST_ORDER", **options).stat("parallel_rows.calls") == 0


# ---- The repository ----


def test_version():
    """That of the library is that of CMakeLists.txt, which the package takes."""
    assert f"project(Spruce VERSION {spruce.__version__} " in (ROOT / "CMakeLists.txt").read_text()


@pytest.mark.parametrize("name", ["README.md", "python/README.md"])
def test_readme(name):
    """The example prints what the README says."""
    text = (ROOT / name).read_text(encoding="utf-8")
    example, printed = re.search(r"```python\n(.*?)```.*?```text\n(.*?)```", text, re.DOTALL).groups()
    with contextlib.redirect_stdout(io.StringIO()) as output:
        exec(example, {})
    assert output.getvalue() == printed
