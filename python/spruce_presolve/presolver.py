# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

"""The presolve of a problem, the recovery of points, and their evaluation."""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import numpy as np

from . import _core
from .problem import Problem, arrays_of, doubles, fault, indices, problem_of


class Point(NamedTuple):
    """A point of a problem, or a certificate: x and z have an entry for every column, y one for every row of A
    and affine_z one for every row of G. None stands for a vector that the kind of the point does not have."""

    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    z: Optional[np.ndarray] = None
    affine_z: Optional[np.ndarray] = None


class Face(NamedTuple):
    """A proper face of affine[cone] or, if not affine, of cones[cone]: the points of the cone whose
    coordinates zero vanish."""

    affine: bool
    cone: int
    zero: np.ndarray


class RecoveryError(RuntimeError):
    """A point that cannot be recovered. Its status is "UNAVAILABLE" when a reduction does not support the
    request, and "NUMERICAL" when no standard multiplier of a face is within the tolerance."""

    def __init__(self, status: str):
        super().__init__(f"the recovery ended with the status {status}")
        self.status = status


# The vectors of every kind of point
_VECTORS = {
    "PRIMAL": ("x",),
    "PRIMAL_DUAL": ("x", "y", "z", "affine_z"),
    "FARKAS": ("y", "z", "affine_z"),
    "RAY": ("x",),
}


def _sizes(arrays: dict) -> Point:
    m, g = (arrays[name][0] if arrays[name] else 0 for name in "AG")
    return Point(arrays["n"], m, arrays["n"], g)


def _point(kind: str, values: tuple, sizes: Point) -> Point:
    """The vectors that a kind of point has; one without entries may be left out."""
    if kind not in _VECTORS:
        raise ValueError(f"kind is {kind!r}, not one of {' '.join(_VECTORS)}")
    vectors = dict(zip(Point._fields, values))
    point = {}
    for name in _VECTORS[kind]:
        size = getattr(sizes, name)
        if vectors[name] is None and size > 0:
            raise ValueError(f"a {kind} point needs {name}")
        point[name] = doubles([] if vectors[name] is None else vectors[name], size, name)
    return Point(**point)


class Presolver:
    """The presolve of a problem.

    Args:
        problem: the problem, of which nothing is retained.
        preset: the options to start from: "IPM" for interior-point solvers, "FIRST_ORDER" for first-order ones.
        options: options of the library by their names, for example time_limit=60 or rule_folding=0.

    Attributes:
        status: "OK", "INFEASIBLE" or "UNBOUNDED_OR_INFEASIBLE". The attributes below are None unless it is "OK".
        reduced: the reduced problem. A is always a matrix there, if need be without rows, and Q is complete.
        columns: the column of the problem that each reduced column is.
        rows: the row of A that each reduced row is, -1 for a row that the presolve generated.
        affine_rows: the row of G that each reduced row of G is.
        faces: the proper faces to which the presolve restricted cones of the problem.
    """

    def __init__(self, problem: Problem, preset: str = "IPM", **options: float):
        arrays = arrays_of(problem)
        self._presolver = _core.Presolver(arrays, preset, {name: float(value) for name, value in options.items()})
        self.status: str = self._presolver.status
        if self.status == "INVALID":
            raise ValueError(fault(arrays))
        self.reduced = self.columns = self.rows = self.affine_rows = self.faces = None
        if self.status == "OK":
            reduced, self.columns, self.rows, self.affine_rows, faces = self._presolver.reduced()
            self.reduced = problem_of(reduced)
            self.faces = [Face(*face) for face in faces]
            self._sizes, self._reduced_sizes = _sizes(arrays), _sizes(reduced)

    def release_reduced(self) -> None:
        """Frees the library's own copy of the reduced problem; `reduced` and the recovery stay as they are."""
        self._presolver.release_reduced()

    def stat(self, key: str) -> float:
        """A statistic of the presolve by its name in spruce.h, for example "seconds" or "reduced_nonzeros"."""
        return self._presolver.stat(key)

    def recover(
        self,
        kind: str,
        x=None,
        y=None,
        z=None,
        affine_z=None,
        *,
        tolerance: float,
        face_normals: bool = False,
        free_stationarity: bool = False,
        free_report: Optional[dict] = None,
    ) -> Point:
        """The point of the problem that a point of the reduced problem stands for.

        Args:
            kind: "PRIMAL" for x; "PRIMAL_DUAL" for x, y, z and affine_z; "FARKAS" for a certificate (y, z,
                affine_z) of infeasibility; "RAY" for a direction x that certifies unboundedness.
            tolerance: the feasibility tolerance of the reduced point.
            face_normals: accept normals to the faces in place of standard multipliers.
            free_stationarity: for PRIMAL_DUAL, correct y so that the stationarity of free columns is exact.
            free_report: a dictionary that takes the report of that correction.

        Raises RecoveryError when the library finds no such point.
        """
        if self.reduced is None:
            raise ValueError(f"the presolve ended with the status {self.status}: there is no reduced problem")
        reduced = _point(kind, (x, y, z, affine_z), self._reduced_sizes)
        point = Point(**{name: np.empty(getattr(self._sizes, name)) for name in _VECTORS[kind]})
        status, report = self._presolver.recover(
            kind, tolerance, face_normals, free_stationarity, reduced, point
        )
        if status == "INVALID":
            raise ValueError(f"the tolerance is {tolerance}, not a finite number of at least 0")
        if status != "OK":
            raise RecoveryError(status)
        if free_report is not None:
            free_report.update(report)
        return point


def evaluate(
    problem: Problem, kind: str, x=None, y=None, z=None, affine_z=None, *, faces: Sequence[Face] = ()
) -> dict:
    """The residuals of a point or certificate of a problem, as spruce.h defines them: primal_objective,
    dual_objective, objective_gap, primal_residual, dual_residual, dual_cone_residual, complementarity and
    certificate_value. With faces, those of a Presolver, multipliers are measured against the faces."""
    arrays = arrays_of(problem)
    point = _point(kind, (x, y, z, affine_z), _sizes(arrays))
    faces = [Face(affine, cone, indices(zero, "zero")) for affine, cone, zero in faces]
    status, residuals = _core.evaluate(arrays, kind, point, faces)
    if status != "OK":
        raise ValueError(fault(arrays))
    return residuals
