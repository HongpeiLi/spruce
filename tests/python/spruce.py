# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""ctypes binding of the Spruce public API (include/spruce/spruce.h).

The library path comes from the ``path`` argument, else the environment variable
SPRUCE_LIB, else the shared library in the repository's ``build`` directory.

Loading never fails: a missing file or symbol is recorded, ``Library.available`` (the
presolve path) or ``Library.complete`` (every function) is False, ``Library.reason()``
says why, and any call that needs a missing symbol raises SpruceUnavailable naming it.

Layer by layer:

* structures and enums mirror the header one to one (test_spruce_binding.py compares
  sizes, offsets and enum values with the header through a compiled probe);
* ``Problem`` builds a SpruceProblem from a models.Model and keeps every array alive for
  as long as the structure exists (``int64`` row starts, ``int32`` columns, the upper
  triangle of Q, cone index arrays);
* ``read_problem`` copies a SpruceProblem (for instance the reduced problem) back into a
  Model with numpy/scipy arrays;
* ``Presolver`` wraps create / presolve / reduced / release_reduced / recover (PRIMAL,
  PRIMAL_DUAL, FARKAS, RAY) / faces / free, and ``evaluate`` wraps spruce_evaluate and,
  with faces, spruce_evaluate_faces.
"""

from __future__ import annotations

import ctypes as ct
import enum
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from models import CONE_TYPES, Cone, Model, canonical_csr

DEFAULT_LIBRARY = str(Path(__file__).resolve().parents[2] / "build" / (
    "libspruce.dylib" if sys.platform == "darwin" else
    "spruce.dll" if sys.platform == "win32" else "libspruce.so"))


class Status(enum.IntEnum):
    OK = 0
    INFEASIBLE = 1
    UNBOUNDED_OR_INFEASIBLE = 2
    INVALID = 3
    NO_MEMORY = 4
    UNAVAILABLE = 5
    NUMERICAL = 6


class ConeType(enum.IntEnum):
    NONNEGATIVE = 0
    SOC = 1
    RSOC = 2
    PSD = 3
    EXP = 4
    POW = 5


class Preset(enum.IntEnum):
    IPM = 0
    FIRST_ORDER = 1


class Recovery(enum.IntEnum):
    PRIMAL = 0
    PRIMAL_DUAL = 1
    FARKAS = 2
    RAY = 3


# C enumerator names, for the header comparison in the tests.
ENUMS = {
    "SpruceStatus": (Status, "SPRUCE_"),
    "SpruceConeType": (ConeType, "SPRUCE_"),
    "SprucePreset": (Preset, "SPRUCE_PRESET_"),
    "SpruceRecovery": (Recovery, "SPRUCE_"),
}


class SpruceSparse(ct.Structure):
    _fields_ = [
        ("rows", ct.c_int32),
        ("cols", ct.c_int32),
        ("nnz", ct.c_int64),
        ("row_start", ct.POINTER(ct.c_int64)),
        ("col", ct.POINTER(ct.c_int32)),
        ("val", ct.POINTER(ct.c_double)),
    ]


class SpruceCone(ct.Structure):
    _fields_ = [
        ("type", ct.c_int),
        ("dim", ct.c_int32),
        ("order", ct.c_int32),
        ("alpha", ct.c_double),
        ("index", ct.POINTER(ct.c_int32)),
    ]


class SpruceProblem(ct.Structure):
    _fields_ = [
        ("n", ct.c_int32),
        ("A", SpruceSparse),
        ("row_lower", ct.POINTER(ct.c_double)),
        ("row_upper", ct.POINTER(ct.c_double)),
        ("col_lower", ct.POINTER(ct.c_double)),
        ("col_upper", ct.POINTER(ct.c_double)),
        ("c", ct.POINTER(ct.c_double)),
        ("c0", ct.c_double),
        ("Q", SpruceSparse),
        ("R", SpruceSparse),
        ("D", ct.POINTER(ct.c_double)),
        ("n_cones", ct.c_int32),
        ("cones", ct.POINTER(SpruceCone)),
        ("G", SpruceSparse),
        ("h", ct.POINTER(ct.c_double)),
        ("n_affine", ct.c_int32),
        ("affine", ct.POINTER(SpruceCone)),
    ]


class SpruceFreeReport(ct.Structure):
    _fields_ = [
        ("columns", ct.c_int32),
        ("rows", ct.c_int32),
        ("iterations", ct.c_int32),
        ("applied", ct.c_int32),
        ("refused", ct.c_int32),
        ("residual", ct.c_double),
        ("residual_after", ct.c_double),
        ("step", ct.c_double),
        ("move", ct.c_double),
        ("seconds", ct.c_double),
    ]


class SpruceRequest(ct.Structure):
    _fields_ = [
        ("kind", ct.c_int),
        ("face_normals", ct.c_int),
        ("tolerance", ct.c_double),
        ("free_stationarity", ct.c_int),
        ("free_report", ct.POINTER(SpruceFreeReport)),
    ]


class SprucePoint(ct.Structure):
    _fields_ = [
        ("x", ct.POINTER(ct.c_double)),
        ("y", ct.POINTER(ct.c_double)),
        ("z", ct.POINTER(ct.c_double)),
        ("affine_z", ct.POINTER(ct.c_double)),
    ]


class SprucePointView(ct.Structure):
    _fields_ = SprucePoint._fields_


class SpruceResiduals(ct.Structure):
    _fields_ = [
        ("primal_objective", ct.c_double),
        ("dual_objective", ct.c_double),
        ("objective_gap", ct.c_double),
        ("primal_residual", ct.c_double),
        ("dual_residual", ct.c_double),
        ("dual_cone_residual", ct.c_double),
        ("complementarity", ct.c_double),
        ("certificate_value", ct.c_double),
    ]


class SpruceFace(ct.Structure):
    _fields_ = [
        ("affine", ct.c_int32),
        ("cone", ct.c_int32),
        ("n_zero", ct.c_int32),
        ("zero", ct.POINTER(ct.c_int32)),
    ]


STRUCTS = {
    "SpruceSparse": SpruceSparse,
    "SpruceCone": SpruceCone,
    "SpruceProblem": SpruceProblem,
    "SpruceFreeReport": SpruceFreeReport,
    "SpruceRequest": SpruceRequest,
    "SprucePoint": SprucePoint,
    "SprucePointView": SprucePointView,
    "SpruceResiduals": SpruceResiduals,
    "SpruceFace": SpruceFace,
}

_problem_p = ct.POINTER(SpruceProblem)
_void_pp = ct.POINTER(ct.c_void_p)
FUNCTIONS = {
    "spruce_options_create": (ct.c_void_p, [ct.c_int]),
    "spruce_options_set": (ct.c_int, [ct.c_void_p, ct.c_char_p, ct.c_double]),
    "spruce_options_get": (ct.c_int, [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_double)]),
    "spruce_options_free": (None, [ct.c_void_p]),
    "spruce_create": (ct.c_int, [_problem_p, ct.c_void_p, _void_pp]),
    "spruce_presolve": (ct.c_int, [ct.c_void_p]),
    "spruce_reduced": (_problem_p, [ct.c_void_p]),
    "spruce_release_reduced": (None, [ct.c_void_p]),
    "spruce_free": (None, [ct.c_void_p]),
    "spruce_recover": (ct.c_int, [ct.c_void_p, ct.POINTER(SpruceRequest),
                                  ct.POINTER(SprucePointView), ct.POINTER(SprucePoint)]),
    "spruce_evaluate": (ct.c_int, [_problem_p, ct.c_int, ct.POINTER(SprucePointView),
                                   ct.POINTER(SpruceResiduals)]),
    "spruce_status_string": (ct.c_char_p, [ct.c_int]),
    "spruce_version": (ct.c_int, []),
    "spruce_stat": (ct.c_int, [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_double)]),
    "spruce_reduced_indices": (ct.c_int, [ct.c_void_p, ct.POINTER(ct.POINTER(ct.c_int32)),
                                          ct.POINTER(ct.POINTER(ct.c_int32))]),
    "spruce_reduced_affine_indices": (ct.c_int, [ct.c_void_p,
                                                 ct.POINTER(ct.POINTER(ct.c_int32))]),
    "spruce_faces": (ct.c_int, [ct.c_void_p, ct.POINTER(ct.c_int32),
                                ct.POINTER(ct.POINTER(SpruceFace))]),
    "spruce_evaluate_faces": (ct.c_int, [_problem_p, ct.c_int, ct.POINTER(SprucePointView),
                                         ct.c_int32, ct.POINTER(SpruceFace),
                                         ct.POINTER(SpruceResiduals)]),
}
PRESOLVE_FUNCTIONS = ("spruce_options_create", "spruce_options_set", "spruce_options_free",
                      "spruce_create", "spruce_presolve", "spruce_reduced", "spruce_free",
                      "spruce_recover")


class SpruceUnavailable(RuntimeError):
    """The Spruce library, or a function a call needs, is not available."""


def status_name(code):
    try:
        return Status(code).name
    except ValueError:
        return f"STATUS_{code}"


class Library:
    """The Spruce shared library. Never raises on load; see ``available``."""

    def __init__(self, path=None):
        self.path = str(path or os.environ.get("SPRUCE_LIB") or DEFAULT_LIBRARY)
        self.error = None
        self.missing = []
        self.functions = {}
        try:
            self.cdll = ct.CDLL(self.path)
        except OSError as error:
            self.cdll = None
            self.error = f"cannot load {self.path}: {error}"
            self.missing = list(FUNCTIONS)
            return
        for name, (restype, argtypes) in FUNCTIONS.items():
            try:
                function = getattr(self.cdll, name)
            except AttributeError:
                self.missing.append(name)
                continue
            function.restype = restype
            function.argtypes = argtypes
            self.functions[name] = function

    @property
    def available(self):
        """The presolve path (options, create, presolve, reduced, recover, free) is
        present; spruce_evaluate and spruce_release_reduced are optional."""
        return self.error is None and self.has(*PRESOLVE_FUNCTIONS)

    @property
    def complete(self):
        """Every function of the public header is present."""
        return self.error is None and not self.missing

    def has(self, *names):
        return all(name in self.functions for name in names)

    def reason(self):
        if self.error:
            return self.error
        if not self.available:
            absent = [name for name in PRESOLVE_FUNCTIONS if name not in self.functions]
            return f"{self.path} lacks {', '.join(absent)}"
        if self.missing:
            return f"presolve available; {self.path} lacks {', '.join(self.missing)}"
        return "complete"

    def require(self, *names):
        names = names or tuple(FUNCTIONS)
        absent = [name for name in names if name not in self.functions]
        if self.error or absent:
            raise SpruceUnavailable(self.error or f"{self.path} lacks {', '.join(absent)}")

    def call(self, name, *args):
        self.require(name)
        return self.functions[name](*args)

    def status_string(self, code):
        if "spruce_status_string" in self.functions:
            text = self.functions["spruce_status_string"](int(code))
            if text:
                return text.decode()
        return status_name(code)


# ---- problems -------------------------------------------------------------------------


def _as_pointer(array, c_type):
    return array.ctypes.data_as(ct.POINTER(c_type))


class Problem:
    """A SpruceProblem describing a Model. The arrays it points to live as long as this
    object; pass ``ct.byref(problem.struct)`` (or ``problem.pointer``) to the library.

    Absent matrices (Q, R, G, or A without rows) have rows = 0, cols = n, nnz = 0, a
    one-entry row_start and NULL col/val. Q is passed as its upper triangle.
    """

    def __init__(self, model):
        if model.n >= 2**31 or model.m >= 2**31:
            raise ValueError("Spruce takes at most 2^31 - 1 rows and columns")
        self.model = model
        self.keep = []
        s = self.struct = SpruceProblem()
        n = model.n
        s.n = n
        s.A = self.sparse(model.A, n)
        s.row_lower = self.doubles(model.row_lower)
        s.row_upper = self.doubles(model.row_upper)
        s.col_lower = self.doubles(model.col_lower)
        s.col_upper = self.doubles(model.col_upper)
        s.c = self.doubles(model.c)
        s.c0 = model.c0
        s.Q = self.sparse(sp.triu(model.Q, format="csr") if model.Q is not None else None, n)
        s.R = self.sparse(model.R, n)
        s.D = self.doubles(model.D) if model.D is not None else ct.POINTER(ct.c_double)()
        s.n_cones = len(model.cones)
        s.cones = self.cones(model.cones)
        s.G = self.sparse(model.G, n)
        s.h = self.doubles(model.h) if model.h is not None else ct.POINTER(ct.c_double)()
        s.n_affine = len(model.affine)
        s.affine = self.cones(model.affine)

    @property
    def pointer(self):
        return ct.pointer(self.struct)

    def doubles(self, values):
        array = np.ascontiguousarray(values, dtype=np.float64)
        if array.size == 0:
            array = np.zeros(1)
        self.keep.append(array)
        return _as_pointer(array, ct.c_double)

    def sparse(self, matrix, cols=None):
        view = SpruceSparse()
        if matrix is None or matrix.shape[0] == 0:
            start = np.zeros(1, dtype=np.int64)
            self.keep.append(start)
            view.rows, view.cols, view.nnz = 0, int(cols if cols is not None else 0), 0
            view.row_start = _as_pointer(start, ct.c_int64)
            return view
        matrix = canonical_csr(matrix)
        start = np.ascontiguousarray(matrix.indptr, dtype=np.int64)
        col = np.ascontiguousarray(matrix.indices, dtype=np.int32)
        val = np.ascontiguousarray(matrix.data, dtype=np.float64)
        self.keep += [start, col, val]
        view.rows, view.cols, view.nnz = matrix.shape[0], matrix.shape[1], matrix.nnz
        view.row_start = _as_pointer(start, ct.c_int64)
        if matrix.nnz:
            view.col = _as_pointer(col, ct.c_int32)
            view.val = _as_pointer(val, ct.c_double)
        return view

    def cones(self, cones):
        if not cones:
            return ct.POINTER(SpruceCone)()
        array = (SpruceCone * len(cones))()
        for slot, cone in zip(array, cones):
            slot.type = int(ConeType[cone.type])
            slot.dim = cone.dim
            slot.order = cone.order
            slot.alpha = cone.alpha
            if cone.index is not None:
                index = np.ascontiguousarray(cone.index, dtype=np.int32)
                self.keep.append(index)
                slot.index = _as_pointer(index, ct.c_int32)
        self.keep.append(array)
        return ct.cast(array, ct.POINTER(SpruceCone))


def _vector(pointer, length, dtype=np.float64):
    if length == 0:
        return np.zeros(0, dtype=dtype)
    if not pointer:
        raise ValueError("NULL array in a SpruceProblem with a nonzero length")
    return np.ctypeslib.as_array(pointer, shape=(length,)).astype(dtype, copy=True)


def read_sparse(view, cols):
    rows, nnz = int(view.rows), int(view.nnz)
    if rows == 0:
        return None
    start = _vector(view.row_start, rows + 1, np.int64)
    if nnz == 0:
        return sp.csr_matrix((rows, int(view.cols) or cols))
    return sp.csr_matrix((_vector(view.val, nnz), _vector(view.col, nnz, np.int32), start),
                         shape=(rows, int(view.cols) or cols))


def _read_cones(pointer, count, direct):
    cones = []
    for k in range(count):
        cone = pointer[k]
        index = _vector(cone.index, int(cone.dim), np.int32) if direct else None
        cones.append(Cone(CONE_TYPES[int(cone.type)], int(cone.dim), index=index,
                          order=int(cone.order), alpha=float(cone.alpha)))
    return cones


def read_problem(problem, name=""):
    """Copy a SpruceProblem (a structure or a pointer to one) into a Model."""
    if isinstance(problem, ct._Pointer):
        if not problem:
            raise ValueError("NULL SpruceProblem")
        problem = problem.contents
    n = int(problem.n)
    A = read_sparse(problem.A, n)
    if A is None:
        A = sp.csr_matrix((0, n))
    m = A.shape[0]
    Q = read_sparse(problem.Q, n)
    if Q is not None:
        upper = sp.triu(Q)
        Q = upper + upper.T - sp.diags(upper.diagonal())
    R = read_sparse(problem.R, n)
    D = _vector(problem.D, R.shape[0]) if R is not None else None
    G = read_sparse(problem.G, n)
    h = _vector(problem.h, G.shape[0]) if G is not None else None
    return Model(
        A=A,
        row_lower=_vector(problem.row_lower, m),
        row_upper=_vector(problem.row_upper, m),
        col_lower=_vector(problem.col_lower, n),
        col_upper=_vector(problem.col_upper, n),
        c=_vector(problem.c, n),
        c0=float(problem.c0),
        Q=Q,
        R=R,
        D=D,
        cones=_read_cones(problem.cones, int(problem.n_cones), True),
        G=G,
        h=h,
        affine=_read_cones(problem.affine, int(problem.n_affine), False),
        name=name,
    )


# ---- points -----------------------------------------------------------------------------


class _Points:
    """Owns the arrays behind a SprucePoint or SprucePointView."""

    def __init__(self, struct_type, sizes, values=None):
        self.struct = struct_type()
        self.arrays = {}
        values = values or {}
        for name, size in sizes.items():
            given = values.get(name)
            if size is None or (given is None and struct_type is SprucePointView):
                continue  # NULL: unused by the request, or the vector is absent
            array = (np.zeros(size) if given is None
                     else np.ascontiguousarray(given, dtype=np.float64))
            if array.shape != (size,):
                raise ValueError(f"{name} has shape {array.shape}, expected ({size},)")
            storage = array if size else np.zeros(1)
            self.arrays[name] = array
            self.arrays["_" + name] = storage
            setattr(self.struct, name, _as_pointer(storage, ct.c_double))

    def result(self):
        return {name: array.copy() for name, array in self.arrays.items()
                if not name.startswith("_")}


def point_sizes(model, kind):
    """Lengths of x, y, z, affine_z for a request kind (None: not used)."""
    g_rows = model.G.shape[0] if model.G is not None else None
    if kind == Recovery.PRIMAL or kind == Recovery.RAY:
        return {"x": model.n, "y": None, "z": None, "affine_z": None}
    if kind == Recovery.FARKAS:
        return {"x": None, "y": model.m, "z": model.n, "affine_z": g_rows}
    return {"x": model.n, "y": model.m, "z": model.n, "affine_z": g_rows}


def _face_array(faces):
    """A SpruceFace array of faces given as (affine, cone, zero slots), and what keeps
    its slot arrays alive."""
    array = (SpruceFace * max(1, len(faces)))()
    keep = [array]
    for slot, (affine, cone, zero) in zip(array, faces):
        zero = np.ascontiguousarray(zero, dtype=np.int32)
        storage = zero if zero.size else np.zeros(1, dtype=np.int32)
        keep.append(storage)
        slot.affine, slot.cone, slot.n_zero = int(bool(affine)), int(cone), int(zero.size)
        slot.zero = _as_pointer(storage, ct.c_int32)
    return array, keep


def evaluate(library, model, kind=Recovery.PRIMAL_DUAL, x=None, y=None, z=None,
             affine_z=None, problem=None, faces=None):
    """spruce_evaluate of a point on ``model`` (or on an existing ``problem`` structure,
    e.g. the reduced one). Returns the SpruceResiduals fields as a dict. With ``faces``,
    a list of (affine, cone, zero slots) as Presolver.faces() gives it,
    spruce_evaluate_faces measures the normals of those cones against their faces."""
    library.require("spruce_evaluate" if faces is None else "spruce_evaluate_faces")
    problem = problem if problem is not None else Problem(model)
    point = _Points(SprucePointView, point_sizes(model, kind),
                    {"x": x, "y": y, "z": z, "affine_z": affine_z})
    residuals = SpruceResiduals()
    if faces is None:
        status = library.call("spruce_evaluate", ct.byref(problem.struct), int(kind),
                              ct.byref(point.struct), ct.byref(residuals))
    else:
        array, _keep = _face_array(faces)
        status = library.call("spruce_evaluate_faces", ct.byref(problem.struct), int(kind),
                              ct.byref(point.struct), len(faces), array,
                              ct.byref(residuals))
    if status != Status.OK:
        raise RuntimeError(f"spruce_evaluate: {library.status_string(status)}")
    return {name: float(getattr(residuals, name)) for name, _ in SpruceResiduals._fields_}


# ---- the presolver ------------------------------------------------------------------------


class Presolver:
    """One Spruce presolve of a Model. Use as a context manager or call close().

    Options are given by key (``spruce_options_set``); spruce_create copies them.
    """

    def __init__(self, library, model, preset=Preset.IPM, options=None):
        library.require(*PRESOLVE_FUNCTIONS)
        self.library = library
        self.model = model
        self.handle = ct.c_void_p()
        self.options = ct.c_void_p(library.call("spruce_options_create", int(preset)))
        if not self.options:
            raise RuntimeError("spruce_options_create returned NULL")
        try:
            for key, value in (options or {}).items():
                status = library.call("spruce_options_set", self.options, key.encode(),
                                      float(value))
                if status != Status.OK:
                    raise ValueError(f"option {key}={value}: {library.status_string(status)}")
            self.problem = Problem(model)
            start = time.perf_counter()
            status = library.call("spruce_create", ct.byref(self.problem.struct), self.options,
                                  ct.byref(self.handle))
            self.create_seconds = time.perf_counter() - start
            if status != Status.OK:
                self.handle = ct.c_void_p()
                raise RuntimeError(f"spruce_create: {library.status_string(status)}")
        except Exception:
            self.close()
            raise
        self.presolve_seconds = None
        self.reduced_sizes = None

    def presolve(self):
        """Run the presolve; returns a Status (or the raw code if unknown)."""
        start = time.perf_counter()
        code = self.library.call("spruce_presolve", self.handle)
        self.presolve_seconds = time.perf_counter() - start
        try:
            return Status(code)
        except ValueError:
            return code

    def reduced(self):
        """The reduced problem as a Model (copied)."""
        pointer = self.library.call("spruce_reduced", self.handle)
        if not pointer:
            raise RuntimeError("spruce_reduced returned NULL (presolve not run or failed)")
        model = read_problem(pointer, name=self.model.name)
        self.reduced_sizes = {"n": model.n, "m": model.m,
                              "g_rows": model.G.shape[0] if model.G is not None else None}
        return model

    def stat(self, key):
        """spruce_stat: a statistic of the last presolve, or None if unknown."""
        if not self.library.has("spruce_stat"):
            return None
        value = ct.c_double()
        status = self.library.call("spruce_stat", self.handle, key.encode(), ct.byref(value))
        return value.value if status == Status.OK else None

    def reduced_indices(self):
        """Input column of each reduced column, input row (or -1) of each reduced row."""
        self.library.require("spruce_reduced_indices")
        if self.reduced_sizes is None:
            raise RuntimeError("call reduced() first")
        columns, rows = ct.POINTER(ct.c_int32)(), ct.POINTER(ct.c_int32)()
        status = self.library.call("spruce_reduced_indices", self.handle, ct.byref(columns),
                                   ct.byref(rows))
        if status != Status.OK:
            raise RuntimeError(f"spruce_reduced_indices: {self.library.status_string(status)}")
        n, m = self.reduced_sizes["n"], self.reduced_sizes["m"]
        return (np.ctypeslib.as_array(columns, (n,)).copy() if n else np.zeros(0, np.int32),
                np.ctypeslib.as_array(rows, (m,)).copy() if m else np.zeros(0, np.int32))

    def reduced_affine_indices(self):
        """Input row of G of each reduced row of G."""
        self.library.require("spruce_reduced_affine_indices")
        if self.reduced_sizes is None:
            raise RuntimeError("call reduced() first")
        rows = ct.POINTER(ct.c_int32)()
        status = self.library.call("spruce_reduced_affine_indices", self.handle,
                                   ct.byref(rows))
        if status != Status.OK:
            raise RuntimeError(f"spruce_reduced_affine_indices: "
                               f"{self.library.status_string(status)}")
        g = self.reduced_sizes["g_rows"] or 0
        return np.ctypeslib.as_array(rows, (g,)).copy() if g else np.zeros(0, np.int32)

    def faces(self):
        """The proper faces of the presolve (spruce_faces) as a list of (affine, cone,
        zero slots), in the input's numbering; for evaluate(..., faces=...)."""
        self.library.require("spruce_faces")
        count, faces = ct.c_int32(), ct.POINTER(SpruceFace)()
        status = self.library.call("spruce_faces", self.handle, ct.byref(count),
                                   ct.byref(faces))
        if status != Status.OK:
            raise RuntimeError(f"spruce_faces: {self.library.status_string(status)}")
        out = []
        for k in range(count.value):
            face = faces[k]
            zero = (np.ctypeslib.as_array(face.zero, (face.n_zero,)).copy()
                    if face.n_zero else np.zeros(0, np.int32))
            out.append((bool(face.affine), int(face.cone), zero))
        return out

    def release_reduced(self):
        if self.library.has("spruce_release_reduced"):
            self.library.call("spruce_release_reduced", self.handle)

    def recover(self, x=None, y=None, z=None, affine_z=None, kind=Recovery.PRIMAL_DUAL,
                tolerance=1e-7, face_normals=False, free_stationarity=False):
        """spruce_recover of a reduced point; returns the original point as a dict:
        x, y, z, affine_z for PRIMAL_DUAL; y, z, affine_z of a Farkas certificate for
        FARKAS (x unused); the ray x for RAY (only x read). affine_z is returned when
        the original problem has rows of G. With ``free_stationarity`` the request
        asks for the least-norm correction of the reduced y that makes the reduced free
        columns' stationarity exact, and the dict has its SpruceFreeReport as
        ``free_report`` (a dict).

        Call reduced() first (it records the reduced dimensions)."""
        if self.reduced_sizes is None:
            raise RuntimeError("call reduced() before recover()")
        sizes = self.reduced_sizes
        reduced = _Points(SprucePointView,
                          {"x": sizes["n"], "y": sizes["m"], "z": sizes["n"],
                           "affine_z": sizes["g_rows"]},
                          {"x": x, "y": y, "z": z, "affine_z": affine_z})
        original = _Points(SprucePoint, point_sizes(self.model, kind))
        report = SpruceFreeReport()
        request = SpruceRequest(int(kind), int(bool(face_normals)), float(tolerance),
                                int(bool(free_stationarity)),
                                ct.pointer(report) if free_stationarity else None)
        status = self.library.call("spruce_recover", self.handle, ct.byref(request),
                                   ct.byref(reduced.struct), ct.byref(original.struct))
        if status != Status.OK:
            raise RuntimeError(f"spruce_recover: {self.library.status_string(status)}")
        result = original.result()
        if free_stationarity:
            result["free_report"] = {name: getattr(report, name)
                                     for name, _ in SpruceFreeReport._fields_}
        return result

    def close(self):
        if getattr(self, "handle", None):
            self.library.call("spruce_free", self.handle)
            self.handle = ct.c_void_p()
        if getattr(self, "options", None):
            self.library.call("spruce_options_free", self.options)
            self.options = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
