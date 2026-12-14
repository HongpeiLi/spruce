# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Reference presolvers (PSLP, PreFOS v1), PreFOS 2, and the end-to-end pipeline.

Every presolver is wrapped as an *oracle*: ``oracle.presolve(model)`` returns a
PresolveRun with the presolve status, the reduced Model, timings, and ``postsolve(x, y,
z)`` mapping a reduced primal-dual point to the original model, both in the PreFOS 2 sign
convention (see solve.py). run_pipeline then does

    presolve -> solve the reduced model (solve.solve_model: HiGHS for LPs, Clarabel or
    HiGHS for QPs) -> postsolve -> audit on the original
    -> compare the recovered objective with the direct solve

and returns one flat record (a dict ready for JSON). When the reduced solve proves the
model infeasible or unbounded with a certificate (Clarabel's), the certificate is
recovered (PreFOS 2: FARKAS or RAY) and audited on the original model (check_certificate,
the certificate_* fields).

PSLP takes LPs only; on any other model its oracle is unavailable.

Conic models carry affine_z (the normal of Gx + h in K_G) through solve, postsolve
(``PresolveRun.postsolve_conic``) and audit. A model in ChainSDP's form (equality rows,
free columns, direct PSD and nonnegative cones) also gets ChainSDP's own audit
(audit.chainsdp_audit) in the ``chainsdp_*`` fields.

PSLP (include/PSLP/PSLP_API.h at /projects/p53143/tqd3850/prefos-research/upstream/PSLP,
built by build_pslp.sh into /scratch/tqd3850/prefos-v2/pslp/libPSLP.so, or env PSLP_LIB)
documents its postsolve input as: z = c - A'y are the bound multipliers, z >= 0 at a
lower bound and <= 0 at an upper bound, y >= 0 at a row's lhs and <= 0 at its rhs. That is
HiGHS' minimization convention and the negative of ours, so

    PSLP -> PreFOS:  y = -y_pslp,  z = -z_pslp      (and back the same way).

new_presolver takes no objective offset: the reduced offset counts only the fixings, so the
reduced model's c0 is model.c0 + reduced_prob->obj_offset.

PreFOS v1 (prefos_v1.py) shares our convention. Its interior-point preset sets
``propagated_bound_policy = 1`` (no new finite bound on an infinite side); its first-order
preset is the library default.
"""

from __future__ import annotations

import ctypes as ct
import math
import os
import time
import traceback

import numpy as np
import scipy.sparse as sp

import prefos2
import prefos_v1
from audit import (audit, certificate_passes, chainsdp_audit, chainsdp_form, farkas_audit,
                   ray_audit, relative_difference)
from models import Model, canonical_csr
from solve import solve_model

DEFAULT_PSLP_LIBRARY = "/scratch/tqd3850/prefos-v2/pslp/libPSLP.so"
INFEASIBLE_STATUSES = ("infeasible", "unbounded", "infeasible_or_unbounded",
                       "unbounded_or_infeasible")


def solved(status):
    """Whether a solve status settles the model: optimal, or proven infeasible or
    unbounded. Anything else (error, iteration_limit, time_limit, ...) leaves it unsolved."""
    return status == "optimal" or status in INFEASIBLE_STATUSES


class Unavailable(RuntimeError):
    """The presolver cannot run here (library missing or incomplete)."""


# ---- PSLP binding ---------------------------------------------------------------------


class PSLPSettings(ct.Structure):
    _fields_ = [
        ("ston_cols", ct.c_bool),
        ("dton_eq", ct.c_bool),
        ("parallel_rows", ct.c_bool),
        ("parallel_cols", ct.c_bool),
        ("primal_propagation", ct.c_bool),
        ("finite_bound_tightening", ct.c_bool),
        ("dual_fix", ct.c_bool),
        ("relax_bounds", ct.c_bool),
        ("max_shift", ct.c_int),
        ("max_time", ct.c_double),
        ("verbose", ct.c_bool),
    ]


class PSLPPresolvedProblem(ct.Structure):
    _fields_ = [
        ("Ax", ct.POINTER(ct.c_double)),
        ("Ai", ct.POINTER(ct.c_int)),
        ("Ap", ct.POINTER(ct.c_int)),
        ("m", ct.c_size_t),
        ("n", ct.c_size_t),
        ("nnz", ct.c_size_t),
        ("lhs", ct.POINTER(ct.c_double)),
        ("rhs", ct.POINTER(ct.c_double)),
        ("c", ct.POINTER(ct.c_double)),
        ("lbs", ct.POINTER(ct.c_double)),
        ("ubs", ct.POINTER(ct.c_double)),
        ("obj_offset", ct.c_double),
    ]


class PSLPSolution(ct.Structure):
    _fields_ = [
        ("x", ct.POINTER(ct.c_double)),
        ("y", ct.POINTER(ct.c_double)),
        ("z", ct.POINTER(ct.c_double)),
        ("dim_x", ct.c_size_t),
        ("dim_y", ct.c_size_t),
    ]


class PSLPStats(ct.Structure):
    _fields_ = [
        ("n_rows_original", ct.c_size_t),
        ("n_cols_original", ct.c_size_t),
        ("nnz_original", ct.c_size_t),
        ("n_rows_reduced", ct.c_size_t),
        ("n_cols_reduced", ct.c_size_t),
        ("nnz_reduced", ct.c_size_t),
        ("nnz_removed_trivial", ct.c_size_t),
        ("nnz_removed_fast", ct.c_size_t),
        ("nnz_removed_primal_propagation", ct.c_size_t),
        ("nnz_removed_parallel_rows", ct.c_size_t),
        ("nnz_removed_parallel_cols", ct.c_size_t),
        ("time_init", ct.c_double),
        ("time_fast_reductions", ct.c_double),
        ("time_medium_reductions", ct.c_double),
        ("time_ston_cols", ct.c_double),
        ("time_dton_rows", ct.c_double),
        ("time_primal_propagation", ct.c_double),
        ("time_parallel_rows", ct.c_double),
        ("time_parallel_cols", ct.c_double),
        ("time_presolve", ct.c_double),
        ("time_postsolve", ct.c_double),
    ]


class PSLPPresolver(ct.Structure):
    _fields_ = [
        ("stats", ct.POINTER(PSLPStats)),
        ("stgs", ct.POINTER(PSLPSettings)),
        ("prob", ct.c_void_p),
        ("reduced_prob", ct.POINTER(PSLPPresolvedProblem)),
        ("sol", ct.POINTER(PSLPSolution)),
    ]


PSLP_STATUS = {0: "unchanged", 1: "reduced", 2: "infeasible", 6: "unbounded_or_infeasible"}
_double_p = ct.POINTER(ct.c_double)
_int_p = ct.POINTER(ct.c_int)


class PSLPLibrary:
    def __init__(self, path=None):
        self.path = str(path or os.environ.get("PSLP_LIB") or DEFAULT_PSLP_LIBRARY)
        if not os.path.exists(self.path):
            raise Unavailable(f"PSLP library {self.path} not found; run build_pslp.sh")
        lib = self.lib = ct.CDLL(self.path)
        lib.default_settings.restype = ct.POINTER(PSLPSettings)
        lib.default_settings.argtypes = []
        lib.free_settings.argtypes = [ct.POINTER(PSLPSettings)]
        lib.free_settings.restype = None
        lib.new_presolver.argtypes = [_double_p, _int_p, _int_p, ct.c_size_t, ct.c_size_t,
                                      ct.c_size_t, _double_p, _double_p, _double_p, _double_p,
                                      _double_p, ct.POINTER(PSLPSettings)]
        lib.new_presolver.restype = ct.POINTER(PSLPPresolver)
        lib.run_presolver.argtypes = [ct.POINTER(PSLPPresolver)]
        lib.run_presolver.restype = ct.c_uint8
        lib.free_presolver.argtypes = [ct.POINTER(PSLPPresolver)]
        lib.free_presolver.restype = None
        lib.free_presolver_reduced_problem.argtypes = [ct.POINTER(PSLPPresolver)]
        lib.free_presolver_reduced_problem.restype = None
        lib.postsolve.argtypes = [ct.POINTER(PSLPPresolver), _double_p, _double_p, _double_p]
        lib.postsolve.restype = None


def _dense(pointer, length, dtype=np.float64):
    if length == 0:
        return np.zeros(0, dtype=dtype)
    return np.ctypeslib.as_array(pointer, shape=(length,)).astype(dtype, copy=True)


def _nonempty(array):
    """A pointer-safe copy: one dummy entry stands in for an empty array."""
    array = np.ascontiguousarray(array, dtype=np.float64)
    return array if array.size else np.zeros(1)


# ---- presolve runs ------------------------------------------------------------------------


class PresolveRun:
    """The outcome of one presolve. ``status`` is one of reduced, unchanged, infeasible,
    unbounded_or_infeasible. Subclasses implement postsolve and close."""

    def __init__(self, name, model):
        self.name = name
        self.model = model
        self.status = None
        self.reduced = None
        self.seconds = math.nan
        self.internal_seconds = None
        self.stats = {}
        self.notes = {}  # recorded with the run (postsolve variant, presolver counters)

    def postsolve(self, x, y, z):
        raise NotImplementedError

    def postsolve_conic(self, x, y, z, affine_z=None):
        """(x, y, z, affine_z) of the original model. The default recovers models without
        affine cones through postsolve; runs that recover affine_z override it."""
        if self.model.G is not None:
            raise NotImplementedError(f"{self.name} does not recover affine cone normals")
        x, y, z = self.postsolve(x, y, z)
        return x, y, z, None

    def recover_certificate(self, solution):
        """The certificate of the reduced solve in the original model: for 'infeasible'
        a Farkas certificate {"y", "z", "affine_z"}, for 'unbounded' a ray {"x"}; with
        the faces its normals belong to (prefos2 faces), or None for standard ones.
        Runs that cannot recover certificates raise NotImplementedError."""
        raise NotImplementedError(f"{self.name} does not recover certificates")

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class IdentityRun(PresolveRun):
    def __init__(self, model):
        super().__init__("none", model)
        self.status = "unchanged"
        self.reduced = model
        self.seconds = 0.0

    def postsolve(self, x, y, z):
        return x, y, z

    def recover_certificate(self, solution):
        if solution.status == "unbounded":
            return {"x": solution.ray}, None
        return dict(solution.certificate), None

    def postsolve_conic(self, x, y, z, affine_z=None):
        x, y, z = self.postsolve(x, y, z)
        return x, y, z, affine_z


class PSLPRun(PresolveRun):
    def __init__(self, library, model, settings):
        super().__init__("pslp", model)
        if not model.is_lp:
            raise ValueError("PSLP takes LPs only")
        A = canonical_csr(model.A)
        if A.nnz > np.iinfo(np.int32).max:
            raise ValueError("PSLP takes at most INT_MAX nonzeros")
        self.library = library
        self.settings = library.lib.default_settings()
        for key, value in settings.items():
            setattr(self.settings.contents, key, value)
        arrays = [_nonempty(A.data), np.ascontiguousarray(A.indices, dtype=np.int32),
                  np.ascontiguousarray(A.indptr, dtype=np.int32), _nonempty(model.row_lower),
                  _nonempty(model.row_upper), _nonempty(model.col_lower),
                  _nonempty(model.col_upper), _nonempty(model.c)]
        if arrays[1].size == 0:
            arrays[1] = np.zeros(1, dtype=np.int32)
        Ax, Ai, Ap, lhs, rhs, lbs, ubs, c = arrays
        self.handle = None
        try:
            self._run(library, model, A, Ax, Ai, Ap, lhs, rhs, lbs, ubs, c)
        except Exception:
            self.close()
            raise

    def _run(self, library, model, A, Ax, Ai, Ap, lhs, rhs, lbs, ubs, c):
        start = time.perf_counter()
        self.handle = library.lib.new_presolver(
            Ax.ctypes.data_as(_double_p), Ai.ctypes.data_as(_int_p), Ap.ctypes.data_as(_int_p),
            model.m, model.n, A.nnz, lhs.ctypes.data_as(_double_p),
            rhs.ctypes.data_as(_double_p), lbs.ctypes.data_as(_double_p),
            ubs.ctypes.data_as(_double_p), c.ctypes.data_as(_double_p), self.settings)
        if not self.handle:
            raise RuntimeError("new_presolver returned NULL")
        code = int(library.lib.run_presolver(self.handle))
        self.seconds = time.perf_counter() - start
        self.status = PSLP_STATUS.get(code, f"code_{code}")
        stats = self.handle.contents.stats.contents
        self.stats = {name: getattr(stats, name) for name, _ in PSLPStats._fields_}
        self.internal_seconds = stats.time_init + stats.time_presolve
        if self.status in ("reduced", "unchanged"):
            view = self.handle.contents.reduced_prob.contents
            m, n, nnz = int(view.m), int(view.n), int(view.nnz)
            if m and nnz:
                A_red = sp.csr_matrix((_dense(view.Ax, nnz), _dense(view.Ai, nnz, np.int32),
                                       _dense(view.Ap, m + 1, np.int64)), shape=(m, n))
            else:
                A_red = sp.csr_matrix((m, n))
            self.reduced = Model(A=A_red, row_lower=_dense(view.lhs, m),
                                 row_upper=_dense(view.rhs, m), col_lower=_dense(view.lbs, n),
                                 col_upper=_dense(view.ubs, n), c=_dense(view.c, n),
                                 c0=model.c0 + float(view.obj_offset), name=model.name)
            library.lib.free_presolver_reduced_problem(self.handle)

    def postsolve(self, x, y, z):
        """Our (x, y, z) of the reduced model -> ours of the original (signs flipped
        around PSLP's postsolve, see the module docstring)."""
        x, y_pslp, z_pslp = _nonempty(x), _nonempty(-np.asarray(y)), _nonempty(-np.asarray(z))
        self.library.lib.postsolve(self.handle, x.ctypes.data_as(_double_p),
                                   y_pslp.ctypes.data_as(_double_p),
                                   z_pslp.ctypes.data_as(_double_p))
        sol = self.handle.contents.sol.contents
        if int(sol.dim_x) != self.model.n or int(sol.dim_y) != self.model.m:
            raise RuntimeError("PSLP solution has unexpected dimensions")
        n, m = self.model.n, self.model.m
        return _dense(sol.x, n), -_dense(sol.y, m), -_dense(sol.z, n)

    def close(self):
        if getattr(self, "handle", None):
            self.library.lib.free_presolver(self.handle)
            self.handle = None
        if getattr(self, "settings", None):
            self.library.lib.free_settings(self.settings)
            self.settings = None


V1_STATUS = {0: "unchanged", 1: "reduced", 2: "infeasible", 7: "unbounded_or_infeasible"}
# v1 counters recorded for conic models (nonzero ones only)
V1_CONE_STATS = ("fixed_cone_variables", "collapsed_cones", "reduced_rsoc_faces",
                 "reduced_psd_faces", "reduced_exponential_faces", "reduced_power_faces",
                 "reduced_affine_rsoc_faces", "reduced_affine_psd_faces",
                 "reduced_affine_exponential_faces", "reduced_affine_power_faces",
                 "removed_affine_cone_coordinates", "removed_affine_cone_blocks",
                 "decomposed_affine_psd_blocks", "affine_psd_component_blocks",
                 "aggregated_affine_cone_coordinates", "derived_affine_face_equalities",
                 "substituted_free_variables", "fixed_box_variables",
                 "removed_redundant_rows", "removed_singleton_rows", "removed_empty_rows")


class PreFOSv1Run(PresolveRun):
    def __init__(self, name, library, model, settings, dependent_rows, tolerance,
                 local_elimination=None):
        super().__init__(name, model)
        self.tolerance = tolerance
        self.presolver = prefos_v1.Presolver(library, model, settings, dependent_rows,
                                             local_elimination)
        code = self.presolver.run()
        # the library calls only (create + run), as for PSLP and PreFOS 2
        self.seconds = self.presolver.create_seconds + self.presolver.run_seconds
        self.status = V1_STATUS.get(code)
        if self.status is None:
            raise RuntimeError(f"prefos_run_presolve: {library.status_string(code)}")
        stats = self.presolver.stats()
        self.stats = {key: stats[key] for key in
                      ("rows_reduced", "variables_reduced", "nnz_A_reduced",
                       "presolve_total_milliseconds", "initialization_milliseconds")}
        self.internal_seconds = stats["presolve_total_milliseconds"] / 1000.0
        if model.is_conic:
            self.notes["presolver_stats"] = {key: stats[key] for key in V1_CONE_STATS
                                             if stats[key]}
        if self.status in ("reduced", "unchanged"):
            self.reduced = self.presolver.reduced()
            self.status = ("unchanged" if self.reduced.size(model.is_conic) == model.size()
                           else "reduced")

    def postsolve(self, x, y, z):
        code, x, y, z = self.presolver.postsolve(x, y, z, self.tolerance)
        if code != 0:
            raise RuntimeError(f"prefos_postsolve_primal_dual: "
                               f"{self.presolver.library.status_string(code)}")
        return x, y, z

    def postsolve_conic(self, x, y, z, affine_z=None):
        """LPs and QPs as before; a conic model (original or reduced) through v1's full
        primal-dual recovery, and when v1 declines it after a facial reduction through the
        extended recovery, whose normals belong to the exposed face (``notes``:
        postsolve_variant 'full' or 'extended')."""
        if not (self.model.is_conic or self.reduced.is_conic):
            return super().postsolve_conic(x, y, z, affine_z)
        code, *point = self.presolver.postsolve_full(x, y, z, affine_z, self.tolerance)
        self.notes["postsolve_variant"] = "full"
        if code == prefos_v1.STATUS_DUAL_RECOVERY_UNAVAILABLE:
            code, *point = self.presolver.postsolve_full(x, y, z, affine_z, self.tolerance,
                                                         extended=True)
            self.notes["postsolve_variant"] = "extended"
        if code != 0:
            raise RuntimeError(f"prefos_postsolve_full_{self.notes['postsolve_variant']}: "
                               f"{self.presolver.library.status_string(code)}")
        return tuple(point)

    def close(self):
        if getattr(self, "presolver", None):
            self.presolver.close()


V2_STATUS = {prefos2.Status.INFEASIBLE: "infeasible",
             prefos2.Status.UNBOUNDED_OR_INFEASIBLE: "unbounded_or_infeasible"}


class PreFOS2Run(PresolveRun):
    def __init__(self, name, library, model, preset, options, tolerance,
                 free_stationarity=False):
        super().__init__(name, model)
        self.tolerance = tolerance
        self.free_stationarity = free_stationarity
        self.presolver = prefos2.Presolver(library, model, preset, options)
        code = self.presolver.presolve()
        self.seconds = self.presolver.create_seconds + self.presolver.presolve_seconds
        if code == prefos2.Status.OK:
            self.reduced = self.presolver.reduced()
            self.presolver.release_reduced()
            same = self.reduced.size(model.is_conic) == model.size()
            self.status = "unchanged" if same else "reduced"
        elif code in V2_STATUS:
            self.status = V2_STATUS[code]
        else:
            raise RuntimeError(f"prefos_presolve: {library.status_string(code)}")

    def postsolve(self, x, y, z):
        point = self.presolver.recover(x=x, y=y, z=z, kind=prefos2.Recovery.PRIMAL_DUAL,
                                       tolerance=self.tolerance)
        return point["x"], point["y"], point["z"]

    def postsolve_conic(self, x, y, z, affine_z=None):
        point = self.presolver.recover(x=x, y=y, z=z, affine_z=affine_z,
                                       kind=prefos2.Recovery.PRIMAL_DUAL,
                                       tolerance=self.tolerance)
        return point["x"], point["y"], point["z"], point.get("affine_z")

    def postsolve_free(self, x, y, z, affine_z=None):
        """postsolve_conic with free_stationarity (design §10): the point and the
        correction's report."""
        point = self.presolver.recover(x=x, y=y, z=z, affine_z=affine_z,
                                       kind=prefos2.Recovery.PRIMAL_DUAL,
                                       tolerance=self.tolerance, free_stationarity=True)
        return (point["x"], point["y"], point["z"], point.get("affine_z"),
                point["free_report"])

    def recover_certificate(self, solution):
        """FARKAS or RAY through prefos_recover; a Farkas certificate that standard
        multipliers cannot carry past a face (UNAVAILABLE, NUMERICAL) is recovered
        once more with face normals, for prefos_evaluate_faces."""
        if solution.status == "unbounded":
            point = self.presolver.recover(x=solution.ray, kind=prefos2.Recovery.RAY,
                                           tolerance=self.tolerance)
            return {"x": point["x"]}, None
        c = solution.certificate
        args = dict(y=c["y"], z=c["z"], affine_z=c.get("affine_z"),
                    kind=prefos2.Recovery.FARKAS, tolerance=self.tolerance)
        try:
            return self.presolver.recover(**args), None
        except RuntimeError:
            if not self.presolver.library.has("prefos_faces"):
                raise
            point = self.presolver.recover(face_normals=True, **args)
            return point, self.presolver.faces()

    def close(self):
        if getattr(self, "presolver", None):
            self.presolver.close()


# ---- oracles ------------------------------------------------------------------------------


class Oracle:
    name = ""

    def presolve(self, model):
        raise NotImplementedError


class NoPresolve(Oracle):
    """The identity: the pipeline then audits the direct solve."""

    name = "none"

    def presolve(self, model):
        return IdentityRun(model)


class PSLPOracle(Oracle):
    """PSLP with its default settings ('pslp'), or with relax_bounds ('pslp-relax',
    PSLP's removal of row-implied bounds, the counterpart of an interior-point preset)."""

    def __init__(self, path=None, name="pslp", **settings):
        self.name = name
        self.path = path
        self.settings = {"verbose": False, **settings}
        self.library = None

    def presolve(self, model):
        if not model.is_lp:
            raise Unavailable("PSLP takes LPs only; this model has a quadratic objective "
                              "or cones")
        if self.library is None:
            self.library = PSLPLibrary(self.path)
        return PSLPRun(self.library, model, self.settings)


class PreFOSv1Oracle(Oracle):
    """PreFOS v1 with preset 'ipm' (propagated_bound_policy = 1) or 'fo' (defaults), the
    M2 baseline's presets; or 'chainsdp', v1 as ChainSDP's PreFOS route runs it (GIPM
    apps/prefos_presolve.c, create_presolver): the interior-point policy, no affine cone
    aggregation, local elimination budgets scaled with the model
    (prefos_v1.chainsdp_local_elimination) and dependent-row removal."""

    def __init__(self, preset="ipm", path=None, dependent_rows=False, tolerance=1e-6,
                 **settings):
        if preset not in ("ipm", "fo", "chainsdp"):
            raise ValueError("preset is 'ipm', 'fo' or 'chainsdp'")
        self.name = f"v1-{preset}"
        self.preset = preset
        self.path = path or os.environ.get("PREFOS_V1_LIB") or prefos_v1.DEFAULT_LIBRARY
        self.dependent_rows = dependent_rows or preset == "chainsdp"
        if preset == "chainsdp":
            settings = {"affine_cone_coordinate_aggregation": 0, **settings}
        self.tolerance = tolerance
        self.overrides = settings
        self.library = None

    def presolve(self, model):
        if self.library is None:
            if not os.path.exists(self.path):
                raise Unavailable(f"PreFOS v1 library {self.path} not found")
            self.library = prefos_v1.Library(self.path)
        policy = (prefos_v1.POLICY_FIRST_ORDER if self.preset == "fo"
                  else prefos_v1.POLICY_INTERIOR_POINT)
        settings = self.library.default_settings(policy, **self.overrides)
        local = (prefos_v1.chainsdp_local_elimination(self.library, model)
                 if self.preset == "chainsdp" else None)
        return PreFOSv1Run(self.name, self.library, model, settings, self.dependent_rows,
                           self.tolerance, local)


class PreFOS2Oracle(Oracle):
    """PreFOS 2 with preset 'ipm' or 'fo'; Unavailable until the library has the API."""

    def __init__(self, preset="ipm", path=None, options=None, tolerance=1e-7,
                 free_stationarity=False):
        if preset not in ("ipm", "fo"):
            raise ValueError("preset is 'ipm' or 'fo'")
        self.name = f"prefos2-{preset}"
        self.preset = prefos2.Preset.IPM if preset == "ipm" else prefos2.Preset.FIRST_ORDER
        self.library = prefos2.Library(path)
        self.options = options or {}
        self.tolerance = tolerance
        self.free_stationarity = free_stationarity

    def presolve(self, model):
        if not self.library.available:
            raise Unavailable(self.library.reason())
        return PreFOS2Run(self.name, self.library, model, self.preset, self.options,
                          self.tolerance, self.free_stationarity)


ORACLE_NAMES = ("none", "pslp", "pslp-relax", "v1-ipm", "v1-fo", "v1-chainsdp", "prefos2-ipm",
                "prefos2-fo")


def make_oracle(name, pslp_lib=None, v1_lib=None, prefos2_lib=None, v1_tolerance=1e-6,
                prefos2_tolerance=1e-7, free_stationarity=False):
    if name == "none":
        return NoPresolve()
    if name == "pslp":
        return PSLPOracle(pslp_lib)
    if name == "pslp-relax":
        return PSLPOracle(pslp_lib, name="pslp-relax", relax_bounds=True)
    if name in ("v1-ipm", "v1-fo", "v1-chainsdp"):
        return PreFOSv1Oracle(name[3:], v1_lib, tolerance=v1_tolerance)
    if name in ("prefos2-ipm", "prefos2-fo"):
        return PreFOS2Oracle(name[8:], prefos2_lib, tolerance=prefos2_tolerance,
                             free_stationarity=free_stationarity)
    raise ValueError(f"unknown presolver {name!r}; choose from {', '.join(ORACLE_NAMES)}")


# ---- the pipeline -----------------------------------------------------------------------


def _audit_fields(result):
    return {f"audit_{key}": value for key, value in result.as_dict().items()}


def _free_stationarity(run, model, solution, record):
    """The reduced point recovered once more with free_stationarity (design §10) and
    audited on the original: fs_* fields beside the plain recovery's (fs_report_* the
    correction's report, fs_audit_* the audit, fs_chainsdp_* ChainSDP's measures)."""
    try:
        start = time.perf_counter()
        x, y, z, affine_z, report = run.postsolve_free(solution.x, solution.y, solution.z,
                                                       solution.affine_z)
        record["fs_postsolve_seconds"] = time.perf_counter() - start
    except Exception as error:  # a failed recovery is a result
        record["fs_error"] = repr(error)
        return
    record.update({f"fs_report_{key}": value for key, value in report.items()})
    result = audit(model, x, y, z, affine_z)
    record.update({f"fs_{key}": value for key, value in _audit_fields(result).items()})
    record["fs_recovered_objective"] = model.objective(x)
    if chainsdp_form(model):
        measures = chainsdp_audit(model, x, y)
        record.update({f"fs_chainsdp_{key}": value for key, value in measures.items()})


def _certificate_measures(model, certificate, faces=None, library=None):
    """farkas_audit or ray_audit of a certificate on ``model``; normals of faces go to
    prefos_evaluate_faces of ``library``, its independent verification, which knows
    faces."""
    if "x" in certificate:
        return ray_audit(model, certificate["x"])
    if faces is None:
        return farkas_audit(model, certificate["y"], certificate["z"],
                            certificate.get("affine_z"))
    measures = prefos2.evaluate(library, model, kind=prefos2.Recovery.FARKAS,
                                y=certificate["y"], z=certificate["z"],
                                affine_z=certificate.get("affine_z"), faces=faces)
    return {"residual": measures["dual_residual"],
            "cone_residual": measures["dual_cone_residual"],
            "value": measures["certificate_value"]}


def check_certificate(run, model, reduced, solution, tolerance):
    """Recovers the certificate of an infeasible or unbounded reduced solve and audits
    it on the original model, and the reduced one on the reduced model. Returns the
    record's certificate_* fields: certificate_kind ('farkas' or 'ray'),
    certificate_variant ('standard' or 'face'), the measures of farkas_audit or
    ray_audit (certificate_residual, _cone_residual, _value; certificate_reduced_* for
    the reduced certificate), certificate_passed, and certificate_error when the run
    cannot recover it. Empty when the solve gave no certificate."""
    if solution.status == "infeasible" and solution.certificate is not None:
        kind, given = "farkas", solution.certificate
    elif solution.status == "unbounded" and solution.ray is not None:
        kind, given = "ray", {"x": solution.ray}
    else:
        return {}
    fields = {"certificate_kind": kind}
    reduced_measures = _certificate_measures(reduced, given)
    fields.update({f"certificate_reduced_{k}": v for k, v in reduced_measures.items()})
    fields["certificate_reduced_passed"] = certificate_passes(reduced_measures, tolerance)
    try:
        start = time.perf_counter()
        certificate, faces = run.recover_certificate(solution)
        fields["certificate_seconds"] = time.perf_counter() - start
    except NotImplementedError as error:
        fields["certificate_error"] = f"unsupported: {error}"
        return fields
    except Exception as error:  # a failed recovery is a result
        fields.update(certificate_error=f"recovery: {error!r}", certificate_passed=False)
        return fields
    library = getattr(getattr(run, "presolver", None), "library", None)
    measures = _certificate_measures(model, certificate, faces, library)
    fields["certificate_variant"] = "standard" if faces is None else "face"
    fields.update({f"certificate_{k}": v for k, v in measures.items()})
    fields["certificate_passed"] = certificate_passes(measures, tolerance)
    return fields


def run_pipeline(oracle, model, reference=None, solve_options=None, objective_tolerance=1e-6,
                 audit_tolerance=1e-6, optimum=None, solve=True):
    """Presolve, solve the reduced model, postsolve, audit on the original.

    With ``solve=False`` only the presolve runs: the record has the sizes and times and
    the outcome 'sized' (or the presolve's verdict of infeasibility, judged as usual
    against ``reference`` when there is one).

    ``reference`` is the record of the direct solve (oracle 'none'), or a dict with
    ``status`` and ``objective``; without it the direct solve is run here. ``optimum`` is
    the model's known optimal objective (an official one, in the source's own sense), or
    None. ``solve_options`` go to solve.solve_model (``qp_solver``, ``time_limit``,
    ``threads``, HiGHS' ``solver``, ...). ``presolve_seconds`` is the wall time of the
    library calls that create the presolver and run it.

    The recovered objective is compared with the known optimum when there is one, else
    with the direct solve (``objective_basis``: 'official' or 'reference'); either settles
    the model. The record keeps the direct solve's objective in ``reference_objective`` and
    its deviation from the known optimum in ``reference_official_rel_diff``: a solver can
    pass the audit and still miss the optimum (UBH1, by 5.6e-4).

    A direct solve that fails its own audit (``reference`` has its ``audit``) is no basis
    either: a recovered point that passes the audit but whose objective differs from such
    a direct solve's is 'unsolved' (``reference_audit_max_measure`` in the record).

    Returns a flat record whose ``outcome`` is pass, fail, inaccurate, error, unavailable,
    timeout, unsolved or sized. 'unsolved' means there is nothing to compare with: no known
    optimum, and a reference solve that ended without settling the model (an error, an
    iteration or time limit; see oracles.solved), while the presolver's own result does not
    show a failure either. A recovered point that fails the audit or the objective
    comparison is a 'fail' with or without a reference, unless the reduced point already
    fails the audit on the reduced model (``reduced_audit_max_measure``): then the solver,
    not the recovery, missed the tolerance, and the outcome is 'inaccurate'. For the direct
    solve the two audits are one, and a miss of the known optimum is the solver's too.
    """
    solve_options = solve_options or {}
    official = None if optimum is None else model.objective_sign * float(optimum)
    record = {"model": model.name, "presolver": oracle.name, **model.size(),
              "objective_tolerance": objective_tolerance, "audit_tolerance": audit_tolerance,
              "official_objective": official}
    if reference is None and oracle.name != "none":
        reference = run_pipeline(NoPresolve(), model, None, solve_options, objective_tolerance,
                                 audit_tolerance)
    if reference is not None:
        record["reference_status"] = reference.get("reference_status", reference.get("status"))
        record["reference_objective"] = reference.get("reference_objective",
                                                      reference.get("objective"))
        record["reference_audit_max_measure"] = reference.get("audit_max_measure",
                                                              reference.get("audit"))
    try:
        run = oracle.presolve(model)
    except Unavailable as error:
        record.update(outcome="unavailable", error=str(error))
        return record
    except Exception as error:  # a presolver failure is a result, not a crash
        record.update(outcome="error", error=f"presolve: {error!r}",
                      traceback=traceback.format_exc(limit=4))
        return record
    with run:
        record.update(presolve_status=run.status, presolve_seconds=run.seconds,
                      presolve_internal_seconds=run.internal_seconds)
        record.update(run.notes)
        # The model is settled when its optimum is known or the direct solve settled it;
        # a known optimum overrides the direct solve's verdict of infeasibility.
        reference_status = record.get("reference_status")
        settled = official is not None or solved(reference_status)
        reference_infeasible = official is None and reference_status in INFEASIBLE_STATUSES
        if run.status in ("infeasible", "unbounded_or_infeasible"):
            if reference_infeasible:
                record.update(outcome="pass", error=None)
            elif not settled:
                record.update(outcome="unsolved", error=f"presolve says {run.status}; "
                              f"reference unsolved ({reference_status})")
            else:
                record.update(outcome="fail", error=f"presolve says {run.status}")
            return record
        reduced = run.reduced
        if reduced is None:
            record.update(outcome="error", error=f"presolve status {run.status} without a model")
            return record
        record.update({f"reduced_{key}": value
                       for key, value in reduced.size(conic=model.is_conic).items()})
        if not solve:
            record.update(outcome="sized", error=None)
            return record
        try:
            solution = solve_model(reduced, **solve_options)
        except Exception as error:
            record.update(outcome="error", error=f"reduced solve: {error!r}")
            return record
        record.update(reduced_solve_status=solution.status,
                      reduced_solve_seconds=solution.seconds,
                      reduced_solve_iterations=solution.iterations,
                      reduced_objective=solution.objective,
                      reduced_solver=solution.solver,
                      reduced_solve_detail=solution.detail)
        if solution.status == "skipped":  # too large to solve (solve.psd_load)
            if oracle.name == "none":
                record.update(reference_status="skipped", reference_objective=None)
            record.update(outcome="sized", error=solution.detail)
            return record
        if oracle.name == "none":
            record.update(reference_status=solution.status,
                          reference_objective=solution.objective if solution.optimal else None)
            reference_status = solution.status
            settled = official is not None or solved(reference_status)
            reference_infeasible = official is None and reference_status in INFEASIBLE_STATUSES
        reference_objective = record.get("reference_objective")
        if official is not None:
            record["reference_official_rel_diff"] = (
                None if reference_objective is None
                else relative_difference(reference_objective, official))
        if solution.status != "optimal":
            if oracle.name == "none" and not solved(solution.status):
                record.update(outcome="unsolved",
                              error=f"reference solve: {solution.status} ({solution.detail})")
            elif oracle.name == "none" and official is not None:
                record.update(outcome="inaccurate", error=f"reference solve: {solution.status}"
                              " for a model with a known optimum")
            elif solution.status == "time_limit":
                record.update(outcome="timeout", error="reduced solve hit the time limit")
            elif solution.status in INFEASIBLE_STATUSES and reference_infeasible:
                # A certificate of the reduced solve must survive recovery: one that the
                # recovery breaks fails, one already off on the reduced model is the
                # solver's.
                certificate = check_certificate(run, model, reduced, solution,
                                                audit_tolerance)
                record.update(certificate)
                passed = certificate.get("certificate_passed", True)
                if oracle.name == "none" or passed:
                    record.update(outcome="pass", error=None)
                elif not certificate.get("certificate_reduced_passed"):
                    record.update(outcome="inaccurate", error="the reduced certificate "
                                  "fails its own audit")
                else:
                    record.update(outcome="fail", error=certificate.get(
                        "certificate_error", "the recovered certificate fails the audit"))
            elif not settled:
                record.update(outcome="unsolved",
                              error=f"reduced solve: {solution.status}; "
                              f"reference unsolved ({reference_status})")
            else:
                record.update(outcome="fail", error=f"reduced solve: {solution.status}")
            return record
        try:
            start = time.perf_counter()
            x, y, z, affine_z = run.postsolve_conic(solution.x, solution.y, solution.z,
                                                    solution.affine_z)
            record["postsolve_seconds"] = time.perf_counter() - start
            record.update(run.notes)
        except Exception as error:
            record.update(run.notes)
            record.update(outcome="error", error=f"postsolve: {error!r}",
                          traceback=traceback.format_exc(limit=4))
            return record
        result = audit(model, x, y, z, affine_z)
        record.update(_audit_fields(result))
        if chainsdp_form(model):
            measures = chainsdp_audit(model, x, y)
            record.update({f"chainsdp_{key}": value for key, value in measures.items()})
        if getattr(run, "free_stationarity", False):
            _free_stationarity(run, model, solution, record)
        # The reduced point on the reduced model: recovery promises nothing for a point that
        # is not a KKT point of the reduced model to the tolerance.
        reduced_audit = (result if oracle.name == "none"
                         else audit(reduced, solution.x, solution.y, solution.z,
                                    solution.affine_z))
        record["reduced_audit_max_measure"] = reduced_audit.max_measure()
        recovered = model.objective(x)
        if official is not None:
            basis, basis_name = official, "official"
        elif solved(reference_status):
            basis, basis_name = reference_objective, "reference"
        else:
            basis, basis_name = None, None
        record.update(
            recovered_objective=recovered,
            objective_basis=basis_name,
            objective_rel_diff=relative_difference(recovered, basis),
            reduced_objective_rel_diff=relative_difference(solution.objective, basis),
        )
        # A direct solve that fails its own audit is no basis for failing a recovered point
        # that passes it: the objectives cannot be compared, as without a reference.
        reference_audit = record.get("reference_audit_max_measure")
        if (oracle.name != "none" and basis_name == "reference" and reference_audit is not None
                and not reference_audit <= audit_tolerance
                and result.max_measure() <= audit_tolerance
                and not record["objective_rel_diff"] <= objective_tolerance):
            record.update(outcome="unsolved", error=(
                f"the direct solve fails its own audit ({reference_audit:.2e}); the recovered "
                f"point passes the audit, its objective differs from the direct solve's by "
                f"{record['objective_rel_diff']:.2e}"))
            return record
        problems = []
        if basis_name is not None and not record["objective_rel_diff"] <= objective_tolerance:
            against = " from the official optimum" if basis_name == "official" else ""
            problems.append(f"objective differs{against} by {record['objective_rel_diff']:.2e}")
        if not result.max_measure() <= audit_tolerance:
            worst = max(result.measures().items(),
                        key=lambda item: -1.0 if math.isnan(item[1]) else item[1])
            problems.append(f"audit {worst[0]} = {worst[1]:.2e}")
        if problems and not reduced_audit.max_measure() <= audit_tolerance:
            record.update(outcome="inaccurate", error="; ".join(problems) + "; the reduced "
                          f"point fails its own audit ({reduced_audit.max_measure():.2e})")
        elif problems and oracle.name == "none":
            record.update(outcome="inaccurate", error="; ".join(problems) + "; the direct "
                          "solve passes its audit but misses the optimum")
        elif problems:
            record.update(outcome="fail", error="; ".join(problems))
        elif not settled:
            record.update(outcome="unsolved", error=f"reference unsolved ({reference_status}); "
                          "the recovered point passes the audit")
        else:
            record.update(outcome="pass", error=None)
    return record
