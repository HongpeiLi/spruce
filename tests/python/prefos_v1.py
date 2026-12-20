# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""ctypes binding of PreFOS v1, the test oracle (not the code under test).

Library: /scratch/tqd3850/chainsdp-release/prefos-sos-cpu/libPreFOS.so (or env
PREFOS_V1_LIB), built from /projects/p53143/tqd3850/PreFOS-general (its headers: env
PREFOS_V1_INCLUDE). The structures follow that tree's include/PreFOS/PreFOS.h and
DependentRows.h; the CSR, cone, problem and settings
layouts are copied from PreFOS-general/tests/differential_prefos.py and the statistics
layout was generated from the header. test_prefos_v1_layout.py compares sizes and offsets
with the header when a C compiler is available.

v1 uses the same dual convention as Spruce (grad f + A'y + z = 0, y a normal to the row
interval, -z on a direct cone and -affine_z in the dual cones), so no sign conversion is
needed. Its cone conventions are Spruce's too (v1's include/PreFOS/PreFOS.h and
docs/PRESOLVE.md, and include/spruce/spruce.h): the cone types in the same enumeration order; SOC (t, x); RSOC (u, v, x)
with |x|^2 <= 2uv; PSD on the row-major lower svec with sqrt(2) off-diagonals
((0,0), sqrt2 (1,0), (1,1), sqrt2 (2,0), ...); EXP (x, y, z) with y exp(x/y) <= z; POW
(x, y, z) with x^alpha y^(1-alpha) >= |z| and alpha in power_alpha. Cone members keep their
order in both directions, so cones map one to one.

Problems: columns outside the cones other than the nonnegative orthant form the box (a
nonnegative cone becomes lower bounds max(l, 0), as v1 canonicalizes it); each other cone
is a ConeBlock on its member columns; affine cones are the affine_cone_matrix G, offset h
and AffineConeBlocks in row order. The reduced problem maps back the same way (cone
columns bounded (-inf, inf)). Primal-dual recovery of a conic model goes through
prefos_postsolve_full_primal_dual (x, y, z, affine_z); after a facial reduction v1 returns
DUAL_RECOVERY_UNAVAILABLE there, and prefos_postsolve_full_extended_dual recovers normals to
the exposed face instead (docs/PRESOLVE.md, "Direct Cone Reductions").
"""

from __future__ import annotations

import ctypes as ct
import os
import time

import numpy as np
import scipy.sparse as sp

from models import CONE_TYPES, Cone, Model, canonical_csr

DEFAULT_LIBRARY = "/scratch/tqd3850/chainsdp-release/prefos-sos-cpu/libPreFOS.so"
HEADER_DIR = os.environ.get("PREFOS_V1_INCLUDE", "/projects/p53143/tqd3850/PreFOS-general/include")

STATUS = {
    0: "ok",
    1: "reduced",
    2: "primal_infeasible",
    3: "invalid_argument",
    4: "numerical_error",
    5: "out_of_memory",
    6: "dual_recovery_unavailable",
    7: "primal_unbounded",
}
STATUS_DUAL_RECOVERY_UNAVAILABLE = 6
POLICY_FIRST_ORDER = 0
POLICY_INTERIOR_POINT = 1


class CsrMatrix(ct.Structure):
    _fields_ = [
        ("rows", ct.c_size_t),
        ("cols", ct.c_size_t),
        ("nnz", ct.c_size_t),
        ("values", ct.POINTER(ct.c_double)),
        ("column_indices", ct.POINTER(ct.c_int)),
        ("row_pointers", ct.POINTER(ct.c_int)),
    ]


class ConeBlock(ct.Structure):
    _fields_ = [
        ("type", ct.c_int),
        ("dimension", ct.c_size_t),
        ("matrix_order", ct.c_size_t),
        ("indices", ct.POINTER(ct.c_int)),
        ("power_alpha", ct.c_double),
    ]


class AffineConeBlock(ct.Structure):
    _fields_ = [
        ("type", ct.c_int),
        ("dimension", ct.c_size_t),
        ("matrix_order", ct.c_size_t),
        ("power_alpha", ct.c_double),
    ]


class ProblemData(ct.Structure):
    _fields_ = [
        ("n", ct.c_size_t),
        ("A", CsrMatrix),
        ("constraint_lower", ct.POINTER(ct.c_double)),
        ("constraint_upper", ct.POINTER(ct.c_double)),
        ("Q", CsrMatrix),
        ("q_storage", ct.c_int),
        ("R", CsrMatrix),
        ("D", ct.POINTER(ct.c_double)),
        ("c", ct.POINTER(ct.c_double)),
        ("objective_offset", ct.c_double),
        ("n_box", ct.c_size_t),
        ("box_indices", ct.POINTER(ct.c_int)),
        ("box_lower", ct.POINTER(ct.c_double)),
        ("box_upper", ct.POINTER(ct.c_double)),
        ("n_cones", ct.c_size_t),
        ("cones", ct.POINTER(ConeBlock)),
        ("affine_cone_matrix", CsrMatrix),
        ("affine_cone_offset", ct.POINTER(ct.c_double)),
        ("n_affine_cones", ct.c_size_t),
        ("affine_cones", ct.POINTER(AffineConeBlock)),
    ]


class PresolvedProblem(ct.Structure):
    _fields_ = ProblemData._fields_


class Settings(ct.Structure):
    _fields_ = [
        ("feasibility_tolerance", ct.c_double),
        ("fixed_variable_tolerance", ct.c_double),
        ("fix_close_box_bounds", ct.c_int),
        ("remove_empty_rows", ct.c_int),
        ("remove_redundant_rows", ct.c_int),
        ("free_column_substitution", ct.c_int),
        ("max_aggregation_terms", ct.c_int),
        ("max_aggregation_column_degree", ct.c_int),
        ("max_aggregation_fill", ct.c_int),
        ("max_aggregation_rounds", ct.c_int),
        ("max_aggregation_scale", ct.c_double),
        ("linear_propagation", ct.c_int),
        ("max_linear_propagation_rounds", ct.c_int),
        ("linear_propagation_gpu", ct.c_int),
        ("linear_propagation_max_work_ratio", ct.c_double),
        ("linear_propagation_min_changes_per_million", ct.c_double),
        ("linear_propagation_max_stale_rounds", ct.c_int),
        ("cone_propagation", ct.c_int),
        ("max_cone_propagation_rounds", ct.c_int),
        ("cone_aware_row_activity", ct.c_int),
        ("exponential_propagation", ct.c_int),
        ("power_propagation", ct.c_int),
        ("psd_higher_order_propagation", ct.c_int),
        ("affine_psd_propagation_max_work_ratio", ct.c_double),
        ("rsoc_face_reduction", ct.c_int),
        ("psd_face_reduction", ct.c_int),
        ("exponential_face_reduction", ct.c_int),
        ("power_face_reduction", ct.c_int),
        ("finite_bound_improvement_absolute", ct.c_double),
        ("finite_bound_improvement_relative", ct.c_double),
        ("event_queue_max_average_column_degree", ct.c_double),
        ("event_queue_activity_update_ratio", ct.c_double),
        ("propagated_bound_policy", ct.c_int),
        ("affine_cone_coordinate_aggregation", ct.c_int),
        ("psd_structure_analysis", ct.c_int),
        ("psd_block_decomposition", ct.c_int),
        ("remove_empty_columns", ct.c_int),
        ("singleton_column_reduction", ct.c_int),
        ("bounded_doubleton_substitution", ct.c_int),
        ("max_bounded_doubleton_column_degree", ct.c_int),
        ("dual_fixing", ct.c_int),
        ("parallel_column_reduction", ct.c_int),
        ("remove_redundant_bounds", ct.c_int),
        ("structural_reductions_gpu", ct.c_int),
        ("parallel_row_max_average_nnz", ct.c_double),
        ("redundant_row_max_average_nnz", ct.c_double),
    ]


class DependentRowSettings(ct.Structure):
    _fields_ = [
        ("relative_tolerance", ct.c_double),
        ("rhs_tolerance", ct.c_double),
        ("pivot_threshold", ct.c_double),
        ("max_work", ct.c_size_t),
        ("max_basis_nonzeros", ct.c_size_t),
    ]


class DependentRowStats(ct.Structure):
    _fields_ = [
        ("equality_rows", ct.c_size_t),
        ("removed_rows", ct.c_size_t),
        ("inconsistent_rows", ct.c_size_t),
        ("unprocessed_rows", ct.c_size_t),
        ("basis_nonzeros", ct.c_size_t),
        ("work", ct.c_size_t),
        ("milliseconds", ct.c_double),
    ]


class Stats(ct.Structure):
    _fields_ = [
        ("rows_original", ct.c_size_t),
        ("rows_reduced", ct.c_size_t),
        ("variables_original", ct.c_size_t),
        ("variables_reduced", ct.c_size_t),
        ("nnz_A_original", ct.c_size_t),
        ("nnz_A_reduced", ct.c_size_t),
        ("nnz_Q_original", ct.c_size_t),
        ("nnz_Q_reduced", ct.c_size_t),
        ("nnz_R_original", ct.c_size_t),
        ("nnz_R_reduced", ct.c_size_t),
        ("normalized_nonnegative_variables", ct.c_size_t),
        ("normalized_nonnegative_cones", ct.c_size_t),
        ("fixed_box_variables", ct.c_size_t),
        ("substituted_free_variables", ct.c_size_t),
        ("ternary_substituted_free_variables", ct.c_size_t),
        ("tightened_box_bounds", ct.c_size_t),
        ("propagated_box_bounds", ct.c_size_t),
        ("linear_propagation_rounds", ct.c_size_t),
        ("linear_event_rounds", ct.c_size_t),
        ("linear_full_scan_rounds", ct.c_size_t),
        ("linear_full_scan_fallbacks", ct.c_size_t),
        ("linear_activity_nnz_computed", ct.c_size_t),
        ("linear_rows_processed", ct.c_size_t),
        ("linear_nnz_processed", ct.c_size_t),
        ("linear_activity_updates", ct.c_size_t),
        ("linear_budget_stops", ct.c_size_t),
        ("linear_stale_stops", ct.c_size_t),
        ("linear_propagation_milliseconds", ct.c_double),
        ("linear_gpu_rounds", ct.c_size_t),
        ("linear_gpu_fallbacks", ct.c_size_t),
        ("linear_gpu_setup_milliseconds", ct.c_double),
        ("linear_gpu_transfer_milliseconds", ct.c_double),
        ("linear_gpu_kernel_milliseconds", ct.c_double),
        ("linear_gpu_total_milliseconds", ct.c_double),
        ("linear_gpu_long_rows", ct.c_size_t),
        ("tightened_cone_envelopes", ct.c_size_t),
        ("cone_propagation_rounds", ct.c_size_t),
        ("cone_propagation_milliseconds", ct.c_double),
        ("cone_activity_rows", ct.c_size_t),
        ("cone_activity_blocks", ct.c_size_t),
        ("cone_activity_lower_support_hits", ct.c_size_t),
        ("cone_activity_upper_support_hits", ct.c_size_t),
        ("cone_activity_strengthened_rows", ct.c_size_t),
        ("cone_activity_rows_removed", ct.c_size_t),
        ("cone_activity_infeasible_rows", ct.c_size_t),
        ("redundant_row_activity_budget_skips", ct.c_size_t),
        ("redundant_row_activity_milliseconds", ct.c_double),
        ("exponential_cones_processed", ct.c_size_t),
        ("exponential_z_lower_attempts", ct.c_size_t),
        ("exponential_z_lower_hits", ct.c_size_t),
        ("exponential_x_upper_attempts", ct.c_size_t),
        ("exponential_x_upper_hits", ct.c_size_t),
        ("exponential_propagation_milliseconds", ct.c_double),
        ("power_cones_processed", ct.c_size_t),
        ("power_capacity_attempts", ct.c_size_t),
        ("power_unbounded_capacity_attempts", ct.c_size_t),
        ("power_zero_minimum_abs_z_attempts", ct.c_size_t),
        ("power_z_bound_hits", ct.c_size_t),
        ("power_axis_attempts", ct.c_size_t),
        ("power_axis_hits", ct.c_size_t),
        ("power_propagation_milliseconds", ct.c_double),
        ("psd_cones_processed", ct.c_size_t),
        ("psd_two_by_two_attempts", ct.c_size_t),
        ("psd_two_by_two_bound_hits", ct.c_size_t),
        ("psd_three_by_three_attempts", ct.c_size_t),
        ("psd_schur_attempts", ct.c_size_t),
        ("psd_schur_bound_hits", ct.c_size_t),
        ("psd_fixed_window_checks", ct.c_size_t),
        ("psd_propagation_milliseconds", ct.c_double),
        ("psd_higher_order_milliseconds", ct.c_double),
        ("cone_collapse_milliseconds", ct.c_double),
        ("fixed_cone_variables", ct.c_size_t),
        ("collapsed_cones", ct.c_size_t),
        ("reduced_rsoc_faces", ct.c_size_t),
        ("reduced_psd_faces", ct.c_size_t),
        ("reduced_exponential_faces", ct.c_size_t),
        ("reduced_power_faces", ct.c_size_t),
        ("removed_redundant_rows", ct.c_size_t),
        ("removed_singleton_rows", ct.c_size_t),
        ("removed_empty_rows", ct.c_size_t),
        ("parallel_row_budget_skips", ct.c_size_t),
        ("parallel_row_detection_milliseconds", ct.c_double),
        ("materialized_propagated_box_bounds", ct.c_size_t),
        ("suppressed_propagated_box_bounds", ct.c_size_t),
        ("aggregated_affine_cone_coordinates", ct.c_size_t),
        ("generated_affine_cone_blocks", ct.c_size_t),
        ("affine_cones_processed", ct.c_size_t),
        ("affine_cone_propagation_rounds", ct.c_size_t),
        ("affine_psd_budget_skips", ct.c_size_t),
        ("affine_psd_coordinates_skipped", ct.c_size_t),
        ("tightened_affine_cone_envelopes", ct.c_size_t),
        ("tightened_affine_variable_envelopes", ct.c_size_t),
        ("materialized_affine_cone_box_bounds", ct.c_size_t),
        ("suppressed_affine_cone_box_bounds", ct.c_size_t),
        ("reduced_affine_rsoc_faces", ct.c_size_t),
        ("reduced_affine_psd_faces", ct.c_size_t),
        ("reduced_affine_exponential_faces", ct.c_size_t),
        ("reduced_affine_power_faces", ct.c_size_t),
        ("removed_affine_cone_coordinates", ct.c_size_t),
        ("removed_affine_cone_blocks", ct.c_size_t),
        ("affine_face_reduction_milliseconds", ct.c_double),
        ("affine_psd_blocks_analyzed", ct.c_size_t),
        ("affine_psd_active_diagonal_coordinates", ct.c_size_t),
        ("affine_psd_active_offdiagonal_coordinates", ct.c_size_t),
        ("affine_psd_coefficient_columns", ct.c_size_t),
        ("affine_psd_diagonal_coefficient_columns", ct.c_size_t),
        ("affine_psd_single_diagonal_coefficient_columns", ct.c_size_t),
        ("affine_psd_connected_components", ct.c_size_t),
        ("affine_psd_largest_component_order", ct.c_size_t),
        ("affine_psd_splittable_blocks", ct.c_size_t),
        ("decomposed_affine_psd_blocks", ct.c_size_t),
        ("affine_psd_scalar_components", ct.c_size_t),
        ("affine_psd_component_blocks", ct.c_size_t),
        ("removed_affine_psd_cross_coordinates", ct.c_size_t),
        ("affine_psd_structure_milliseconds", ct.c_double),
        ("derived_affine_face_equalities", ct.c_size_t),
        ("fixed_affine_face_variables", ct.c_size_t),
        ("substituted_affine_face_variables", ct.c_size_t),
        ("affine_face_substitution_milliseconds", ct.c_double),
        ("removed_empty_columns", ct.c_size_t),
        ("removed_singleton_columns", ct.c_size_t),
        ("tightened_singleton_rows", ct.c_size_t),
        ("substituted_bounded_doubletons", ct.c_size_t),
        ("dual_fixed_columns", ct.c_size_t),
        ("merged_parallel_columns", ct.c_size_t),
        ("removed_redundant_row_lower_sides", ct.c_size_t),
        ("removed_redundant_row_upper_sides", ct.c_size_t),
        ("removed_redundant_box_lower_bounds", ct.c_size_t),
        ("removed_redundant_box_upper_bounds", ct.c_size_t),
        ("structural_gpu_passes", ct.c_size_t),
        ("structural_gpu_fallbacks", ct.c_size_t),
        ("structural_reduction_milliseconds", ct.c_double),
        ("column_csc_gpu_builds", ct.c_size_t),
        ("column_csc_gpu_fallbacks", ct.c_size_t),
        ("column_csc_gpu_milliseconds", ct.c_double),
        ("singleton_column_gpu_passes", ct.c_size_t),
        ("singleton_column_gpu_fallbacks", ct.c_size_t),
        ("singleton_column_gpu_candidates", ct.c_size_t),
        ("singleton_column_gpu_milliseconds", ct.c_double),
        ("parallel_column_gpu_passes", ct.c_size_t),
        ("parallel_column_gpu_fallbacks", ct.c_size_t),
        ("parallel_column_gpu_milliseconds", ct.c_double),
        ("parallel_row_gpu_passes", ct.c_size_t),
        ("parallel_row_gpu_fallbacks", ct.c_size_t),
        ("cone_activity_gpu_passes", ct.c_size_t),
        ("cone_activity_gpu_fallbacks", ct.c_size_t),
        ("cone_activity_gpu_candidates", ct.c_size_t),
        ("cone_gpu_rounds", ct.c_size_t),
        ("cone_gpu_linear_rounds", ct.c_size_t),
        ("cone_gpu_fallbacks", ct.c_size_t),
        ("cuda_workspace_setup_milliseconds", ct.c_double),
        ("parallel_row_gpu_milliseconds", ct.c_double),
        ("cone_activity_gpu_milliseconds", ct.c_double),
        ("cone_gpu_milliseconds", ct.c_double),
        ("cone_gpu_linear_transfer_milliseconds", ct.c_double),
        ("cone_gpu_linear_kernel_milliseconds", ct.c_double),
        ("affine_cone_gpu_rounds", ct.c_size_t),
        ("affine_cone_gpu_fallbacks", ct.c_size_t),
        ("affine_cone_gpu_milliseconds", ct.c_double),
        ("matrix_compaction_gpu_passes", ct.c_size_t),
        ("matrix_compaction_gpu_fallbacks", ct.c_size_t),
        ("matrix_compaction_gpu_milliseconds", ct.c_double),
        ("initialization_milliseconds", ct.c_double),
        ("affine_aggregation_milliseconds", ct.c_double),
        ("fast_fixed_point_milliseconds", ct.c_double),
        ("free_column_substitution_milliseconds", ct.c_double),
        ("trivial_row_reduction_milliseconds", ct.c_double),
        ("medium_fixed_point_milliseconds", ct.c_double),
        ("parallel_column_reduction_milliseconds", ct.c_double),
        ("matrix_compaction_milliseconds", ct.c_double),
        ("quadratic_compaction_milliseconds", ct.c_double),
        ("factor_compaction_milliseconds", ct.c_double),
        ("domain_compaction_milliseconds", ct.c_double),
        ("objective_compaction_milliseconds", ct.c_double),
        ("presolve_total_milliseconds", ct.c_double),
        ("fast_fixed_point_passes", ct.c_size_t),
        ("fast_fixed_point_rounds", ct.c_size_t),
        ("medium_fixed_point_rounds", ct.c_size_t),
        ("residual_row_substitutions", ct.c_size_t),
        ("linear_cache_builds", ct.c_size_t),
        ("linear_cache_reuses", ct.c_size_t),
        ("linear_cache_bound_changes", ct.c_size_t),
        ("linear_cache_rows_scheduled", ct.c_size_t),
        ("column_fixing_milliseconds", ct.c_double),
        ("singleton_column_milliseconds", ct.c_double),
        ("fixed_box_scan_milliseconds", ct.c_double),
        ("trivial_candidate_milliseconds", ct.c_double),
        ("singleton_candidates_examined", ct.c_size_t),
        ("singleton_row_terms_scanned", ct.c_size_t),
        ("singleton_row_scan_milliseconds", ct.c_double),
        ("singleton_substitution_milliseconds", ct.c_double),
    ]


class LocalEliminationSettings(ct.Structure):
    _fields_ = [
        ("affine_elimination", ct.c_int),
        ("auxiliary_projection", ct.c_int),
        ("max_eliminations", ct.c_size_t),
        ("max_row_terms", ct.c_size_t),
        ("max_column_degree", ct.c_size_t),
        ("max_candidate_nonzeros", ct.c_size_t),
        ("max_generated_rows", ct.c_size_t),
        ("max_row_growth", ct.c_size_t),
        ("max_fill", ct.c_size_t),
        ("max_work", ct.c_size_t),
        ("max_log_nonzeros", ct.c_size_t),
        ("min_relative_pivot", ct.c_double),
        ("max_substitution_growth", ct.c_double),
    ]


class KktResiduals(ct.Structure):
    _fields_ = [
        ("row_primal_violation", ct.c_double),
        ("box_primal_violation", ct.c_double),
        ("cone_primal_violation", ct.c_double),
        ("stationarity_violation", ct.c_double),
        ("row_dual_violation", ct.c_double),
        ("domain_dual_violation", ct.c_double),
        ("complementarity_violation", ct.c_double),
        ("passed", ct.c_int),
    ]


class PostsolveKktVerification(ct.Structure):
    _fields_ = [
        ("reduced", KktResiduals),
        ("original", KktResiduals),
        ("objective_absolute_error", ct.c_double),
        ("passed", ct.c_int),
    ]


STRUCTS = {
    "PreFOSCsrMatrix": CsrMatrix,
    "PreFOSConeBlock": ConeBlock,
    "PreFOSAffineConeBlock": AffineConeBlock,
    "PreFOSProblemData": ProblemData,
    "PreFOSPresolvedProblem": PresolvedProblem,
    "PreFOSSettings": Settings,
    "PreFOSStats": Stats,
    "PreFOSKKTResiduals": KktResiduals,
    "PreFOSPostsolveKKTVerification": PostsolveKktVerification,
    "PreFOSDependentRowSettings": DependentRowSettings,
    "PreFOSDependentRowStats": DependentRowStats,
    "PreFOSLocalEliminationSettings": LocalEliminationSettings,
}

_double_p = ct.POINTER(ct.c_double)
_int_p = ct.POINTER(ct.c_int)


def _pointer(array, c_type):
    """Pointer to a contiguous array; a one-element dummy stands in for an empty one so
    that no NULL reaches the library."""
    if array.size == 0:
        array = np.zeros(1, dtype=array.dtype)
    return array.ctypes.data_as(ct.POINTER(c_type)), array


def _vector(pointer, length, dtype=np.float64):
    if length == 0 or not pointer:
        return np.zeros(length, dtype=dtype)
    return np.ctypeslib.as_array(pointer, shape=(length,)).astype(dtype, copy=True)


def _csr_from_view(view):
    rows, cols, nnz = int(view.rows), int(view.cols), int(view.nnz)
    if rows == 0 or nnz == 0:
        return sp.csr_matrix((rows, cols))
    return sp.csr_matrix(
        (_vector(view.values, nnz), _vector(view.column_indices, nnz, np.int32),
         _vector(view.row_pointers, rows + 1, np.int64)),
        shape=(rows, cols),
    )


class Library:
    """The loaded v1 shared library with its prototypes."""

    def __init__(self, path=None):
        self.path = str(path or os.environ.get("PREFOS_V1_LIB", DEFAULT_LIBRARY))
        self.lib = ct.CDLL(self.path)
        lib = self.lib
        lib.prefos_default_settings.restype = Settings
        lib.prefos_default_settings.argtypes = []
        lib.prefos_strict_settings.restype = Settings
        lib.prefos_strict_settings.argtypes = []
        lib.prefos_create_presolver.argtypes = [ct.POINTER(ProblemData), ct.POINTER(Settings),
                                                ct.POINTER(ct.c_void_p)]
        lib.prefos_create_presolver.restype = ct.c_int
        lib.prefos_free_presolver.argtypes = [ct.c_void_p]
        lib.prefos_free_presolver.restype = None
        lib.prefos_run_presolve.argtypes = [ct.c_void_p]
        lib.prefos_run_presolve.restype = ct.c_int
        lib.prefos_get_reduced_problem.argtypes = [ct.c_void_p]
        lib.prefos_get_reduced_problem.restype = ct.POINTER(PresolvedProblem)
        lib.prefos_get_stats.argtypes = [ct.c_void_p]
        lib.prefos_get_stats.restype = ct.POINTER(Stats)
        lib.prefos_postsolve_primal.argtypes = [ct.c_void_p, _double_p, _double_p]
        lib.prefos_postsolve_primal.restype = ct.c_int
        lib.prefos_postsolve_primal_dual.argtypes = [
            ct.c_void_p, _double_p, _double_p, _double_p, ct.c_double, _double_p, _double_p,
            _double_p]
        lib.prefos_postsolve_primal_dual.restype = ct.c_int
        for name in ("prefos_postsolve_full_primal_dual", "prefos_postsolve_full_extended_dual"):
            function = getattr(lib, name)
            function.argtypes = [ct.c_void_p, _double_p, _double_p, _double_p, _double_p,
                                 ct.c_double, _double_p, _double_p, _double_p, _double_p]
            function.restype = ct.c_int
        lib.prefos_verify_postsolve_kkt.argtypes = [
            ct.c_void_p, _double_p, _double_p, _double_p, ct.c_double,
            ct.POINTER(PostsolveKktVerification)]
        lib.prefos_verify_postsolve_kkt.restype = ct.c_int
        lib.prefos_default_dependent_row_settings.restype = DependentRowSettings
        lib.prefos_default_dependent_row_settings.argtypes = []
        lib.prefos_set_dependent_row_settings.argtypes = [ct.c_void_p,
                                                          ct.POINTER(DependentRowSettings)]
        lib.prefos_set_dependent_row_settings.restype = ct.c_int
        lib.prefos_get_dependent_row_stats.argtypes = [ct.c_void_p]
        lib.prefos_get_dependent_row_stats.restype = ct.POINTER(DependentRowStats)
        lib.prefos_default_local_elimination_settings.restype = LocalEliminationSettings
        lib.prefos_default_local_elimination_settings.argtypes = []
        lib.prefos_set_local_elimination_settings.argtypes = [
            ct.c_void_p, ct.POINTER(LocalEliminationSettings)]
        lib.prefos_set_local_elimination_settings.restype = ct.c_int
        lib.prefos_status_string.argtypes = [ct.c_int]
        lib.prefos_status_string.restype = ct.c_char_p

    def default_settings(self, policy=POLICY_FIRST_ORDER, **overrides):
        settings = self.lib.prefos_default_settings()
        settings.propagated_bound_policy = policy
        for key, value in overrides.items():
            if not hasattr(settings, key):
                raise KeyError(f"PreFOS v1 has no setting {key!r}")
            setattr(settings, key, value)
        return settings

    def status_string(self, status):
        text = self.lib.prefos_status_string(int(status))
        return text.decode() if text else STATUS.get(int(status), str(status))


class Problem:
    """A ProblemData view of a Model; owns the arrays it points to (see the module
    docstring for the cones)."""

    def __init__(self, model):
        n = model.n
        self.keep = []
        self.struct = ProblemData()
        s = self.struct
        s.n = n
        s.A = self._csr(model.A)
        s.constraint_lower = self._array(model.row_lower, ct.c_double)
        s.constraint_upper = self._array(model.row_upper, ct.c_double)
        Q = sp.triu(model.Q, format="csr") if model.Q is not None else sp.csr_matrix((n, n))
        s.Q = self._csr(Q)
        s.q_storage = 0  # PREFOS_Q_UPPER_TRIANGULAR
        R = model.R if model.R is not None else sp.csr_matrix((0, n))
        s.R = self._csr(R)
        s.D = self._array(model.D if model.D is not None else np.zeros(0), ct.c_double)
        s.c = self._array(model.c, ct.c_double)
        s.objective_offset = model.c0
        col_lower = model.col_lower.copy()
        in_cone = np.zeros(n, dtype=bool)
        blocks = []
        for cone in model.cones:
            if cone.type == "NONNEGATIVE":
                col_lower[cone.index] = np.maximum(col_lower[cone.index], 0.0)
            else:
                in_cone[cone.index] = True
                blocks.append(cone)
        box = np.flatnonzero(~in_cone)
        s.n_box = len(box)
        s.box_indices = self._array(box, ct.c_int)
        s.box_lower = self._array(col_lower[box], ct.c_double)
        s.box_upper = self._array(model.col_upper[box], ct.c_double)
        s.n_cones = len(blocks)
        if blocks:
            array = (ConeBlock * len(blocks))()
            for slot, cone in zip(array, blocks):
                slot.type = CONE_TYPES.index(cone.type)
                slot.dimension = cone.dim
                slot.matrix_order = cone.order if cone.type == "PSD" else 0
                slot.indices = self._array(cone.index, ct.c_int)
                slot.power_alpha = cone.alpha
            self.keep.append(array)
            s.cones = ct.cast(array, ct.POINTER(ConeBlock))
        s.affine_cone_matrix = self._csr(model.G if model.G is not None
                                         else sp.csr_matrix((0, n)))
        s.affine_cone_offset = self._array(model.h if model.h is not None else np.zeros(0),
                                           ct.c_double)
        s.n_affine_cones = len(model.affine)
        if model.affine:
            array = (AffineConeBlock * len(model.affine))()
            for slot, cone in zip(array, model.affine):
                slot.type = CONE_TYPES.index(cone.type)
                slot.dimension = cone.dim
                slot.matrix_order = cone.order if cone.type == "PSD" else 0
                slot.power_alpha = cone.alpha
            self.keep.append(array)
            s.affine_cones = ct.cast(array, ct.POINTER(AffineConeBlock))

    def _array(self, values, c_type):
        dtype = np.float64 if c_type is ct.c_double else np.int32
        array = np.ascontiguousarray(values, dtype=dtype)
        pointer, kept = _pointer(array, c_type)
        self.keep.append(kept)
        return pointer

    def _csr(self, matrix):
        matrix = canonical_csr(matrix)
        if matrix.nnz > np.iinfo(np.int32).max:
            raise ValueError("v1 takes at most INT_MAX nonzeros")
        view = CsrMatrix()
        view.rows, view.cols, view.nnz = matrix.shape[0], matrix.shape[1], matrix.nnz
        view.values = self._array(matrix.data, ct.c_double)
        view.column_indices = self._array(matrix.indices, ct.c_int)
        view.row_pointers = self._array(matrix.indptr, ct.c_int)
        return view


def reduced_model(view, name=""):
    """Copy a PresolvedProblem into a Model (cones and affine cones included)."""
    n = int(view.n)
    A = _csr_from_view(view.A)
    cones = []
    for k in range(int(view.n_cones)):
        block = view.cones[k]
        dim = int(block.dimension)
        cones.append(Cone(CONE_TYPES[int(block.type)], dim,
                          index=_vector(block.indices, dim, np.int32),
                          order=int(block.matrix_order) if int(block.type) == 3 else 0,
                          alpha=float(block.power_alpha) if int(block.type) == 5 else 0.0))
    affine = []
    for k in range(int(view.n_affine_cones)):
        block = view.affine_cones[k]
        affine.append(Cone(CONE_TYPES[int(block.type)], int(block.dimension),
                           order=int(block.matrix_order) if int(block.type) == 3 else 0,
                           alpha=float(block.power_alpha) if int(block.type) == 5 else 0.0))
    G = h = None
    if affine:
        G = _csr_from_view(view.affine_cone_matrix)
        h = _vector(view.affine_cone_offset, G.shape[0])
    Q = None
    if int(view.Q.nnz):
        stored = _csr_from_view(view.Q)
        if view.q_storage == 2:
            Q = stored
        else:
            Q = stored + stored.T - sp.diags(stored.diagonal())
    R = D = None
    if int(view.R.rows) and int(view.R.nnz):
        R = _csr_from_view(view.R)
        D = _vector(view.D, int(view.R.rows))
    col_lower = np.full(n, -np.inf)
    col_upper = np.full(n, np.inf)
    n_box = int(view.n_box)
    index = _vector(view.box_indices, n_box, np.int64)
    col_lower[index] = _vector(view.box_lower, n_box)
    col_upper[index] = _vector(view.box_upper, n_box)
    return Model(A=A, row_lower=_vector(view.constraint_lower, A.shape[0]),
                 row_upper=_vector(view.constraint_upper, A.shape[0]), col_lower=col_lower,
                 col_upper=col_upper, c=_vector(view.c, n), c0=float(view.objective_offset),
                 Q=Q, R=R, D=D, cones=cones, G=G, h=h, affine=affine, name=name)


def chainsdp_local_elimination(library, model):
    """v1's local elimination budgets as ChainSDP sets them (GIPM apps/prefos_presolve.c,
    create_presolver): totals over the call, scaled with the model so that long horizons
    eliminate as many free columns as short ones."""
    local = library.lib.prefos_default_local_elimination_settings()
    nnz = model.A.nnz
    local.max_eliminations = model.n
    local.max_fill = max(local.max_fill, nnz)
    local.max_work = max(local.max_work, 100 * nnz)
    local.max_log_nonzeros = max(local.max_log_nonzeros, 10 * nnz)
    return local


class Presolver:
    """One v1 presolver over a Model. Use as a context manager or call close().
    ``local_elimination`` is a LocalEliminationSettings (None: v1's defaults)."""

    def __init__(self, library, model, settings=None, dependent_rows=False,
                 local_elimination=None):
        self.library = library
        self.model = model
        self.problem = Problem(model)
        self.settings = settings if settings is not None else library.default_settings()
        self.handle = ct.c_void_p()
        start = time.perf_counter()
        status = library.lib.prefos_create_presolver(ct.byref(self.problem.struct),
                                                     ct.byref(self.settings),
                                                     ct.byref(self.handle))
        self.create_seconds = time.perf_counter() - start
        if status != 0:
            self.handle = ct.c_void_p()
            raise RuntimeError(f"prefos_create_presolver: {library.status_string(status)}")
        if local_elimination is not None:
            status = library.lib.prefos_set_local_elimination_settings(
                self.handle, ct.byref(local_elimination))
            if status != 0:
                self.close()
                raise RuntimeError(f"prefos_set_local_elimination_settings: {status}")
        if dependent_rows:
            rows = library.lib.prefos_default_dependent_row_settings()
            status = library.lib.prefos_set_dependent_row_settings(self.handle, ct.byref(rows))
            if status != 0:
                self.close()
                raise RuntimeError(f"prefos_set_dependent_row_settings: {status}")
        self.run_seconds = None

    def run(self):
        """Run the presolve; returns the v1 status code."""
        start = time.perf_counter()
        status = self.library.lib.prefos_run_presolve(self.handle)
        self.run_seconds = time.perf_counter() - start
        return int(status)

    def reduced(self):
        view = self.library.lib.prefos_get_reduced_problem(self.handle)
        if not view:
            raise RuntimeError("no reduced problem")
        return reduced_model(view.contents, name=self.model.name)

    def stats(self):
        pointer = self.library.lib.prefos_get_stats(self.handle)
        if not pointer:
            return {}
        stats = pointer.contents
        return {name: getattr(stats, name) for name, _ in Stats._fields_}

    def postsolve(self, x, y, z, tolerance):
        """Primal-dual postsolve; returns (status, x, y, z) of the original model."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        z = np.ascontiguousarray(z, dtype=np.float64)
        out_x = np.zeros(max(self.model.n, 1))
        out_y = np.zeros(max(self.model.m, 1))
        out_z = np.zeros(max(self.model.n, 1))
        px, kx = _pointer(x, ct.c_double)
        py, ky = _pointer(y, ct.c_double)
        pz, kz = _pointer(z, ct.c_double)
        status = self.library.lib.prefos_postsolve_primal_dual(
            self.handle, px, py, pz, float(tolerance), out_x.ctypes.data_as(_double_p),
            out_y.ctypes.data_as(_double_p), out_z.ctypes.data_as(_double_p))
        del kx, ky, kz
        return (int(status), out_x[: self.model.n], out_y[: self.model.m],
                out_z[: self.model.n])

    def postsolve_full(self, x, y, z, affine_z, tolerance, extended=False):
        """Full (affine-cone) primal-dual recovery, or the extended one after a facial
        reduction; returns (status, x, y, z, affine_z) of the original model (affine_z None
        without affine cones)."""
        g_rows = self.model.G.shape[0] if self.model.G is not None else 0
        inputs = [np.ascontiguousarray(v if v is not None else np.zeros(0), dtype=np.float64)
                  for v in (x, y, z, affine_z)]
        pointers = [_pointer(v, ct.c_double) for v in inputs]
        outputs = [np.zeros(max(size, 1)) for size in
                   (self.model.n, self.model.m, self.model.n, g_rows)]
        function = (self.library.lib.prefos_postsolve_full_extended_dual if extended
                    else self.library.lib.prefos_postsolve_full_primal_dual)
        status = function(self.handle, *(pointer for pointer, _ in pointers), float(tolerance),
                          *(out.ctypes.data_as(_double_p) for out in outputs))
        del pointers
        return (int(status), outputs[0][: self.model.n], outputs[1][: self.model.m],
                outputs[2][: self.model.n], outputs[3][:g_rows] if g_rows else None)

    def close(self):
        if self.handle:
            self.library.lib.prefos_free_presolver(self.handle)
            self.handle = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
