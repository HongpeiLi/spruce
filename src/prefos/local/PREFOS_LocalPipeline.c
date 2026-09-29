/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../core/PREFOS_Timer.h"
#include "PREFOS_LocalInternal.h"

PreFOSLocalEliminationSettings prefos_default_local_elimination_settings(void)
{
    PreFOSLocalEliminationSettings settings = {0};
    settings.affine_elimination = 1;
    settings.auxiliary_projection = 1;
    settings.max_eliminations = 10000;
    settings.max_row_terms = 32;
    settings.max_column_degree = 64;
    settings.max_candidate_nonzeros = 4096;
    settings.max_generated_rows = 32;
    settings.max_row_growth = 0;
    settings.max_fill = 65536;
    settings.max_work = 10000000;
    settings.max_log_nonzeros = 1000000;
    settings.min_relative_pivot = 1e-2;
    settings.max_substitution_growth = 64.0;
    return settings;
}

PreFOSStatus
prefos_set_local_elimination_settings(PreFOSPresolver *presolver,
                                      const PreFOSLocalEliminationSettings *settings)
{
    if (!presolver || presolver->local_config_locked)
        return PREFOS_STATUS_INVALID_ARGUMENT;
    if (settings &&
        ((settings->affine_elimination != 0 && settings->affine_elimination != 1) ||
         (settings->auxiliary_projection != 0 &&
          settings->auxiliary_projection != 1) ||
         settings->max_eliminations > INT_MAX ||
         settings->max_row_terms >= INT_MAX ||
         settings->max_column_degree > INT_MAX ||
         settings->max_candidate_nonzeros > INT_MAX ||
         settings->max_generated_rows > INT_MAX ||
         settings->max_row_growth > INT_MAX ||
         !isfinite(settings->min_relative_pivot) ||
         settings->min_relative_pivot <= 0.0 || settings->min_relative_pivot > 1.0 ||
         !isfinite(settings->max_substitution_growth) ||
         settings->max_substitution_growth < 1.0))
        return PREFOS_STATUS_INVALID_ARGUMENT;
    presolver->local_enabled = settings != NULL;
    if (settings) presolver->local_settings = *settings;
    return PREFOS_STATUS_OK;
}

const PreFOSLocalEliminationStats *
prefos_get_local_elimination_stats(const PreFOSPresolver *presolver)
{
    return presolver ? &presolver->local_stats : NULL;
}

void prefos_local_pipeline_clear(PreFOSPresolver *presolver)
{
    if (presolver->local_delegate)
    {
        /* The child's reduced model is borrowed, never separately freed. */
        memset(&presolver->reduced, 0, sizeof(presolver->reduced));
        prefos_free_presolver(presolver->local_delegate);
        presolver->local_delegate = NULL;
    }
    prefos_local_stage_free(presolver->local_stage);
    presolver->local_stage = NULL;
}

static int has_unmapped_faces(const PreFOSPresolver *child)
{
    size_t i;
    if (child->n_facial_reductions || child->n_affine_face_substitutions) return 1;
    for (i = 0; i < child->original.n_affine_cones; ++i)
        if (child->input_affine_rsoc_zero_axis &&
            child->input_affine_rsoc_zero_axis[i])
            return 1;
    for (i = 0; i < child->original.n_cones; ++i)
        if (child->generated_affine_rsoc_zero_axis &&
            child->generated_affine_rsoc_zero_axis[i])
            return 1;
    return 0;
}

PreFOSStatus prefos_local_pipeline_run(PreFOSPresolver *presolver)
{
    PreFOSLocalStage *stage = NULL;
    PreFOSStatus status;
    PreFOSTimestamp start, stop;
    prefos_internal_timer_now(&start);
    /* A prior call may have used either the native or composed path. */
    prefos_internal_clear_presolve_state(presolver);
    status = prefos_local_stage_build(&presolver->original,
                                      &presolver->local_settings, &stage);
    if (stage) presolver->local_stats = stage->stats;
    /* A final factor-offset fold can overflow even when individual pivots did
     * not. In that case retain the entire original problem. */
    if (status == PREFOS_STATUS_NUMERICAL_ERROR)
    {
        ++presolver->local_stats.numerical_rejections;
        prefos_local_stage_free(stage);
        stage = NULL;
        presolver->local_stats.affine_eliminations = 0;
        presolver->local_stats.projected_variables = 0;
        status = PREFOS_STATUS_OK;
    }
    if (status != PREFOS_STATUS_OK)
    {
        prefos_local_stage_free(stage);
        return status;
    }
    if (stage && !stage->n_steps)
    {
        prefos_local_stage_free(stage);
        stage = NULL;
    }
    if (!stage)
    {
        /* Avoid a second model copy when screening or candidate checks reject
         * every transformation. The root owns the native recovery state. */
        status = prefos_internal_run_native(presolver);
        goto finish;
    }
    presolver->local_stage = stage;
    status = prefos_create_presolver(&stage->output, &presolver->settings,
                                     &presolver->local_delegate);
    if (status != PREFOS_STATUS_OK) return status;
    prefos_internal_free_problem_data(&stage->output);
    /* Compose exactly one local stage, regardless of the public default. */
    status = prefos_internal_run_native(presolver->local_delegate);
    if (stage && has_unmapped_faces(presolver->local_delegate))
    {
        /* Existing extended face proofs refer to original row IDs. Preserve
         * their public semantics by rerunning without the optional stage. */
        prefos_local_pipeline_clear(presolver);
        ++presolver->local_stats.facial_reduction_fallbacks;
        presolver->local_stats.affine_eliminations = 0;
        presolver->local_stats.projected_variables = 0;
        status = prefos_internal_run_native(presolver);
        goto finish;
    }
    presolver->stats = presolver->local_delegate->stats;
    presolver->stats.rows_original = presolver->original.A.rows;
    presolver->stats.variables_original = presolver->original.n;
    presolver->stats.nnz_A_original = presolver->original.A.nnz;
    presolver->stats.nnz_Q_original = presolver->original.Q.nnz;
    presolver->stats.nnz_R_original = presolver->original.R.nnz;
    presolver->stats.normalized_nonnegative_variables =
        presolver->normalized_nonnegative_variables;
    presolver->stats.normalized_nonnegative_cones =
        presolver->normalized_nonnegative_cones;
    presolver->has_run = presolver->local_delegate->has_run;
    if (presolver->has_run) presolver->reduced = presolver->local_delegate->reduced;
finish:
    prefos_internal_timer_now(&stop);
    presolver->stats.presolve_total_milliseconds =
        prefos_internal_timer_elapsed_milliseconds(&start, &stop);
    if (status == PREFOS_STATUS_OK && presolver->local_stage)
        return PREFOS_STATUS_REDUCED;
    return status;
}

static PreFOSStatus recover_child(const PreFOSPresolver *child, const double *x,
                                  const double *y, const double *z,
                                  const double *affine_z, double tolerance,
                                  PreFOSLocalRecoveryMode mode, int extended,
                                  double *ox, double *oy, double *oz, double *og)
{
    if (mode == PREFOS_LOCAL_RECOVER_PRIMAL)
        return prefos_postsolve_primal(child, x, ox);
    if (mode == PREFOS_LOCAL_RECOVER_RAY)
        return prefos_postsolve_unbounded_ray(child, x, tolerance, ox);
    if (mode == PREFOS_LOCAL_RECOVER_CERTIFICATE)
        return extended ? prefos_postsolve_extended_infeasibility_certificate(
                              child, y, z, affine_z, tolerance, oy, oz, og)
                        : prefos_postsolve_infeasibility_certificate(
                              child, y, z, affine_z, tolerance, oy, oz, og);
    return extended ? prefos_postsolve_full_extended_dual(child, x, y, z, affine_z,
                                                          tolerance, ox, oy, oz, og)
                    : prefos_postsolve_full_primal_dual(child, x, y, z, affine_z,
                                                        tolerance, ox, oy, oz, og);
}

PreFOSStatus prefos_local_pipeline_recover(
    const PreFOSPresolver *presolver, const double *x, const double *y,
    const double *z, const double *affine_z, double tolerance,
    PreFOSLocalRecoveryMode mode, int extended, double *original_x,
    double *original_y, double *original_z, double *original_affine_z)
{
    const PreFOSLocalStage *stage = presolver->local_stage;
    double *ix = NULL, *iy = NULL, *iz = NULL, *ig = NULL;
    PreFOSStatus status;
    if (!stage)
        return recover_child(presolver->local_delegate, x, y, z, affine_z, tolerance,
                             mode, extended, original_x, original_y, original_z,
                             original_affine_z);
    if (mode != PREFOS_LOCAL_RECOVER_CERTIFICATE)
        ix = (double *) calloc(stage->output_n, sizeof(double));
    if (mode == PREFOS_LOCAL_RECOVER_PRIMAL_DUAL ||
        mode == PREFOS_LOCAL_RECOVER_CERTIFICATE)
    {
        iy = (double *) calloc(stage->output_m, sizeof(double));
        iz = (double *) calloc(stage->output_n, sizeof(double));
        ig = (double *) calloc(stage->output_g, sizeof(double));
    }
    if ((mode != PREFOS_LOCAL_RECOVER_CERTIFICATE && stage->output_n && !ix) ||
        ((mode == PREFOS_LOCAL_RECOVER_PRIMAL_DUAL ||
          mode == PREFOS_LOCAL_RECOVER_CERTIFICATE) &&
         ((stage->output_m && !iy) || (stage->output_n && !iz) ||
          (stage->output_g && !ig))))
    {
        status = PREFOS_STATUS_OUT_OF_MEMORY;
        goto cleanup;
    }
    status = recover_child(presolver->local_delegate, x, y, z, affine_z, tolerance,
                           mode, extended, ix, iy, iz, ig);
    if (status == PREFOS_STATUS_OK)
        status = prefos_local_recover(stage, ix, iy, iz, ig, tolerance,
                                      mode == PREFOS_LOCAL_RECOVER_CERTIFICATE,
                                      mode == PREFOS_LOCAL_RECOVER_RAY, original_x,
                                      original_y, original_z, original_affine_z);
cleanup:
    free(ix);
    free(iy);
    free(iz);
    free(ig);
    return status;
}
