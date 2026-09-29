/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PREFOS_LOCAL_ELIMINATION_H
#define PREFOS_LOCAL_ELIMINATION_H

#include <PreFOS/PreFOS.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* Default-enabled CPU transformations, before the existing presolve passes.
     * A CUDA-enabled downstream presolver receives the smaller resulting model.
     * Limits apply to the whole call unless a field explicitly says per candidate.
     */
    typedef struct
    {
        int affine_elimination;
        int auxiliary_projection;
        size_t max_eliminations;
        size_t max_row_terms;          /* Per equality pivot. */
        size_t max_column_degree;      /* Per candidate, counting ranged sides. */
        size_t max_candidate_nonzeros; /* Local arithmetic and record footprint. */
        size_t max_generated_rows;     /* Per projection pivot. */
        size_t max_row_growth;         /* Per projection pivot. */
        size_t max_fill;               /* Cumulative positive matrix nnz growth. */
        size_t max_work;
        size_t max_log_nonzeros;
        double min_relative_pivot;
        double max_substitution_growth;
    } PreFOSLocalEliminationSettings;

    typedef struct
    {
        size_t affine_eliminations;
        size_t projected_variables;
        size_t generated_rows;
        size_t budget_rejections;
        size_t numerical_rejections;
        size_t work;
        size_t added_nonzeros;
        size_t log_nonzeros;
        size_t facial_reduction_fallbacks;
        double milliseconds;
    } PreFOSLocalEliminationStats;

    PREFOS_API PreFOSLocalEliminationSettings
    prefos_default_local_elimination_settings(void);

    /* Enabled by default. Call before the first run to customize or disable it.
     * NULL disables the stage.
     * The presolver copies settings; no caller-owned storage is retained.
     */
    PREFOS_API PreFOSStatus prefos_set_local_elimination_settings(
        PreFOSPresolver *presolver, const PreFOSLocalEliminationSettings *settings);

    PREFOS_API const PreFOSLocalEliminationStats *
    prefos_get_local_elimination_stats(const PreFOSPresolver *presolver);

#ifdef __cplusplus
}
#endif
#endif
