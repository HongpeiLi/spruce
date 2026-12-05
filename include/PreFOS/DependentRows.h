/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PREFOS_DEPENDENT_ROWS_H
#define PREFOS_DEPENDENT_ROWS_H

#include <PreFOS/PreFOS.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* Optional stage after the presolve: removes equality rows of the reduced
     * model that are linear combinations of its other equality rows.
     *
     * Equality rows are reduced in order by sparse elimination against the
     * rows kept so far. A row whose remainder is at most relative_tolerance
     * times its largest coefficient is dependent; it is removed when its
     * right-hand side agrees with the same combination of kept right-hand
     * sides within rhs_tolerance * max(1, scale), and kept otherwise (the model
     * is then infeasible, which the solver reports). Rows not reached within
     * the budgets are kept. Interior-point solvers need this: dependent rows
     * make their normal equations singular.
     *
     * After the stage, prefos_get_reduced_problem returns the model without
     * the removed rows, and every entry point taking reduced_y takes duals of
     * that model; a removed row receives a zero dual. Disabled by default. */
    typedef struct
    {
        double relative_tolerance; /* Default 1e-9. */
        double rhs_tolerance;      /* Default 1e-9. */
        /* Threshold partial pivoting, in (0,1]; default 0.1. */
        double pivot_threshold;
        size_t max_work;           /* Floating-point updates; default 2e9. */
        size_t max_basis_nonzeros; /* Stored elimination rows; default 5e7. */
    } PreFOSDependentRowSettings;

    typedef struct
    {
        size_t equality_rows;
        size_t removed_rows;
        size_t inconsistent_rows; /* Dependent but kept: rhs disagrees. */
        size_t unprocessed_rows;  /* Kept after a budget stopped the stage. */
        size_t basis_nonzeros;
        size_t work;
        double milliseconds;
    } PreFOSDependentRowStats;

    PREFOS_API PreFOSDependentRowSettings
    prefos_default_dependent_row_settings(void);

    /* Call before the first run. NULL disables the stage. The presolver copies
     * the settings. */
    PREFOS_API PreFOSStatus prefos_set_dependent_row_settings(
        PreFOSPresolver *presolver, const PreFOSDependentRowSettings *settings);

    PREFOS_API const PreFOSDependentRowStats *
    prefos_get_dependent_row_stats(const PreFOSPresolver *presolver);

    /* Rows of the model before the stage that the returned reduced model keeps,
     * in order; NULL with count = rows when the stage removed nothing. */
    PREFOS_API const int *
    prefos_get_dependent_row_kept_rows(const PreFOSPresolver *presolver,
                                       size_t *count);

#ifdef __cplusplus
}
#endif
#endif
