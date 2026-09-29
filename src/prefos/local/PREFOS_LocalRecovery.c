/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "PREFOS_LocalInternal.h"

static long double dot(const PreFOSLocalVector *v, const double *x, int skip)
{
    size_t i;
    long double value = 0.0L;
    for (i = 0; i < v->count; ++i)
        if (v->indices[i] != skip)
            value += (long double) v->values[i] * x[v->indices[i]];
    return value;
}

static PreFOSStatus recover_interval(const PreFOSLocalStep *step, int ray,
                                     double tolerance, double *x)
{
    size_t i;
    long double lower = -INFINITY, upper = INFINITY, value = 0.0L;
    for (i = 0; i < step->n_sides; ++i)
    {
        const PreFOSLocalSide *side = &step->sides[i];
        double pivot = prefos_local_vector_get(&side->coefficients, step->column);
        long double bound =
            ((ray ? 0.0L : side->rhs) - dot(&side->coefficients, x, step->column)) /
            pivot;
        if (!isfinite(bound)) return PREFOS_STATUS_NUMERICAL_ERROR;
        if (pivot > 0.0)
            lower = fmaxl(lower, bound);
        else
            upper = fminl(upper, bound);
    }
    if (lower > upper)
    {
        if (lower - upper >
            (long double) tolerance * fmaxl(1.0L, fmaxl(fabsl(lower), fabsl(upper))))
            return PREFOS_STATUS_NUMERICAL_ERROR;
        value = 0.5L * lower + 0.5L * upper;
    }
    else
        value = fmaxl(lower, fminl(upper, value));
    return prefos_local_finite_cast(value, &x[step->column])
               ? PREFOS_STATUS_OK
               : PREFOS_STATUS_NUMERICAL_ERROR;
}

static int add_side_dual(const PreFOSLocalSide *side, long double multiplier,
                         int column, double *y, double *z)
{
    double *target = side->row < 0 ? &z[column] : &y[side->row];
    return prefos_local_finite_cast((long double) *target + side->sign * multiplier,
                                    target);
}

PreFOSStatus prefos_local_recover(const PreFOSLocalStage *stage, const double *x,
                                  const double *y, const double *z,
                                  const double *affine_z, double tolerance,
                                  int certificate, int ray, double *original_x,
                                  double *original_y, double *original_z,
                                  double *original_affine_z)
{
    size_t i, k;
    int dual = original_z != NULL || (certificate && !stage->input->n);
    double *all_y = NULL;
    PreFOSStatus status = PREFOS_STATUS_OK;
    if (!certificate)
    {
        if (stage->input->n) memset(original_x, 0, stage->input->n * sizeof(double));
        for (i = 0; i < stage->output_n; ++i)
            original_x[stage->output_columns[i]] = x[i];
    }
    if (dual)
    {
        all_y = (double *) calloc(stage->recovery_rows, sizeof(double));
        if (stage->recovery_rows && !all_y) return PREFOS_STATUS_OUT_OF_MEMORY;
        if (stage->input->n) memset(original_z, 0, stage->input->n * sizeof(double));
        for (i = 0; i < stage->output_n; ++i)
            original_z[stage->output_columns[i]] = z[i];
        for (i = 0; i < stage->output_m; ++i) all_y[stage->output_rows[i]] = y[i];
        for (i = 0; i < stage->input->affine_cone_matrix.rows; ++i)
            original_affine_z[i] = affine_z[i];
    }
    for (k = stage->n_steps; k > 0; --k)
    {
        const PreFOSLocalStep *step = &stage->steps[k - 1];
        if (step->type == PREFOS_LOCAL_AFFINE)
        {
            if (!certificate &&
                !prefos_local_finite_cast((ray ? 0.0L : step->constant) +
                                              dot(&step->terms, original_x, -1),
                                          &original_x[step->column]))
            {
                status = PREFOS_STATUS_NUMERICAL_ERROR;
                goto cleanup;
            }
            if (dual)
            {
                long double value = certificate
                                        ? 0.0L
                                        : step->gradient_constant +
                                              dot(&step->gradient, original_x, -1);
                if (step->bound_row >= 0)
                {
                    original_z[step->column] = all_y[step->bound_row];
                    all_y[step->bound_row] = 0.0;
                }
                value += original_z[step->column];
                value += dot(&step->row_column, all_y, step->source_row);
                value += dot(&step->affine_column, original_affine_z, -1);
                if (!prefos_local_finite_cast(-value / step->pivot,
                                              &all_y[step->source_row]))
                {
                    status = PREFOS_STATUS_NUMERICAL_ERROR;
                    goto cleanup;
                }
            }
        }
        else
        {
            if (!certificate)
            {
                status = recover_interval(step, ray, tolerance, original_x);
                if (status != PREFOS_STATUS_OK) goto cleanup;
            }
            if (dual)
            {
                for (i = 0; i < step->n_sides; ++i)
                    if (step->sides[i].row >= 0) all_y[step->sides[i].row] = 0.0;
                original_z[step->column] = 0.0;
                for (i = 0; i < step->n_pairs; ++i)
                {
                    const PreFOSLocalPair *pair = &step->pairs[i];
                    double multiplier = all_y[pair->row];
                    if (!add_side_dual(&step->sides[pair->positive],
                                       (long double) pair->positive_weight *
                                           multiplier,
                                       step->column, all_y, original_z) ||
                        !add_side_dual(&step->sides[pair->negative],
                                       (long double) pair->negative_weight *
                                           multiplier,
                                       step->column, all_y, original_z))
                    {
                        status = PREFOS_STATUS_NUMERICAL_ERROR;
                        goto cleanup;
                    }
                    all_y[pair->row] = 0.0;
                }
            }
        }
    }
    if (dual && stage->input->A.rows)
        memcpy(original_y, all_y, stage->input->A.rows * sizeof(double));
cleanup:
    free(all_y);
    return status;
}
