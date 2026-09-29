/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "PREFOS_LocalInternal.h"

typedef enum
{
    LOCAL_LINEAR_ROW,
    LOCAL_FACTOR_ROW,
    LOCAL_AFFINE_CONE_ROW
} LocalRowKind;

static int shifted_bound(double bound, double coefficient, double shift, double *out)
{
    if (isinf(bound))
    {
        *out = bound;
        return 1;
    }
    return prefos_local_finite_cast(
        (long double) bound - (long double) coefficient * shift, out);
}

static PreFOSStatus substitute_rows(PreFOSLocalStage *stage,
                                    PreFOSLocalTransaction *tx,
                                    PreFOSLocalMatrix *matrix,
                                    const PreFOSLocalVector *column,
                                    LocalRowKind kind)
{
    size_t i;
    for (i = 0; i < column->count; ++i)
    {
        int row = column->indices[i];
        double coefficient = column->values[i], lower = 0.0, upper = 0.0;
        PreFOSLocalVector replacement = {0};
        PreFOSStatus status;
        if (kind == LOCAL_LINEAR_ROW && row == tx->step.source_row) continue;
        status = prefos_local_vector_combine(&matrix->rows[row].coefficients, 1.0L,
                                             &tx->step.terms, coefficient,
                                             tx->step.column, &replacement);
        if (status != PREFOS_STATUS_OK) return status;
        if (kind == LOCAL_LINEAR_ROW)
        {
            if (!shifted_bound(matrix->rows[row].lower, coefficient,
                               tx->step.constant, &lower) ||
                !shifted_bound(matrix->rows[row].upper, coefficient,
                               tx->step.constant, &upper))
            {
                prefos_local_vector_free(&replacement);
                return PREFOS_STATUS_NUMERICAL_ERROR;
            }
        }
        else
        {
            double offset;
            double old = kind == LOCAL_FACTOR_ROW ? stage->factor_offset[row]
                                                  : stage->affine_offset[row];
            if (!prefos_local_finite_cast((long double) old +
                                              (long double) coefficient *
                                                  tx->step.constant,
                                          &offset))
            {
                prefos_local_vector_free(&replacement);
                return PREFOS_STATUS_NUMERICAL_ERROR;
            }
            status = prefos_local_vector_assign(kind == LOCAL_FACTOR_ROW
                                                    ? &tx->factor_offset_changes
                                                    : &tx->affine_offset_changes,
                                                row, offset);
            if (status != PREFOS_STATUS_OK)
            {
                prefos_local_vector_free(&replacement);
                return status;
            }
        }
        status = prefos_local_transaction_add(tx, matrix, row, &replacement, lower,
                                              upper, 1);
        prefos_local_vector_free(&replacement);
        if (status != PREFOS_STATUS_OK) return status;
    }
    return PREFOS_STATUS_OK;
}

static PreFOSStatus record_gradient(PreFOSLocalStage *stage,
                                    PreFOSLocalTransaction *tx,
                                    const PreFOSLocalVector *factor)
{
    size_t i;
    long double constant = stage->c[tx->step.column];
    PreFOSStatus status = prefos_local_vector_copy(
        &stage->Q.rows[tx->step.column].coefficients, &tx->step.gradient);
    if (status != PREFOS_STATUS_OK) return status;
    for (i = 0; i < factor->count; ++i)
    {
        int row = factor->indices[i];
        long double weight = (long double) stage->input->D[row] * factor->values[i];
        PreFOSLocalVector next = {0};
        status = prefos_local_vector_combine(&tx->step.gradient, 1.0L,
                                             &stage->R.rows[row].coefficients,
                                             weight, -1, &next);
        if (status != PREFOS_STATUS_OK) return status;
        prefos_local_vector_free(&tx->step.gradient);
        tx->step.gradient = next;
        constant += weight * stage->factor_offset[row];
    }
    return prefos_local_finite_cast(constant, &tx->step.gradient_constant)
               ? PREFOS_STATUS_OK
               : PREFOS_STATUS_NUMERICAL_ERROR;
}

static PreFOSStatus transform_objective(PreFOSLocalStage *stage,
                                        PreFOSLocalTransaction *tx,
                                        const PreFOSLocalVector *support)
{
    int pivot = tx->step.column;
    const PreFOSLocalVector *q = &stage->Q.rows[pivot].coefficients;
    const PreFOSLocalVector *s = &tx->step.terms;
    double diagonal = prefos_local_vector_get(q, pivot);
    double shift = tx->step.constant;
    size_t i, j;
    PreFOSLocalVector empty = {0};
    PreFOSStatus status;
    for (i = 0; i < support->count; ++i)
    {
        int row = support->indices[i];
        double linear;
        if (!prefos_local_finite_cast(
                (long double) stage->c[row] +
                    (long double) prefos_local_vector_get(q, row) * shift +
                    (long double) prefos_local_vector_get(s, row) *
                        ((long double) stage->c[pivot] +
                         (long double) diagonal * shift),
                &linear))
            return PREFOS_STATUS_NUMERICAL_ERROR;
        status = prefos_local_vector_assign(&tx->objective_changes, row, linear);
        if (status != PREFOS_STATUS_OK) return status;
        if (q->count)
        {
            PreFOSLocalVector replacement = {0};
            status =
                prefos_local_vector_combine(&stage->Q.rows[row].coefficients, 1.0L,
                                            &empty, 0.0L, pivot, &replacement);
            if (status != PREFOS_STATUS_OK) return status;
            for (j = 0; j < support->count; ++j)
            {
                int col = support->indices[j];
                int first = row < col ? row : col, second = row < col ? col : row;
                double a = prefos_local_vector_get(s, first);
                double b = prefos_local_vector_get(s, second);
                double value;
                /* The same expression order gives identical symmetric entries. */
                if (!prefos_local_finite_cast(
                        (long double) prefos_local_vector_get(
                            &stage->Q.rows[first].coefficients, second) +
                            (long double) a * prefos_local_vector_get(q, second) +
                            (long double) b * prefos_local_vector_get(q, first) +
                            (long double) diagonal * a * b,
                        &value))
                {
                    prefos_local_vector_free(&replacement);
                    return PREFOS_STATUS_NUMERICAL_ERROR;
                }
                status = prefos_local_vector_set(&replacement, col, value);
                if (status != PREFOS_STATUS_OK)
                {
                    prefos_local_vector_free(&replacement);
                    return status;
                }
            }
            status = prefos_local_transaction_add(tx, &stage->Q, row, &replacement,
                                                  0.0, 0.0, 1);
            prefos_local_vector_free(&replacement);
            if (status != PREFOS_STATUS_OK) return status;
        }
    }
    if (!prefos_local_finite_cast((long double) stage->objective_offset +
                                      (long double) stage->c[pivot] * shift +
                                      0.5L * diagonal * shift * shift,
                                  &tx->objective_offset))
        return PREFOS_STATUS_NUMERICAL_ERROR;
    return prefos_local_transaction_add(tx, &stage->Q, pivot, &empty, 0.0, 0.0, 0);
}

PreFOSStatus prefos_local_try_affine(PreFOSLocalStage *stage, int row, int column,
                                     int *accepted)
{
    PreFOSLocalTransaction tx = {0};
    PreFOSLocalVector factor = {0}, support = {0}, empty = {0};
    const PreFOSLocalVector *source = &stage->A.rows[row].coefficients;
    PreFOSStatus status = PREFOS_STATUS_OK;
    double pivot = prefos_local_vector_get(source, column), largest = 0.0;
    long double growth = 0.0L;
    size_t i, cost = 0;
    int box = stage->box_position[column];
    *accepted = 0;
    tx.step.type = PREFOS_LOCAL_AFFINE;
    tx.step.column = column;
    tx.step.source_row = row;
    tx.step.bound_row = -1;
    tx.step.pivot = pivot;
    if (!stage->active[column] || box < 0 || !stage->A.rows[row].active ||
        !isfinite(stage->A.rows[row].lower) ||
        stage->A.rows[row].lower != stage->A.rows[row].upper || pivot == 0.0)
        return PREFOS_STATUS_OK;
    if (source->count - 1 > stage->settings.max_row_terms) goto budget;
    for (i = 0; i < source->count; ++i)
        largest = fmax(largest, fabs(source->values[i]));
    if ((long double) fabs(pivot) <
        (long double) largest * stage->settings.min_relative_pivot)
        goto numerical;
    status = prefos_local_vector_combine(source, 1.0L, &empty, 0.0L, column,
                                         &tx.step.terms);
    if (status != PREFOS_STATUS_OK) goto cleanup;
    for (i = 0; i < tx.step.terms.count; ++i)
    {
        if (!prefos_local_finite_cast(-(long double) tx.step.terms.values[i] / pivot,
                                      &tx.step.terms.values[i]))
            goto numerical;
        growth += fabs(tx.step.terms.values[i]);
    }
    if (growth > stage->settings.max_substitution_growth ||
        !prefos_local_finite_cast((long double) stage->A.rows[row].lower / pivot,
                                  &tx.step.constant))
        goto numerical;
    if (!prefos_local_charge(stage, stage->A.incidence[column].count +
                                        stage->R.incidence[column].count +
                                        stage->G.incidence[column].count))
        goto cleanup;
    status = prefos_local_column(&stage->A, column, &tx.step.row_column);
    if (status == PREFOS_STATUS_OK)
        status = prefos_local_column(&stage->R, column, &factor);
    if (status == PREFOS_STATUS_OK)
        status = prefos_local_column(&stage->G, column, &tx.step.affine_column);
    if (status != PREFOS_STATUS_OK) goto cleanup;
    if (tx.step.row_column.count + factor.count + tx.step.affine_column.count >
        stage->settings.max_column_degree)
        goto budget;
    for (i = 0; i < stage->Q.rows[column].coefficients.count; ++i)
    {
        int target = stage->Q.rows[column].coefficients.indices[i];
        if (target == column) continue;
        status = prefos_local_vector_set(&support, target, 1.0);
        if (status != PREFOS_STATUS_OK) goto cleanup;
    }
    for (i = 0; i < tx.step.terms.count; ++i)
    {
        status = prefos_local_vector_set(&support, tx.step.terms.indices[i], 1.0);
        if (status != PREFOS_STATUS_OK) goto cleanup;
    }
    if (support.count &&
        support.count > stage->settings.max_candidate_nonzeros / support.count)
        goto budget;
    cost = support.count * support.count + source->count;
    for (i = 0; i < support.count; ++i)
        cost += stage->Q.rows[support.indices[i]].coefficients.count;
    for (i = 0; i < tx.step.row_column.count; ++i)
        cost += stage->A.rows[tx.step.row_column.indices[i]].coefficients.count +
                tx.step.terms.count;
    for (i = 0; i < factor.count; ++i)
        cost += stage->R.rows[factor.indices[i]].coefficients.count +
                tx.step.terms.count;
    for (i = 0; i < tx.step.affine_column.count; ++i)
        cost += stage->G.rows[tx.step.affine_column.indices[i]].coefficients.count +
                tx.step.terms.count;
    if (cost > stage->settings.max_candidate_nonzeros) goto budget;
    if (!prefos_local_charge(stage, cost)) goto cleanup;
    status = record_gradient(stage, &tx, &factor);
    if (status != PREFOS_STATUS_OK) goto cleanup;
    status = substitute_rows(stage, &tx, &stage->A, &tx.step.row_column,
                             LOCAL_LINEAR_ROW);
    if (status == PREFOS_STATUS_OK)
        status = substitute_rows(stage, &tx, &stage->R, &factor, LOCAL_FACTOR_ROW);
    if (status == PREFOS_STATUS_OK)
        status = substitute_rows(stage, &tx, &stage->G, &tx.step.affine_column,
                                 LOCAL_AFFINE_CONE_ROW);
    if (status == PREFOS_STATUS_OK)
        status = transform_objective(stage, &tx, &support);
    if (status != PREFOS_STATUS_OK) goto cleanup;
    status = prefos_local_transaction_add(&tx, &stage->A, row, &empty, 0.0, 0.0, 0);
    if (status != PREFOS_STATUS_OK) goto cleanup;
    if (isfinite(stage->input->box_lower[box]) ||
        isfinite(stage->input->box_upper[box]))
    {
        PreFOSLocalVector bounds = {0};
        double lower, upper;
        if (stage->A.count >= INT_MAX) goto budget;
        if (!shifted_bound(stage->input->box_lower[box], 1.0, tx.step.constant,
                           &lower) ||
            !shifted_bound(stage->input->box_upper[box], 1.0, tx.step.constant,
                           &upper))
            goto numerical;
        status = prefos_local_vector_copy(&tx.step.terms, &bounds);
        if (status != PREFOS_STATUS_OK) goto cleanup;
        tx.step.bound_row = (int) stage->A.count;
        status = prefos_local_transaction_add(&tx, &stage->A, tx.step.bound_row,
                                              &bounds, lower, upper, 1);
        prefos_local_vector_free(&bounds);
        if (status != PREFOS_STATUS_OK) goto cleanup;
    }
    tx.log_nonzeros = tx.step.terms.count + tx.step.gradient.count +
                      tx.step.row_column.count + tx.step.affine_column.count;
    status = prefos_local_commit(stage, &tx, accepted);
    goto cleanup;
budget:
    ++stage->stats.budget_rejections;
    goto cleanup;
numerical:
    status = PREFOS_STATUS_NUMERICAL_ERROR;
cleanup:
    if (status == PREFOS_STATUS_NUMERICAL_ERROR)
    {
        ++stage->stats.numerical_rejections;
        status = PREFOS_STATUS_OK;
    }
    prefos_local_vector_free(&factor);
    prefos_local_vector_free(&support);
    prefos_local_transaction_free(&tx);
    return status;
}
