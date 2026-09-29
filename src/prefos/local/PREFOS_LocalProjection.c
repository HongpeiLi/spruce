/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "PREFOS_LocalInternal.h"

static PreFOSStatus append_side(PreFOSLocalStep *step, int row, double sign,
                                double rhs, const PreFOSLocalVector *coefficients)
{
    PreFOSLocalSide *side = &step->sides[step->n_sides++];
    PreFOSLocalVector empty = {0};
    side->row = row;
    side->sign = sign;
    side->rhs = rhs;
    return prefos_local_vector_combine(coefficients, sign, &empty, 0.0L, -1,
                                       &side->coefficients);
}

PreFOSStatus prefos_local_try_projection(PreFOSLocalStage *stage, int column,
                                         int *accepted)
{
    PreFOSLocalTransaction tx = {0};
    PreFOSLocalVector rows = {0}, other = {0}, empty = {0};
    PreFOSStatus status = PREFOS_STATUS_OK;
    size_t i, j, positive = 0, negative = 0, cost = 0, pairs;
    int box = stage->box_position[column];
    *accepted = 0;
    tx.step.type = PREFOS_LOCAL_PROJECT;
    tx.step.column = column;
    tx.step.source_row = tx.step.bound_row = -1;
    tx.objective_offset = stage->objective_offset;
    if (!stage->active[column] || box < 0 || stage->c[column] != 0.0 ||
        stage->Q.rows[column].coefficients.count)
        return PREFOS_STATUS_OK;
    if (!prefos_local_charge(stage, stage->A.incidence[column].count +
                                        stage->R.incidence[column].count +
                                        stage->G.incidence[column].count))
        goto cleanup;
    status = prefos_local_column(&stage->R, column, &other);
    if (status != PREFOS_STATUS_OK || other.count) goto cleanup;
    prefos_local_vector_free(&other);
    status = prefos_local_column(&stage->G, column, &other);
    if (status != PREFOS_STATUS_OK || other.count) goto cleanup;
    status = prefos_local_column(&stage->A, column, &rows);
    if (status != PREFOS_STATUS_OK) goto cleanup;
    if (rows.count > stage->settings.max_column_degree) goto budget;
    tx.step.sides =
        (PreFOSLocalSide *) calloc(2 * rows.count + 2, sizeof(*tx.step.sides));
    if (!tx.step.sides)
    {
        status = PREFOS_STATUS_OUT_OF_MEMORY;
        goto cleanup;
    }
    for (i = 0; i < rows.count; ++i)
    {
        int row = rows.indices[i];
        const PreFOSLocalRow *r = &stage->A.rows[row];
        if (!prefos_local_charge(stage, 2 * r->coefficients.count)) goto cleanup;
        cost += r->coefficients.count;
        if (cost > stage->settings.max_candidate_nonzeros) goto budget;
        if (isfinite(r->lower))
            status = append_side(&tx.step, row, 1.0, r->lower, &r->coefficients);
        if (status == PREFOS_STATUS_OK && isfinite(r->upper))
            status = append_side(&tx.step, row, -1.0, -r->upper, &r->coefficients);
        if (status != PREFOS_STATUS_OK) goto cleanup;
    }
    {
        double one = 1.0;
        PreFOSLocalVector bound = {1, &column, &one};
        if (isfinite(stage->input->box_lower[box]))
            status =
                append_side(&tx.step, -1, 1.0, stage->input->box_lower[box], &bound);
        if (status == PREFOS_STATUS_OK && isfinite(stage->input->box_upper[box]))
            status = append_side(&tx.step, -1, -1.0, -stage->input->box_upper[box],
                                 &bound);
        if (status != PREFOS_STATUS_OK) goto cleanup;
    }
    if (tx.step.n_sides > stage->settings.max_column_degree) goto budget;
    for (i = 0; i < tx.step.n_sides; ++i)
    {
        const PreFOSLocalVector *v = &tx.step.sides[i].coefficients;
        double pivot = prefos_local_vector_get(v, column), largest = 0.0;
        for (j = 0; j < v->count; ++j) largest = fmax(largest, fabs(v->values[j]));
        if ((long double) fabs(pivot) <
            (long double) largest * stage->settings.min_relative_pivot)
        {
            status = PREFOS_STATUS_NUMERICAL_ERROR;
            goto cleanup;
        }
        if (pivot > 0.0)
            ++positive;
        else
            ++negative;
        tx.log_nonzeros += v->count;
    }
    if (positive && negative > stage->settings.max_generated_rows / positive)
        goto budget;
    pairs = positive * negative;
    if (pairs > stage->settings.max_generated_rows ||
        (pairs > rows.count &&
         pairs - rows.count > stage->settings.max_row_growth) ||
        pairs > (size_t) INT_MAX - stage->A.count)
        goto budget;
    tx.step.pairs = (PreFOSLocalPair *) prefos_internal_alloc_array(
        pairs, sizeof(*tx.step.pairs));
    if (pairs && !tx.step.pairs)
    {
        status = PREFOS_STATUS_OUT_OF_MEMORY;
        goto cleanup;
    }
    for (i = 0; i < tx.step.n_sides; ++i)
    {
        const PreFOSLocalSide *p = &tx.step.sides[i];
        double ap = prefos_local_vector_get(&p->coefficients, column);
        if (ap <= 0.0) continue;
        for (j = 0; j < tx.step.n_sides; ++j)
        {
            const PreFOSLocalSide *n = &tx.step.sides[j];
            double an = prefos_local_vector_get(&n->coefficients, column);
            double wp, wn, rhs;
            long double scale;
            PreFOSLocalVector result = {0};
            PreFOSLocalPair *pair;
            if (an >= 0.0) continue;
            if (!prefos_local_charge(stage,
                                     p->coefficients.count + n->coefficients.count))
                goto cleanup;
            cost += p->coefficients.count + n->coefficients.count;
            if (cost > stage->settings.max_candidate_nonzeros) goto budget;
            /* Bounded weights avoid overflow from dividing by a small pivot. */
            scale = fmax(fabs(ap), fabs(an));
            if (!prefos_local_finite_cast(-(long double) an / scale, &wp) ||
                !prefos_local_finite_cast((long double) ap / scale, &wn) ||
                !prefos_local_finite_cast(
                    (long double) wp * p->rhs + (long double) wn * n->rhs, &rhs))
            {
                status = PREFOS_STATUS_NUMERICAL_ERROR;
                goto cleanup;
            }
            status = prefos_local_vector_combine(
                &p->coefficients, wp, &n->coefficients, wn, column, &result);
            if (status != PREFOS_STATUS_OK) goto cleanup;
            pair = &tx.step.pairs[tx.step.n_pairs++];
            *pair = (PreFOSLocalPair){(int) (stage->A.count + tx.step.n_pairs - 1),
                                      i, j, wp, wn};
            status = prefos_local_transaction_add(&tx, &stage->A, pair->row, &result,
                                                  rhs, INFINITY, 1);
            prefos_local_vector_free(&result);
            if (status != PREFOS_STATUS_OK) goto cleanup;
        }
    }
    for (i = 0; i < rows.count; ++i)
    {
        status = prefos_local_transaction_add(&tx, &stage->A, rows.indices[i],
                                              &empty, 0.0, 0.0, 0);
        if (status != PREFOS_STATUS_OK) goto cleanup;
    }
    status =
        prefos_local_transaction_add(&tx, &stage->Q, column, &empty, 0.0, 0.0, 0);
    if (status == PREFOS_STATUS_OK)
        status = prefos_local_commit(stage, &tx, accepted);
    goto cleanup;
budget:
    ++stage->stats.budget_rejections;
cleanup:
    if (status == PREFOS_STATUS_NUMERICAL_ERROR)
    {
        ++stage->stats.numerical_rejections;
        status = PREFOS_STATUS_OK;
    }
    prefos_local_vector_free(&rows);
    prefos_local_vector_free(&other);
    prefos_local_transaction_free(&tx);
    return status;
}
