/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../core/PREFOS_Timer.h"
#include "PREFOS_LocalInternal.h"

/* Expand triangular input once; all update formulas then use symmetric rows. */
static PreFOSStatus initialize_quadratic(PreFOSLocalStage *stage)
{
    const PreFOSCsrMatrix *source = &stage->input->Q;
    PreFOSCsrMatrix full = {0};
    PreFOSStatus status;
    size_t row, k, nnz = 0, n = stage->input->n;
    int *cursor = NULL;
    full.rows = full.cols = n;
    full.row_pointers = (int *) calloc(n + 1, sizeof(int));
    if (!full.row_pointers) return PREFOS_STATUS_OUT_OF_MEMORY;
    for (row = 0; row < source->rows; ++row)
        for (k = source->row_pointers ? (size_t) source->row_pointers[row] : 0;
             source->row_pointers && k < (size_t) source->row_pointers[row + 1]; ++k)
        {
            int col = source->column_indices[k];
            ++full.row_pointers[row + 1];
            ++nnz;
            if (stage->input->q_storage != PREFOS_Q_FULL && col != (int) row)
            {
                ++full.row_pointers[col + 1];
                ++nnz;
            }
        }
    if (nnz > INT_MAX)
    {
        status = PREFOS_STATUS_OUT_OF_MEMORY;
        goto cleanup;
    }
    for (row = 0; row < n; ++row)
        full.row_pointers[row + 1] += full.row_pointers[row];
    full.nnz = nnz;
    full.values = (double *) prefos_internal_alloc_array(nnz, sizeof(double));
    full.column_indices = (int *) prefos_internal_alloc_array(nnz, sizeof(int));
    cursor = (int *) prefos_internal_alloc_array(n, sizeof(int));
    if ((nnz && (!full.values || !full.column_indices)) || (n && !cursor))
    {
        status = PREFOS_STATUS_OUT_OF_MEMORY;
        goto cleanup;
    }
    if (n) memcpy(cursor, full.row_pointers, n * sizeof(int));
    for (row = 0; row < source->rows; ++row)
        for (k = source->row_pointers ? (size_t) source->row_pointers[row] : 0;
             source->row_pointers && k < (size_t) source->row_pointers[row + 1]; ++k)
        {
            int col = source->column_indices[k], at = cursor[row]++;
            full.column_indices[at] = col;
            full.values[at] = source->values[k];
            if (stage->input->q_storage != PREFOS_Q_FULL && col != (int) row)
            {
                at = cursor[col]++;
                full.column_indices[at] = (int) row;
                full.values[at] = source->values[k];
            }
        }
    status = prefos_local_matrix_init(&stage->Q, &full);
cleanup:
    free(cursor);
    prefos_internal_free_csr(&full);
    return status;
}

static PreFOSStatus initialize_stage(PreFOSLocalStage *stage)
{
    const PreFOSProblemData *input = stage->input;
    PreFOSStatus status;
    size_t i;
    stage->c = (double *) prefos_internal_alloc_array(input->n, sizeof(double));
    stage->active = (unsigned char *) calloc(input->n, 1);
    stage->box_position = (int *) prefos_internal_alloc_array(input->n, sizeof(int));
    stage->factor_offset = (double *) calloc(input->R.rows, sizeof(double));
    stage->affine_offset = (double *) prefos_internal_alloc_array(
        input->affine_cone_matrix.rows, sizeof(double));
    if ((input->n && (!stage->c || !stage->active || !stage->box_position)) ||
        (input->R.rows && !stage->factor_offset) ||
        (input->affine_cone_matrix.rows && !stage->affine_offset))
        return PREFOS_STATUS_OUT_OF_MEMORY;
    for (i = 0; i < input->n; ++i)
    {
        stage->c[i] = input->c[i];
        stage->active[i] = 1;
        stage->box_position[i] = -1;
    }
    for (i = 0; i < input->n_box; ++i)
        stage->box_position[input->box_indices[i]] = (int) i;
    for (i = 0; i < input->affine_cone_matrix.rows; ++i)
        stage->affine_offset[i] = input->affine_cone_offset[i];
    stage->objective_offset = input->objective_offset;
    status = prefos_local_matrix_init(&stage->A, &input->A);
    if (status == PREFOS_STATUS_OK) status = initialize_quadratic(stage);
    if (status == PREFOS_STATUS_OK)
        status = prefos_local_matrix_init(&stage->R, &input->R);
    if (status == PREFOS_STATUS_OK)
        status = prefos_local_matrix_init(&stage->G, &input->affine_cone_matrix);
    if (status != PREFOS_STATUS_OK) return status;
    for (i = 0; i < input->A.rows; ++i)
    {
        stage->A.rows[i].lower = input->constraint_lower[i];
        stage->A.rows[i].upper = input->constraint_upper[i];
    }
    return PREFOS_STATUS_OK;
}

typedef struct
{
    int row, column;
    size_t cost;
    double magnitude;
} LocalCandidate;

static int compare_candidates(const void *a, const void *b)
{
    const LocalCandidate *x = (const LocalCandidate *) a,
                         *y = (const LocalCandidate *) b;
    if (x->cost != y->cost) return x->cost < y->cost ? -1 : 1;
    if (x->magnitude != y->magnitude) return x->magnitude > y->magnitude ? -1 : 1;
    if (x->row != y->row) return x->row < y->row ? -1 : 1;
    return (x->column > y->column) - (x->column < y->column);
}

static PreFOSStatus append_candidate(LocalCandidate **items, size_t *count,
                                     size_t *capacity, LocalCandidate candidate)
{
    if (*count == *capacity)
    {
        size_t cap = *capacity ? *capacity * 2 : 64;
        LocalCandidate *next;
        if (cap > INT_MAX) return PREFOS_STATUS_OUT_OF_MEMORY;
        next = (LocalCandidate *) realloc(*items, cap * sizeof(*next));
        if (!next) return PREFOS_STATUS_OUT_OF_MEMORY;
        *items = next;
        *capacity = cap;
    }
    (*items)[(*count)++] = candidate;
    return PREFOS_STATUS_OK;
}

static PreFOSStatus projection_candidates(PreFOSLocalStage *stage,
                                          LocalCandidate **items, size_t *count,
                                          size_t *capacity)
{
    size_t column, i;
    *count = 0;
    for (column = 0; column < stage->input->n; ++column)
    {
        const PreFOSLocalIndexList *list = &stage->A.incidence[column];
        size_t positive = 0, negative = 0, cost;
        int box = stage->box_position[column];
        PreFOSStatus status;
        if (!prefos_local_charge(stage, 1)) break;
        if (!stage->active[column] || box < 0 || stage->c[column] != 0.0 ||
            stage->Q.rows[column].coefficients.count)
            continue;
        if (!prefos_local_charge(stage, list->count)) break;
        positive += isfinite(stage->input->box_lower[box]) ? 1U : 0U;
        negative += isfinite(stage->input->box_upper[box]) ? 1U : 0U;
        for (i = 0; i < list->count; ++i)
        {
            const PreFOSLocalRow *row = &stage->A.rows[list->indices[i]];
            double coefficient;
            if (!row->active) continue;
            coefficient = prefos_local_vector_get(&row->coefficients, (int) column);
            if (coefficient == 0.0) continue;
            if (isfinite(row->lower))
            {
                if (coefficient > 0.0)
                    ++positive;
                else
                    ++negative;
            }
            if (isfinite(row->upper))
            {
                if (coefficient > 0.0)
                    ++negative;
                else
                    ++positive;
            }
        }
        cost = positive && negative > SIZE_MAX / positive ? SIZE_MAX
                                                          : positive * negative;
        status = append_candidate(
            items, count, capacity,
            (LocalCandidate){-1, (int) column, cost, -(double) list->count});
        if (status != PREFOS_STATUS_OK) return status;
    }
    if (*count > 1) qsort(*items, *count, sizeof(**items), compare_candidates);
    return PREFOS_STATUS_OK;
}

/* One sparse discovery pass per round; stop if the entire round makes no change.
 * The work budget also bounds retries of candidates rejected by fill/numerics.
 */
static PreFOSStatus eliminate(PreFOSLocalStage *stage)
{
    size_t before, i, row, count, capacity = 0;
    LocalCandidate *candidates = NULL;
    PreFOSStatus status = PREFOS_STATUS_OK;
    do
    {
        before = stage->n_steps;
        count = 0;
        for (row = 0; row < stage->A.count; ++row)
        {
            const PreFOSLocalRow *r = &stage->A.rows[row];
            if (!prefos_local_charge(stage, 1 + r->coefficients.count)) goto cleanup;
            if (!stage->settings.affine_elimination || !r->active ||
                !isfinite(r->lower) || r->lower != r->upper ||
                r->coefficients.count > stage->settings.max_row_terms + 1)
                continue;
            for (i = 0; i < r->coefficients.count; ++i)
            {
                int col = r->coefficients.indices[i];
                size_t degree;
                if (stage->box_position[col] < 0) continue;
                degree = stage->A.incidence[col].count +
                         stage->R.incidence[col].count +
                         stage->G.incidence[col].count +
                         stage->Q.rows[col].coefficients.count;
                status = append_candidate(
                    &candidates, &count, &capacity,
                    (LocalCandidate){(int) row, col, degree * r->coefficients.count,
                                     fabs(r->coefficients.values[i])});
                if (status != PREFOS_STATUS_OK) goto cleanup;
            }
        }
        if (count > 1)
            qsort(candidates, count, sizeof(*candidates), compare_candidates);
        for (i = 0; i < count; ++i)
        {
            int accepted;
            if (stage->n_steps >= stage->settings.max_eliminations ||
                !prefos_local_charge(stage, 1))
                goto cleanup;
            status = prefos_local_try_affine(stage, candidates[i].row,
                                             candidates[i].column, &accepted);
            if (status != PREFOS_STATUS_OK) goto cleanup;
        }
        if (stage->settings.auxiliary_projection)
        {
            status = projection_candidates(stage, &candidates, &count, &capacity);
            if (status != PREFOS_STATUS_OK) goto cleanup;
            for (i = 0; i < count; ++i)
            {
                int accepted;
                if (stage->n_steps >= stage->settings.max_eliminations ||
                    !prefos_local_charge(stage, 1))
                    goto cleanup;
                status = prefos_local_try_projection(stage, candidates[i].column,
                                                     &accepted);
                if (status != PREFOS_STATUS_OK) goto cleanup;
            }
        }
    } while (stage->n_steps > before &&
             stage->n_steps < stage->settings.max_eliminations);
cleanup:
    free(candidates);
    return status;
}

static PreFOSStatus emit_stage(PreFOSLocalStage *stage)
{
    const PreFOSProblemData *input = stage->input;
    PreFOSProblemData *out = &stage->output;
    int *map = NULL;
    size_t i, j, at = 0;
    long double offset = stage->objective_offset;
    PreFOSStatus status = PREFOS_STATUS_OK;
#define LOCAL_ALLOC(member, count, type)                                            \
    do                                                                              \
    {                                                                               \
        (member) = (type *) prefos_internal_alloc_array((count), sizeof(type));     \
        if ((count) && !(member))                                                   \
        {                                                                           \
            status = PREFOS_STATUS_OUT_OF_MEMORY;                                   \
            goto cleanup;                                                           \
        }                                                                           \
    } while (0)
#define LOCAL_TRY(call)                                                             \
    do                                                                              \
    {                                                                               \
        status = (call);                                                            \
        if (status != PREFOS_STATUS_OK) goto cleanup;                               \
    } while (0)
    LOCAL_ALLOC(map, input->n, int);
    for (i = 0; i < input->n; ++i) map[i] = stage->active[i] ? (int) out->n++ : -1;
    LOCAL_ALLOC(stage->output_columns, out->n, int);
    LOCAL_ALLOC(out->c, out->n, double);
    for (i = 0; i < input->n; ++i)
        if (map[i] >= 0)
        {
            stage->output_columns[map[i]] = (int) i;
            out->c[map[i]] = stage->c[i];
        }
    LOCAL_TRY(prefos_local_matrix_emit(&stage->A, map, out->n, 0, &out->A,
                                       &stage->output_rows));
    LOCAL_TRY(prefos_local_matrix_emit(&stage->Q, map, out->n, 1, &out->Q, NULL));
    LOCAL_TRY(prefos_local_matrix_emit(&stage->R, map, out->n, 0, &out->R, NULL));
    LOCAL_TRY(prefos_local_matrix_emit(&stage->G, map, out->n, 0,
                                       &out->affine_cone_matrix, NULL));
    out->q_storage = PREFOS_Q_UPPER_TRIANGULAR;
    LOCAL_ALLOC(out->constraint_lower, out->A.rows, double);
    LOCAL_ALLOC(out->constraint_upper, out->A.rows, double);
    for (i = 0; i < out->A.rows; ++i)
    {
        out->constraint_lower[i] = stage->A.rows[stage->output_rows[i]].lower;
        out->constraint_upper[i] = stage->A.rows[stage->output_rows[i]].upper;
    }
    LOCAL_ALLOC(out->D, input->R.rows, double);
    for (i = 0; i < input->R.rows; ++i)
    {
        long double weighted = (long double) input->D[i] * stage->factor_offset[i];
        out->D[i] = input->D[i];
        offset += 0.5L * weighted * stage->factor_offset[i];
        for (j = 0; j < stage->R.rows[i].coefficients.count; ++j)
        {
            const PreFOSLocalVector *v = &stage->R.rows[i].coefficients;
            int col = map[v->indices[j]];
            if (!prefos_local_finite_cast((long double) out->c[col] +
                                              weighted * v->values[j],
                                          &out->c[col]))
            {
                status = PREFOS_STATUS_NUMERICAL_ERROR;
                goto cleanup;
            }
        }
    }
    if (!prefos_local_finite_cast(offset, &out->objective_offset))
    {
        status = PREFOS_STATUS_NUMERICAL_ERROR;
        goto cleanup;
    }
    for (i = 0; i < input->n_box; ++i)
        if (map[input->box_indices[i]] >= 0) ++out->n_box;
    LOCAL_ALLOC(out->box_indices, out->n_box, int);
    LOCAL_ALLOC(out->box_lower, out->n_box, double);
    LOCAL_ALLOC(out->box_upper, out->n_box, double);
    for (i = 0; i < input->n_box; ++i)
        if (map[input->box_indices[i]] >= 0)
        {
            out->box_indices[at] = map[input->box_indices[i]];
            out->box_lower[at] = input->box_lower[i];
            out->box_upper[at++] = input->box_upper[i];
        }
    out->cones = (PreFOSConeBlock *) calloc(input->n_cones, sizeof(*out->cones));
    if (input->n_cones && !out->cones)
    {
        status = PREFOS_STATUS_OUT_OF_MEMORY;
        goto cleanup;
    }
    out->n_cones = input->n_cones;
    for (i = 0; i < input->n_cones; ++i)
    {
        out->cones[i] = input->cones[i];
        out->cones[i].indices = NULL;
        LOCAL_ALLOC(out->cones[i].indices, out->cones[i].dimension, int);
        for (j = 0; j < out->cones[i].dimension; ++j)
            out->cones[i].indices[j] = map[input->cones[i].indices[j]];
    }
    out->n_affine_cones = input->n_affine_cones;
    LOCAL_TRY(prefos_internal_copy_vector(input->affine_cones, input->n_affine_cones,
                                          sizeof(PreFOSAffineConeBlock),
                                          (void **) &out->affine_cones));
    LOCAL_TRY(prefos_internal_copy_vector(
        stage->affine_offset, input->affine_cone_matrix.rows, sizeof(double),
        (void **) &out->affine_cone_offset));
cleanup:
    free(map);
    return status;
#undef LOCAL_TRY
#undef LOCAL_ALLOC
}

static void release_workspace(PreFOSLocalStage *stage)
{
    prefos_local_matrix_free(&stage->A);
    prefos_local_matrix_free(&stage->Q);
    prefos_local_matrix_free(&stage->R);
    prefos_local_matrix_free(&stage->G);
    free(stage->c);
    free(stage->factor_offset);
    free(stage->affine_offset);
    free(stage->box_position);
    free(stage->active);
    stage->c = stage->factor_offset = stage->affine_offset = NULL;
    stage->box_position = NULL;
    stage->active = NULL;
}

/* Screening uses one byte per column, without cloning any matrix or expanding
 * Q. State 0 is a cone coordinate, 1 a box, 2 a zero-cost projection candidate.
 * It is conservative: the full stage still checks degree, fill and numerics.
 */
static void block_projection(unsigned char *columns, int column, size_t *remaining)
{
    if (columns[column] == 2)
    {
        columns[column] = 1;
        --*remaining;
    }
}

static int screen_candidates(PreFOSLocalStage *stage)
{
    const PreFOSProblemData *input = stage->input;
    const PreFOSLocalEliminationSettings *settings = &stage->settings;
    unsigned char *columns = NULL;
    size_t row, i, remaining = 0;
    int has_equality = 0, has_zero_cost = 0, found = 0;
    if (settings->affine_elimination)
        for (row = 0; row < input->A.rows; ++row)
        {
            size_t width;
            if (!prefos_local_charge(stage, 1)) return 0;
            if (!isfinite(input->constraint_lower[row]) ||
                input->constraint_lower[row] != input->constraint_upper[row])
                continue;
            width = input->A.row_pointers
                        ? (size_t) (input->A.row_pointers[row + 1] -
                                    input->A.row_pointers[row])
                        : 0;
            if (width && width <= settings->max_row_terms + 1)
            {
                has_equality = 1;
                break;
            }
        }
    if (settings->auxiliary_projection)
        for (i = 0; i < input->n_box; ++i)
        {
            if (!prefos_local_charge(stage, 1)) return 0;
            if (input->c[input->box_indices[i]] == 0.0)
            {
                has_zero_cost = 1;
                break;
            }
        }
    if (!has_equality && !has_zero_cost) return 0;
    if (!prefos_local_charge(stage, input->n + input->n_box)) return 0;
    columns = (unsigned char *) calloc(input->n, 1);
    /* Screening is an optional optimization; allocation failure keeps the
     * original model on the native path without attempting a larger workspace. */
    if (!columns) return 0;
    for (i = 0; i < input->n_box; ++i)
    {
        int column = input->box_indices[i];
        columns[column] = has_zero_cost && input->c[column] == 0.0 ? 2 : 1;
        if (columns[column] == 2) ++remaining;
    }
    if (has_equality)
        for (row = 0; row < input->A.rows; ++row)
        {
            int start, end, k;
            double largest = 0.0;
            long double sum = 0.0L;
            if (!prefos_local_charge(stage, 1)) goto cleanup;
            if (!isfinite(input->constraint_lower[row]) ||
                input->constraint_lower[row] != input->constraint_upper[row])
                continue;
            start = input->A.row_pointers ? input->A.row_pointers[row] : 0;
            end = input->A.row_pointers ? input->A.row_pointers[row + 1] : 0;
            if (end == start || (size_t) (end - start) > settings->max_row_terms + 1)
                continue;
            if (!prefos_local_charge(stage, 2 * (size_t) (end - start)))
                goto cleanup;
            for (k = start; k < end; ++k)
            {
                double magnitude = fabs(input->A.values[k]);
                largest = fmax(largest, magnitude);
                sum += magnitude;
            }
            for (k = start; k < end; ++k)
            {
                double magnitude = fabs(input->A.values[k]);
                if (columns[input->A.column_indices[k]] && magnitude > 0.0 &&
                    (long double) magnitude >=
                        (long double) largest * settings->min_relative_pivot &&
                    sum - magnitude <=
                        (long double) magnitude * settings->max_substitution_growth)
                {
                    found = 1;
                    goto cleanup;
                }
            }
        }
    /* Both triangles can affect a Q variable, irrespective of storage mode. */
    for (row = 0; row < input->Q.rows && remaining; ++row)
    {
        int start = input->Q.row_pointers ? input->Q.row_pointers[row] : 0;
        int end = input->Q.row_pointers ? input->Q.row_pointers[row + 1] : 0, k;
        if (!prefos_local_charge(stage, 1 + (size_t) (end - start))) goto cleanup;
        for (k = start; k < end && remaining; ++k)
            if (input->Q.values[k] != 0.0)
            {
                block_projection(columns, (int) row, &remaining);
                block_projection(columns, input->Q.column_indices[k], &remaining);
            }
    }
    {
        const PreFOSCsrMatrix *matrices[] = {&input->R, &input->affine_cone_matrix};
        size_t matrix;
        for (matrix = 0; matrix < 2 && remaining; ++matrix)
            for (i = 0; i < matrices[matrix]->nnz && remaining; ++i)
            {
                if (!prefos_local_charge(stage, 1)) goto cleanup;
                if (matrices[matrix]->values[i] != 0.0)
                    block_projection(columns, matrices[matrix]->column_indices[i],
                                     &remaining);
            }
    }
    found = remaining > 0;
cleanup:
    free(columns);
    return found;
}

PreFOSStatus prefos_local_stage_build(const PreFOSProblemData *input,
                                      const PreFOSLocalEliminationSettings *settings,
                                      PreFOSLocalStage **result)
{
    PreFOSLocalStage *stage;
    PreFOSStatus status;
    PreFOSTimestamp start, stop;
    *result = NULL;
    stage = (PreFOSLocalStage *) calloc(1, sizeof(*stage));
    if (!stage) return PREFOS_STATUS_OUT_OF_MEMORY;
    *result = stage;
    stage->input = input;
    stage->settings = *settings;
    prefos_internal_timer_now(&start);
    if ((!settings->affine_elimination && !settings->auxiliary_projection) ||
        !settings->max_eliminations || !settings->max_work || !input->n_box)
        return PREFOS_STATUS_OK;
    status = PREFOS_STATUS_OK;
    if (!screen_candidates(stage)) goto finish;
    status = initialize_stage(stage);
    if (status == PREFOS_STATUS_OK) status = eliminate(stage);
    if (status == PREFOS_STATUS_OK && stage->n_steps) status = emit_stage(stage);
    stage->recovery_rows = stage->A.count;
    stage->output_n = stage->output.n;
    stage->output_m = stage->output.A.rows;
    stage->output_g = stage->output.affine_cone_matrix.rows;
    if (status == PREFOS_STATUS_OK) release_workspace(stage);
finish:
    prefos_internal_timer_now(&stop);
    stage->stats.milliseconds =
        prefos_internal_timer_elapsed_milliseconds(&start, &stop);
    return status;
}

void prefos_local_stage_free(PreFOSLocalStage *stage)
{
    size_t i;
    if (!stage) return;
    release_workspace(stage);
    for (i = 0; i < stage->n_steps; ++i) prefos_local_step_free(&stage->steps[i]);
    free(stage->steps);
    prefos_internal_free_problem_data(&stage->output);
    free(stage->output_columns);
    free(stage->output_rows);
    free(stage);
}
