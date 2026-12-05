/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "PREFOS_LocalInternal.h"

int prefos_local_finite_cast(long double value, double *result)
{
    if (!isfinite(value) || fabsl(value) > DBL_MAX) return 0;
    *result = (double) value;
    return isfinite(*result) && (value == 0.0L || *result != 0.0);
}

void prefos_local_vector_free(PreFOSLocalVector *v)
{
    free(v->indices);
    free(v->values);
    memset(v, 0, sizeof(*v));
}

static PreFOSStatus allocate_vector(PreFOSLocalVector *v, size_t count)
{
    memset(v, 0, sizeof(*v));
    if (count > INT_MAX) return PREFOS_STATUS_OUT_OF_MEMORY;
    if (!count) return PREFOS_STATUS_OK;
    v->indices = (int *) prefos_internal_alloc_array(count, sizeof(int));
    v->values = (double *) prefos_internal_alloc_array(count, sizeof(double));
    if (!v->indices || !v->values)
    {
        prefos_local_vector_free(v);
        return PREFOS_STATUS_OUT_OF_MEMORY;
    }
    return PREFOS_STATUS_OK;
}

PreFOSStatus prefos_local_vector_copy(const PreFOSLocalVector *source,
                                      PreFOSLocalVector *target)
{
    PreFOSStatus status = allocate_vector(target, source->count);
    if (status != PREFOS_STATUS_OK) return status;
    if (source->count)
    {
        memcpy(target->indices, source->indices, source->count * sizeof(int));
        memcpy(target->values, source->values, source->count * sizeof(double));
    }
    target->count = source->count;
    return PREFOS_STATUS_OK;
}

double prefos_local_vector_get(const PreFOSLocalVector *v, int column)
{
    size_t first = 0, last = v->count;
    while (first < last)
    {
        size_t middle = first + (last - first) / 2;
        if (v->indices[middle] < column)
            first = middle + 1;
        else
            last = middle;
    }
    return first < v->count && v->indices[first] == column ? v->values[first] : 0.0;
}

PreFOSStatus prefos_local_vector_combine(const PreFOSLocalVector *a, long double sa,
                                         const PreFOSLocalVector *b, long double sb,
                                         int skip, PreFOSLocalVector *result)
{
    size_t i = 0, j = 0;
    PreFOSStatus status;
    if (a->count > (size_t) INT_MAX - b->count) return PREFOS_STATUS_OUT_OF_MEMORY;
    status = allocate_vector(result, a->count + b->count);
    if (status != PREFOS_STATUS_OK) return status;
    while (i < a->count || j < b->count)
    {
        int column;
        long double value = 0.0L, magnitude = 0.0L;
        double rounded;
        if (j == b->count || (i < a->count && a->indices[i] < b->indices[j]))
            column = a->indices[i];
        else
            column = b->indices[j];
        if (i < a->count && a->indices[i] == column)
        {
            const long double term = sa * a->values[i++];
            value += term;
            magnitude += fabsl(term);
        }
        if (j < b->count && b->indices[j] == column)
        {
            const long double term = sb * b->values[j++];
            value += term;
            magnitude += fabsl(term);
        }
        if (column == skip) continue;
        if (!prefos_local_finite_cast(value, &rounded))
        {
            prefos_local_vector_free(result);
            return PREFOS_STATUS_NUMERICAL_ERROR;
        }
        /* A sum that cancels to the rounding level of its terms is an exact zero whose
         * residue would otherwise survive as a meaningless coefficient (and pivot). */
        if (rounded != 0.0 && fabsl(value) > PREFOS_LOCAL_CANCELLATION * magnitude)
        {
            result->indices[result->count] = column;
            result->values[result->count++] = rounded;
        }
    }
    return PREFOS_STATUS_OK;
}

PreFOSStatus prefos_local_vector_set(PreFOSLocalVector *v, int column, double value)
{
    PreFOSLocalVector unit = {1, &column, &value}, replacement = {0};
    PreFOSLocalVector without = {0}, empty = {0};
    PreFOSStatus status =
        prefos_local_vector_combine(v, 1.0L, &empty, 0.0L, column, &without);
    if (status == PREFOS_STATUS_OK)
        status = prefos_local_vector_combine(&without, 1.0L, &unit, 1.0L, -1,
                                             &replacement);
    prefos_local_vector_free(&without);
    if (status != PREFOS_STATUS_OK) return status;
    prefos_local_vector_free(v);
    *v = replacement;
    return PREFOS_STATUS_OK;
}

PreFOSStatus prefos_local_vector_assign(PreFOSLocalVector *v, int index,
                                        double value)
{
    size_t i, at = 0;
    PreFOSLocalVector replacement = {0};
    PreFOSStatus status;
    while (at < v->count && v->indices[at] < index) ++at;
    if (at < v->count && v->indices[at] == index)
    {
        v->values[at] = value;
        return PREFOS_STATUS_OK;
    }
    status = allocate_vector(&replacement, v->count + 1);
    if (status != PREFOS_STATUS_OK) return status;
    for (i = 0; i < at; ++i)
    {
        replacement.indices[i] = v->indices[i];
        replacement.values[i] = v->values[i];
    }
    replacement.indices[at] = index;
    replacement.values[at] = value;
    for (i = at; i < v->count; ++i)
    {
        replacement.indices[i + 1] = v->indices[i];
        replacement.values[i + 1] = v->values[i];
    }
    replacement.count = v->count + 1;
    prefos_local_vector_free(v);
    *v = replacement;
    return PREFOS_STATUS_OK;
}

static PreFOSStatus append_index(PreFOSLocalIndexList *list, int index)
{
    size_t i;
    for (i = 0; i < list->count; ++i)
        if (list->indices[i] == index) return PREFOS_STATUS_OK;
    if (list->count == list->capacity)
    {
        size_t capacity = list->capacity ? list->capacity * 2 : 4;
        int *indices;
        if (capacity > INT_MAX) return PREFOS_STATUS_OUT_OF_MEMORY;
        indices = (int *) realloc(list->indices, capacity * sizeof(int));
        if (!indices) return PREFOS_STATUS_OUT_OF_MEMORY;
        list->indices = indices;
        list->capacity = capacity;
    }
    list->indices[list->count++] = index;
    return PREFOS_STATUS_OK;
}

PreFOSStatus prefos_local_matrix_prepare(PreFOSLocalMatrix *matrix, int row,
                                         const PreFOSLocalVector *replacement)
{
    size_t i, required;
    if (row < 0) return PREFOS_STATUS_INVALID_ARGUMENT;
    required = (size_t) row + 1;
    if (required > matrix->capacity)
    {
        size_t capacity = matrix->capacity ? matrix->capacity * 2 : 16;
        PreFOSLocalRow *rows;
        if (capacity < required) capacity = required;
        if (capacity > INT_MAX) return PREFOS_STATUS_OUT_OF_MEMORY;
        rows = (PreFOSLocalRow *) realloc(matrix->rows, capacity * sizeof(*rows));
        if (!rows) return PREFOS_STATUS_OUT_OF_MEMORY;
        memset(rows + matrix->capacity, 0,
               (capacity - matrix->capacity) * sizeof(*rows));
        matrix->rows = rows;
        matrix->capacity = capacity;
    }
    for (i = 0; i < replacement->count; ++i)
    {
        int column = replacement->indices[i];
        PreFOSStatus status;
        if (column < 0 || (size_t) column >= matrix->columns)
            return PREFOS_STATUS_INVALID_ARGUMENT;
        status = append_index(&matrix->incidence[column], row);
        if (status != PREFOS_STATUS_OK) return status;
    }
    return PREFOS_STATUS_OK;
}

void prefos_local_matrix_replace(PreFOSLocalMatrix *matrix, int row,
                                 PreFOSLocalRow *replacement)
{
    prefos_local_vector_free(&matrix->rows[row].coefficients);
    matrix->rows[row] = *replacement;
    memset(replacement, 0, sizeof(*replacement));
    if ((size_t) row >= matrix->count) matrix->count = (size_t) row + 1;
}

typedef struct
{
    int column;
    double value;
} LocalEntry;

static int compare_entries(const void *a, const void *b)
{
    int x = ((const LocalEntry *) a)->column;
    int y = ((const LocalEntry *) b)->column;
    return (x > y) - (x < y);
}

PreFOSStatus prefos_local_matrix_init(PreFOSLocalMatrix *matrix,
                                      const PreFOSCsrMatrix *source)
{
    size_t row, i, largest = 0;
    LocalEntry *scratch;
    memset(matrix, 0, sizeof(*matrix));
    matrix->columns = source->cols;
    matrix->count = matrix->capacity = source->rows;
    matrix->rows = (PreFOSLocalRow *) calloc(source->rows, sizeof(*matrix->rows));
    matrix->incidence =
        (PreFOSLocalIndexList *) calloc(source->cols, sizeof(*matrix->incidence));
    if ((source->rows && !matrix->rows) || (source->cols && !matrix->incidence))
    {
        matrix->count = 0;
        return PREFOS_STATUS_OUT_OF_MEMORY;
    }
    for (row = 0; row < source->rows; ++row)
    {
        size_t count = source->row_pointers
                           ? (size_t) (source->row_pointers[row + 1] -
                                       source->row_pointers[row])
                           : 0;
        if (count > largest) largest = count;
    }
    scratch = (LocalEntry *) prefos_internal_alloc_array(largest, sizeof(*scratch));
    if (largest && !scratch) return PREFOS_STATUS_OUT_OF_MEMORY;
    for (row = 0; row < source->rows; ++row)
    {
        PreFOSLocalVector *v = &matrix->rows[row].coefficients;
        int start = source->row_pointers ? source->row_pointers[row] : 0;
        size_t count = source->row_pointers
                           ? (size_t) (source->row_pointers[row + 1] - start)
                           : 0;
        PreFOSStatus status = allocate_vector(v, count);
        if (status != PREFOS_STATUS_OK)
        {
            free(scratch);
            return status;
        }
        for (i = 0; i < count; ++i)
            scratch[i] = (LocalEntry){source->column_indices[(size_t) start + i],
                                      source->values[(size_t) start + i]};
        if (count > 1) qsort(scratch, count, sizeof(*scratch), compare_entries);
        for (i = 0; i < count;)
        {
            int column = scratch[i].column;
            long double sum = 0.0L;
            double value;
            do
            {
                sum += scratch[i++].value;
            } while (i < count && scratch[i].column == column);
            if (!prefos_local_finite_cast(sum, &value))
            {
                free(scratch);
                return PREFOS_STATUS_NUMERICAL_ERROR;
            }
            if (value == 0.0) continue;
            v->indices[v->count] = column;
            v->values[v->count++] = value;
            ++matrix->incidence[column].capacity;
        }
        matrix->rows[row].active = 1;
    }
    free(scratch);
    /* Build the initial incidence in linear time, even for dense columns. */
    for (i = 0; i < matrix->columns; ++i)
    {
        PreFOSLocalIndexList *list = &matrix->incidence[i];
        list->indices =
            (int *) prefos_internal_alloc_array(list->capacity, sizeof(int));
        if (list->capacity && !list->indices) return PREFOS_STATUS_OUT_OF_MEMORY;
    }
    for (row = 0; row < matrix->count; ++row)
        for (i = 0; i < matrix->rows[row].coefficients.count; ++i)
        {
            PreFOSLocalIndexList *list =
                &matrix->incidence[matrix->rows[row].coefficients.indices[i]];
            list->indices[list->count++] = (int) row;
        }
    return PREFOS_STATUS_OK;
}

void prefos_local_matrix_free(PreFOSLocalMatrix *matrix)
{
    size_t i;
    for (i = 0; i < matrix->count; ++i)
        prefos_local_vector_free(&matrix->rows[i].coefficients);
    if (matrix->incidence)
        for (i = 0; i < matrix->columns; ++i) free(matrix->incidence[i].indices);
    free(matrix->rows);
    free(matrix->incidence);
    memset(matrix, 0, sizeof(*matrix));
}

static int compare_ints(const void *a, const void *b)
{
    int x = *(const int *) a, y = *(const int *) b;
    return (x > y) - (x < y);
}

PreFOSStatus prefos_local_column(const PreFOSLocalMatrix *matrix, int column,
                                 PreFOSLocalVector *result)
{
    const PreFOSLocalIndexList *list = &matrix->incidence[column];
    size_t i;
    PreFOSStatus status = allocate_vector(result, list->count);
    if (status != PREFOS_STATUS_OK) return status;
    for (i = 0; i < list->count; ++i)
    {
        int row = list->indices[i];
        if ((size_t) row < matrix->count && matrix->rows[row].active &&
            prefos_local_vector_get(&matrix->rows[row].coefficients, column) != 0.0)
            result->indices[result->count++] = row;
    }
    if (result->count > 1)
        qsort(result->indices, result->count, sizeof(int), compare_ints);
    for (i = 0; i < result->count; ++i)
        result->values[i] = prefos_local_vector_get(
            &matrix->rows[result->indices[i]].coefficients, column);
    return PREFOS_STATUS_OK;
}

PreFOSStatus prefos_local_matrix_emit(const PreFOSLocalMatrix *matrix,
                                      const int *column_map, size_t columns,
                                      int upper_only, PreFOSCsrMatrix *output,
                                      int **row_map)
{
    size_t row, kept = 0, nnz = 0, position, write = 0;
    int *mapping = NULL;
    memset(output, 0, sizeof(*output));
    for (row = 0; row < matrix->count; ++row)
    {
        if (!matrix->rows[row].active) continue;
        for (position = 0; position < matrix->rows[row].coefficients.count;
             ++position)
        {
            int col = matrix->rows[row].coefficients.indices[position];
            if (column_map[col] < 0) return PREFOS_STATUS_NUMERICAL_ERROR;
            if (!upper_only || col >= (int) row) ++nnz;
        }
        ++kept;
    }
    if (nnz > INT_MAX || kept > INT_MAX) return PREFOS_STATUS_OUT_OF_MEMORY;
    output->row_pointers = (int *) calloc(kept + 1, sizeof(int));
    output->column_indices = (int *) prefos_internal_alloc_array(nnz, sizeof(int));
    output->values = (double *) prefos_internal_alloc_array(nnz, sizeof(double));
    if (row_map) mapping = (int *) prefos_internal_alloc_array(kept, sizeof(int));
    if (!output->row_pointers ||
        (nnz && (!output->column_indices || !output->values)) ||
        (row_map && kept && !mapping))
    {
        prefos_internal_free_csr(output);
        free(mapping);
        return PREFOS_STATUS_OUT_OF_MEMORY;
    }
    output->rows = kept;
    output->cols = columns;
    output->nnz = nnz;
    kept = 0;
    for (row = 0; row < matrix->count; ++row)
    {
        const PreFOSLocalVector *v = &matrix->rows[row].coefficients;
        if (!matrix->rows[row].active) continue;
        if (mapping) mapping[kept] = (int) row;
        output->row_pointers[kept++] = (int) write;
        for (position = 0; position < v->count; ++position)
        {
            if (upper_only && v->indices[position] < (int) row) continue;
            output->column_indices[write] = column_map[v->indices[position]];
            output->values[write++] = v->values[position];
        }
    }
    output->row_pointers[kept] = (int) write;
    if (row_map) *row_map = mapping;
    return PREFOS_STATUS_OK;
}

void prefos_local_step_free(PreFOSLocalStep *step)
{
    size_t i;
    prefos_local_vector_free(&step->terms);
    prefos_local_vector_free(&step->row_column);
    prefos_local_vector_free(&step->affine_column);
    prefos_local_vector_free(&step->gradient);
    for (i = 0; i < step->n_sides; ++i)
        prefos_local_vector_free(&step->sides[i].coefficients);
    free(step->sides);
    free(step->pairs);
    memset(step, 0, sizeof(*step));
}

void prefos_local_transaction_free(PreFOSLocalTransaction *tx)
{
    size_t i;
    for (i = 0; i < tx->count; ++i)
        prefos_local_vector_free(&tx->changes[i].replacement.coefficients);
    free(tx->changes);
    prefos_local_step_free(&tx->step);
    prefos_local_vector_free(&tx->objective_changes);
    prefos_local_vector_free(&tx->factor_offset_changes);
    prefos_local_vector_free(&tx->affine_offset_changes);
    memset(tx, 0, sizeof(*tx));
}

PreFOSStatus prefos_local_transaction_add(PreFOSLocalTransaction *tx,
                                          PreFOSLocalMatrix *matrix, int row,
                                          PreFOSLocalVector *replacement,
                                          double lower, double upper, int active)
{
    PreFOSLocalChange *change;
    if (tx->count == tx->capacity)
    {
        size_t capacity = tx->capacity ? tx->capacity * 2 : 8;
        PreFOSLocalChange *changes;
        if (capacity > INT_MAX) return PREFOS_STATUS_OUT_OF_MEMORY;
        changes =
            (PreFOSLocalChange *) realloc(tx->changes, capacity * sizeof(*changes));
        if (!changes) return PREFOS_STATUS_OUT_OF_MEMORY;
        tx->changes = changes;
        tx->capacity = capacity;
    }
    change = &tx->changes[tx->count++];
    change->matrix = matrix;
    change->row = row;
    change->replacement = (PreFOSLocalRow){*replacement, lower, upper, active};
    memset(replacement, 0, sizeof(*replacement));
    return PREFOS_STATUS_OK;
}

int prefos_local_charge(PreFOSLocalStage *stage, size_t work)
{
    if (work > stage->settings.max_work - stage->stats.work)
    {
        stage->stats.work = stage->settings.max_work;
        ++stage->stats.budget_rejections;
        return 0;
    }
    stage->stats.work += work;
    return 1;
}

PreFOSStatus prefos_local_commit(PreFOSLocalStage *stage, PreFOSLocalTransaction *tx,
                                 int *accepted)
{
    size_t i, before = 0, after = 0;
    PreFOSStatus status;
    *accepted = 0;
    for (i = 0; i < tx->count; ++i)
    {
        PreFOSLocalChange *change = &tx->changes[i];
        if ((size_t) change->row < change->matrix->count)
            before += change->matrix->rows[change->row].coefficients.count;
        after += change->replacement.coefficients.count;
    }
    tx->fill = after > before ? after - before : 0;
    if (before > stage->settings.max_candidate_nonzeros ||
        after > stage->settings.max_candidate_nonzeros ||
        tx->fill > stage->settings.max_fill - stage->stats.added_nonzeros ||
        tx->log_nonzeros >
            stage->settings.max_log_nonzeros - stage->stats.log_nonzeros)
    {
        ++stage->stats.budget_rejections;
        return PREFOS_STATUS_OK;
    }
    if (stage->n_steps == stage->step_capacity)
    {
        size_t capacity = stage->step_capacity ? stage->step_capacity * 2 : 16;
        PreFOSLocalStep *steps;
        if (capacity > INT_MAX) return PREFOS_STATUS_OUT_OF_MEMORY;
        steps = (PreFOSLocalStep *) realloc(stage->steps, capacity * sizeof(*steps));
        if (!steps) return PREFOS_STATUS_OUT_OF_MEMORY;
        stage->steps = steps;
        stage->step_capacity = capacity;
    }
    /* Reserve every allocation first. Only incidence caches may change here. */
    for (i = 0; i < tx->count; ++i)
    {
        status =
            prefos_local_matrix_prepare(tx->changes[i].matrix, tx->changes[i].row,
                                        &tx->changes[i].replacement.coefficients);
        if (status != PREFOS_STATUS_OK) return status;
    }
    for (i = 0; i < tx->count; ++i)
        prefos_local_matrix_replace(tx->changes[i].matrix, tx->changes[i].row,
                                    &tx->changes[i].replacement);
    for (i = 0; i < tx->objective_changes.count; ++i)
        stage->c[tx->objective_changes.indices[i]] = tx->objective_changes.values[i];
    for (i = 0; i < tx->factor_offset_changes.count; ++i)
        stage->factor_offset[tx->factor_offset_changes.indices[i]] =
            tx->factor_offset_changes.values[i];
    for (i = 0; i < tx->affine_offset_changes.count; ++i)
        stage->affine_offset[tx->affine_offset_changes.indices[i]] =
            tx->affine_offset_changes.values[i];
    stage->objective_offset = tx->objective_offset;
    stage->active[tx->step.column] = 0;
    stage->c[tx->step.column] = 0.0;
    if (tx->step.type == PREFOS_LOCAL_AFFINE)
        ++stage->stats.affine_eliminations;
    else
        ++stage->stats.projected_variables;
    stage->stats.generated_rows +=
        tx->step.n_pairs + (tx->step.bound_row >= 0 ? 1 : 0);
    stage->stats.added_nonzeros += tx->fill;
    stage->stats.log_nonzeros += tx->log_nonzeros;
    stage->steps[stage->n_steps++] = tx->step;
    memset(&tx->step, 0, sizeof(tx->step));
    *accepted = 1;
    return PREFOS_STATUS_OK;
}
