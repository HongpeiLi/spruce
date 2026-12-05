/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../PREFOS_Internal.h"
#include "PREFOS_Timer.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Relative size below which an updated coefficient is rounding residue. */
#define DEPENDENT_CANCELLATION (64.0 * DBL_EPSILON)

PreFOSDependentRowSettings prefos_default_dependent_row_settings(void)
{
    PreFOSDependentRowSettings settings;
    settings.relative_tolerance = 1e-9;
    settings.rhs_tolerance = 1e-9;
    settings.pivot_threshold = 0.1;
    settings.max_work = (size_t) 2000000000u;
    settings.max_basis_nonzeros = 50000000u;
    return settings;
}

PreFOSStatus
prefos_set_dependent_row_settings(PreFOSPresolver *presolver,
                                  const PreFOSDependentRowSettings *settings)
{
    if (!presolver || presolver->local_config_locked)
        return PREFOS_STATUS_INVALID_ARGUMENT;
    if (settings &&
        (!isfinite(settings->relative_tolerance) ||
         settings->relative_tolerance < 0.0 || !isfinite(settings->rhs_tolerance) ||
         settings->rhs_tolerance < 0.0 || !isfinite(settings->pivot_threshold) ||
         settings->pivot_threshold <= 0.0 || settings->pivot_threshold > 1.0))
        return PREFOS_STATUS_INVALID_ARGUMENT;
    presolver->dependent_rows_enabled = settings != NULL;
    if (settings) presolver->dependent_row_settings = *settings;
    return PREFOS_STATUS_OK;
}

const PreFOSDependentRowStats *
prefos_get_dependent_row_stats(const PreFOSPresolver *presolver)
{
    return presolver ? &presolver->dependent_row_stats : NULL;
}

const int *prefos_get_dependent_row_kept_rows(const PreFOSPresolver *presolver,
                                              size_t *count)
{
    if (count) *count = 0;
    if (!presolver || !presolver->has_run) return NULL;
    if (!presolver->dependent_rows_active)
    {
        if (count) *count = presolver->reduced.A.rows;
        return NULL;
    }
    if (count) *count = presolver->dependent_reduced.A.rows;
    return presolver->dependent_kept_rows;
}

void prefos_internal_clear_dependent_rows(PreFOSPresolver *presolver)
{
    if (!presolver) return;
    if (presolver->dependent_rows_active)
    {
        free(presolver->dependent_reduced.A.values);
        free(presolver->dependent_reduced.A.column_indices);
        free(presolver->dependent_reduced.A.row_pointers);
        free(presolver->dependent_reduced.constraint_lower);
        free(presolver->dependent_reduced.constraint_upper);
    }
    free(presolver->dependent_kept_rows);
    memset(&presolver->dependent_reduced, 0, sizeof(presolver->dependent_reduced));
    presolver->dependent_kept_rows = NULL;
    presolver->dependent_rows_active = 0;
}

PreFOSStatus prefos_internal_expand_dependent_duals(const PreFOSPresolver *presolver,
                                                    const double **reduced_y,
                                                    double **storage)
{
    size_t k, kept;
    double *full;
    *storage = NULL;
    if (!presolver || !presolver->has_run || !presolver->dependent_rows_active ||
        !*reduced_y)
        return PREFOS_STATUS_OK;
    kept = presolver->dependent_reduced.A.rows;
    full = (double *) calloc(
        presolver->reduced.A.rows ? presolver->reduced.A.rows : 1, sizeof(double));
    if (!full) return PREFOS_STATUS_OUT_OF_MEMORY;
    for (k = 0; k < kept; ++k)
        full[presolver->dependent_kept_rows[k]] = (*reduced_y)[k];
    *reduced_y = full;
    *storage = full;
    return PREFOS_STATUS_OK;
}

/* Binary min-heap of elimination-row indices. */
typedef struct
{
    int *data;
    size_t count;
} IndexHeap;

static void heap_push(IndexHeap *heap, int value)
{
    size_t i = heap->count++;
    while (i > 0)
    {
        size_t parent = (i - 1) / 2;
        if (heap->data[parent] <= value) break;
        heap->data[i] = heap->data[parent];
        i = parent;
    }
    heap->data[i] = value;
}

static int heap_pop(IndexHeap *heap)
{
    int top = heap->data[0], last = heap->data[--heap->count];
    size_t i = 0, n = heap->count;
    for (;;)
    {
        size_t child = 2 * i + 1;
        if (child >= n) break;
        if (child + 1 < n && heap->data[child + 1] < heap->data[child]) ++child;
        if (last <= heap->data[child]) break;
        heap->data[i] = heap->data[child];
        i = child;
    }
    if (n) heap->data[i] = last;
    return top;
}

typedef struct
{
    size_t count, capacity;
    int *columns;
    double *values;
} Basis;

static int basis_reserve(Basis *basis, size_t extra)
{
    size_t capacity;
    int *columns;
    double *values;
    if (basis->count + extra <= basis->capacity) return 1;
    capacity = basis->capacity ? basis->capacity : 4096;
    while (capacity < basis->count + extra) capacity *= 2;
    columns = (int *) realloc(basis->columns, capacity * sizeof(int));
    if (!columns) return 0;
    basis->columns = columns;
    values = (double *) realloc(basis->values, capacity * sizeof(double));
    if (!values) return 0;
    basis->values = values;
    basis->capacity = capacity;
    return 1;
}

static PreFOSStatus compact_rows(PreFOSPresolver *presolver,
                                 const unsigned char *removed, size_t n_removed)
{
    const PreFOSPresolvedProblem *reduced = &presolver->reduced;
    PreFOSPresolvedProblem *target = &presolver->dependent_reduced;
    size_t m = reduced->A.rows, kept = m - n_removed, i, k = 0, nnz = 0;
    int *pointers, *columns, *rows;
    double *values, *lower, *upper;

    for (i = 0; i < m; ++i)
        if (!removed[i])
            nnz += (size_t) (reduced->A.row_pointers[i + 1] -
                             reduced->A.row_pointers[i]);
    pointers = (int *) malloc((kept + 1) * sizeof(int));
    columns = (int *) malloc((nnz ? nnz : 1) * sizeof(int));
    values = (double *) malloc((nnz ? nnz : 1) * sizeof(double));
    lower = (double *) malloc((kept ? kept : 1) * sizeof(double));
    upper = (double *) malloc((kept ? kept : 1) * sizeof(double));
    rows = (int *) malloc((kept ? kept : 1) * sizeof(int));
    if (!pointers || !columns || !values || !lower || !upper || !rows)
    {
        free(pointers), free(columns), free(values), free(lower), free(upper),
            free(rows);
        return PREFOS_STATUS_OUT_OF_MEMORY;
    }
    pointers[0] = 0;
    nnz = 0;
    for (i = 0; i < m; ++i)
    {
        int start = reduced->A.row_pointers[i], end = reduced->A.row_pointers[i + 1];
        if (removed[i]) continue;
        memcpy(columns + nnz, reduced->A.column_indices + start,
               (size_t) (end - start) * sizeof(int));
        memcpy(values + nnz, reduced->A.values + start,
               (size_t) (end - start) * sizeof(double));
        nnz += (size_t) (end - start);
        lower[k] = reduced->constraint_lower[i];
        upper[k] = reduced->constraint_upper[i];
        rows[k] = (int) i;
        pointers[++k] = (int) nnz;
    }
    *target = *reduced;
    target->A.rows = kept;
    target->A.nnz = nnz;
    target->A.row_pointers = pointers;
    target->A.column_indices = columns;
    target->A.values = values;
    target->constraint_lower = lower;
    target->constraint_upper = upper;
    presolver->dependent_kept_rows = rows;
    presolver->dependent_rows_active = 1;
    presolver->stats.rows_reduced = kept;
    presolver->stats.nnz_A_reduced = nnz;
    return PREFOS_STATUS_OK;
}

PreFOSStatus prefos_internal_remove_dependent_rows(PreFOSPresolver *presolver)
{
    const PreFOSPresolvedProblem *reduced = &presolver->reduced;
    const PreFOSDependentRowSettings *settings = &presolver->dependent_row_settings;
    PreFOSDependentRowStats *stats = &presolver->dependent_row_stats;
    const int *pointers = reduced->A.row_pointers,
              *indices = reduced->A.column_indices;
    size_t m = reduced->A.rows, n = reduced->n, n_rows = 0, r, t, n_basis = 0;
    int *order = NULL, *pivot_of_column = NULL, *column_count = NULL,
        *touched = NULL;
    int *basis_pivot = NULL;
    size_t *basis_start = NULL;
    double *basis_rhs = NULL, *work = NULL, *magnitude = NULL;
    unsigned char *is_touched = NULL, *in_heap = NULL, *removed = NULL;
    IndexHeap heap = {NULL, 0};
    Basis basis = {0, 0, NULL, NULL};
    PreFOSTimestamp start, stop;
    PreFOSStatus status = PREFOS_STATUS_OUT_OF_MEMORY;
    int stopped = 0;

    prefos_internal_timer_now(&start);
    prefos_internal_clear_dependent_rows(presolver);
    memset(stats, 0, sizeof(*stats));
    if (m == 0 || n == 0) return PREFOS_STATUS_OK;
    if (n > INT_MAX || m > INT_MAX) return PREFOS_STATUS_OK;

    order = (int *) malloc(m * sizeof(int));
    removed = (unsigned char *) calloc(m, 1);
    pivot_of_column = (int *) malloc(n * sizeof(int));
    column_count = (int *) calloc(n, sizeof(int));
    touched = (int *) malloc(n * sizeof(int));
    is_touched = (unsigned char *) calloc(n, 1);
    in_heap = (unsigned char *) calloc(n, 1);
    work = (double *) calloc(n, sizeof(double));
    magnitude = (double *) calloc(n, sizeof(double));
    basis_pivot = (int *) malloc(m * sizeof(int));
    basis_start = (size_t *) malloc((m + 1) * sizeof(size_t));
    basis_rhs = (double *) malloc(m * sizeof(double));
    heap.data = (int *) malloc(m * sizeof(int));
    if (!order || !removed || !pivot_of_column || !column_count || !touched ||
        !is_touched || !in_heap || !work || !magnitude || !basis_pivot ||
        !basis_start || !basis_rhs || !heap.data)
        goto done;

    for (r = 0; r < m; ++r)
    {
        double lo = reduced->constraint_lower[r], hi = reduced->constraint_upper[r];
        if (lo != hi || !isfinite(lo) || pointers[r + 1] == pointers[r]) continue;
        order[n_rows++] = (int) r;
        for (t = (size_t) pointers[r]; t < (size_t) pointers[r + 1]; ++t)
            ++column_count[indices[t]];
    }
    stats->equality_rows = n_rows;
    for (t = 0; t < n; ++t) pivot_of_column[t] = -1;
    /* Rows are processed in model order, so a later row of a dependent set
     * is removed. Ordering short rows first was tried: on SOS models it keeps
     * nearly dependent short rows and the removed rows then need weights in
     * the hundreds, which amplifies the solver's residual in postsolve. */
    basis_start[0] = 0;

    for (r = 0; r < n_rows && !stopped; ++r)
    {
        int row = order[r];
        size_t n_touched = 0, k;
        double row_max = 0.0, remainder = 0.0, rhs = reduced->constraint_lower[row];
        double rhs_magnitude = fabs(rhs);

        for (t = (size_t) pointers[row]; t < (size_t) pointers[row + 1]; ++t)
        {
            int j = indices[t];
            double value = reduced->A.values[t];
            work[j] = value;
            magnitude[j] = fabs(value);
            is_touched[j] = 1;
            touched[n_touched++] = j;
            if (fabs(value) > row_max) row_max = fabs(value);
            if (pivot_of_column[j] >= 0)
            {
                in_heap[j] = 1;
                heap_push(&heap, pivot_of_column[j]);
            }
        }
        stats->work += n_touched;
        /* Elimination rows are stored in echelon order: row b is zero in the
         * pivot columns of rows before b, so pivots are eliminated in order. */
        while (heap.count)
        {
            int b = heap_pop(&heap), pivot = basis_pivot[b];
            double factor = work[pivot];
            in_heap[pivot] = 0;
            if (fabs(factor) <= DEPENDENT_CANCELLATION * magnitude[pivot])
            {
                work[pivot] = 0.0;
                continue;
            }
            stats->work += basis_start[b + 1] - basis_start[b];
            for (k = basis_start[b]; k < basis_start[b + 1]; ++k)
            {
                int j = basis.columns[k];
                double term = factor * basis.values[k];
                if (j == pivot) continue;
                if (!is_touched[j])
                {
                    is_touched[j] = 1;
                    touched[n_touched++] = j;
                }
                work[j] -= term;
                magnitude[j] += fabs(term);
                if (pivot_of_column[j] >= 0 && !in_heap[j])
                {
                    in_heap[j] = 1;
                    heap_push(&heap, pivot_of_column[j]);
                }
            }
            work[pivot] = 0.0;
            rhs -= factor * basis_rhs[b];
            rhs_magnitude += fabs(factor * basis_rhs[b]);
        }
        for (k = 0; k < n_touched; ++k)
        {
            int j = touched[k];
            if (fabs(work[j]) <= DEPENDENT_CANCELLATION * magnitude[j])
                work[j] = 0.0;
            if (fabs(work[j]) > remainder) remainder = fabs(work[j]);
        }

        if (remainder <= settings->relative_tolerance * row_max)
        {
            if (fabs(rhs) <= settings->rhs_tolerance * fmax(1.0, rhs_magnitude))
            {
                removed[row] = 1;
                ++stats->removed_rows;
            }
            else
                ++stats->inconsistent_rows;
        }
        else
        {
            /* Threshold partial pivoting; among eligible columns, prefer
             * the one in the fewest equality rows to limit fill. */
            double threshold = settings->pivot_threshold * remainder, scale;
            int pivot = -1;
            size_t entries = 0;
            for (k = 0; k < n_touched; ++k)
            {
                int j = touched[k];
                double value = fabs(work[j]);
                if (value == 0.0) continue;
                ++entries;
                if (value < threshold) continue;
                if (pivot < 0 || column_count[j] < column_count[pivot] ||
                    (column_count[j] == column_count[pivot] &&
                     value > fabs(work[pivot])))
                    pivot = j;
            }
            if (stats->work > settings->max_work ||
                basis.count + entries > settings->max_basis_nonzeros)
            {
                stopped = 1;
                stats->unprocessed_rows = n_rows - r;
            }
            else
            {
                if (!basis_reserve(&basis, entries)) goto done;
                scale = 1.0 / work[pivot];
                for (k = 0; k < n_touched; ++k)
                {
                    int j = touched[k];
                    if (work[j] == 0.0) continue;
                    basis.columns[basis.count] = j;
                    basis.values[basis.count++] = j == pivot ? 1.0 : work[j] * scale;
                }
                basis_rhs[n_basis] = rhs * scale;
                basis_pivot[n_basis] = pivot;
                pivot_of_column[pivot] = (int) n_basis;
                basis_start[++n_basis] = basis.count;
            }
        }
        for (k = 0; k < n_touched; ++k)
        {
            int j = touched[k];
            work[j] = 0.0;
            magnitude[j] = 0.0;
            is_touched[j] = 0;
        }
        if (!stopped && stats->work > settings->max_work)
        {
            stopped = 1;
            stats->unprocessed_rows = n_rows - r - 1;
        }
    }
    stats->basis_nonzeros = basis.count;
    status = stats->removed_rows
                 ? compact_rows(presolver, removed, stats->removed_rows)
                 : PREFOS_STATUS_OK;

done:
    free(order), free(removed), free(pivot_of_column), free(column_count),
        free(touched);
    free(is_touched), free(in_heap), free(work), free(magnitude), free(basis_pivot);
    free(basis_start), free(basis_rhs), free(heap.data), free(basis.columns);
    free(basis.values);
    prefos_internal_timer_now(&stop);
    stats->milliseconds = prefos_internal_timer_elapsed_milliseconds(&start, &stop);
    return status;
}
