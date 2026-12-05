/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "changes.h"

#include <string.h>

void pf_changes_emit(PfChanges *log, PfChangeKind kind, int32_t id)
{
    if (log->count == log->capacity)
    {
        const int64_t capacity = log->capacity ? 2 * log->capacity : 1024;
        uint8_t *kinds = realloc(log->kind, (size_t) capacity * sizeof(uint8_t));
        if (kinds) log->kind = kinds;
        int32_t *ids = realloc(log->id, (size_t) capacity * sizeof(int32_t));
        if (ids) log->id = ids;
        if (!kinds || !ids)
        {
            log->failed = true;
            return;
        }
        log->capacity = capacity;
    }
    log->kind[log->count] = (uint8_t) kind;
    log->id[log->count++] = id;
}

PfStatus pf_changes_collect(const PfChanges *log, int64_t since, uint32_t mask,
                            PfIntVec *rows, PfIntVec *cols, uint8_t *row_seen,
                            uint8_t *col_seen)
{
    const int64_t first = since > log->base ? since - log->base : 0;
    const int64_t rows_before = rows->count, cols_before = cols->count;
    PfStatus status = PF_OK;
    for (int64_t k = first; k < log->count && status == PF_OK; ++k)
    {
        if (!(mask & PF_CHANGE(log->kind[k]))) continue;
        const int32_t id = log->id[k];
        const bool is_row = log->kind[k] < PF_FIRST_COL_CHANGE;
        uint8_t *seen = is_row ? row_seen : col_seen;
        if (seen[id]) continue;
        status = pf_int_push(is_row ? rows : cols, id);
        seen[id] = status == PF_OK; /* only pushed ids are reset below */
    }
    for (int64_t k = rows_before; k < rows->count; ++k) row_seen[rows->data[k]] = 0;
    for (int64_t k = cols_before; k < cols->count; ++k) col_seen[cols->data[k]] = 0;
    return status;
}

void pf_changes_truncate(PfChanges *log, int64_t before)
{
    const int64_t drop = before - log->base;
    if (drop <= 0) return;
    const int64_t keep = drop < log->count ? log->count - drop : 0;
    const int64_t from = log->count - keep;
    memmove(log->kind, log->kind + from, (size_t) keep * sizeof(uint8_t));
    memmove(log->id, log->id + from, (size_t) keep * sizeof(int32_t));
    log->count = keep;
    log->base += from;
}

void pf_changes_free(PfChanges *log)
{
    free(log->kind);
    free(log->id);
    memset(log, 0, sizeof(*log));
}
