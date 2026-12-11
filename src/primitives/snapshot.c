/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "snapshot.h"
#include "core/workspace.h"
#include "tape.h"

#include <stdlib.h>

/* The kinds of change that alter the entries of a row. */
#define PF_ROW_ENTRIES                                                              \
    (PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_COEFS) | PF_CHANGE(PF_ROW_REMOVED))

struct PfSnapshotCache
{
    int32_t subscriber; /* to the PF_ROW_ENTRIES of the workspace's changes */
    int32_t *of_row;    /* per row: its current snapshot, or -1 */
    int64_t rows;       /* rows that of_row covers */
    PfIntVec changed_rows, changed_cols; /* what pf_changes_take hands over */
};

void pf_snapshot_cache_free(struct PfSnapshotCache *cache)
{
    if (!cache) return;
    free(cache->of_row);
    pf_int_free(&cache->changed_rows);
    pf_int_free(&cache->changed_cols);
    free(cache);
}

/* Covers the first `rows` rows, the new ones without a snapshot; at least doubles,
 * so that rows generated one at a time cost amortized constant time. */
static bool cover(struct PfSnapshotCache *cache, int64_t rows)
{
    if (rows <= cache->rows) return true;
    if (rows < 2 * cache->rows) rows = 2 * cache->rows;
    int32_t *of_row = realloc(cache->of_row, (size_t) rows * sizeof(int32_t));
    if (!of_row) return false;
    for (int64_t i = cache->rows; i < rows; ++i) of_row[i] = -1;
    cache->of_row = of_row;
    cache->rows = rows;
    return true;
}

/* The cache starts empty and subscribes: every later change of a row's entries
 * reaches it. */
static struct PfSnapshotCache *open_cache(PfWorkspace *ws)
{
    struct PfSnapshotCache *cache = calloc(1, sizeof(*cache));
    if (cache && cover(cache, ws->m))
    {
        cache->subscriber = pf_changes_subscribe(&ws->changes, PF_ROW_ENTRIES);
        if (cache->subscriber >= 0) return cache;
    }
    pf_snapshot_cache_free(cache);
    return NULL;
}

int32_t pf_snapshot_row(PfWorkspace *ws, int32_t i)
{
    PfTape *tape = ws->tape;
    if (!tape->cache) tape->cache = open_cache(ws);
    struct PfSnapshotCache *cache = tape->cache;
    if (!cache || !cover(cache, ws->m))
    {
        tape->failed = true;
        return -1;
    }
    pf_changes_take(&ws->changes, cache->subscriber, &cache->changed_rows,
                    &cache->changed_cols);
    for (int64_t k = 0; k < cache->changed_rows.count; ++k)
        cache->of_row[cache->changed_rows.data[k]] = -1;
    if (cache->of_row[i] < 0)
        cache->of_row[i] =
            pf_tape_snapshot(tape, pf_ws_row_len(ws, i), pf_matrix_cols(&ws->A, i),
                             pf_matrix_vals(&ws->A, i));
    return cache->of_row[i];
}
