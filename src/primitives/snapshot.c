/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "snapshot.h"
#include "core/workspace.h"
#include "tape.h"

#include <stdlib.h>

/* The kinds of change that alter the entries of a row, and of a row of G. */
#define PF_ROW_ENTRIES                                                              \
    (PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_COEFS) | PF_CHANGE(PF_ROW_REMOVED))
#define PF_AFFINE_ENTRIES (PF_CHANGE(PF_AFFINE_COEFS) | PF_CHANGE(PF_AFFINE_REMOVED))

/* The current snapshots of one sort of rows, rows of A or rows of G, and the
 * subscription that tells which of them changed, made on the first snapshot of the
 * sort. */
typedef struct
{
    int32_t subscriber; /* -1 before the first snapshot of the sort */
    int32_t *of_row;    /* per row: its current snapshot, or -1 */
    int64_t rows;       /* rows that of_row covers */
} Current;

struct PfSnapshotCache
{
    Current a, g;
    PfIntVec changed_rows, changed_cols; /* what pf_changes_take hands over */
    PfIntVec changed_cones, changed_affine;
};

void pf_snapshot_cache_free(struct PfSnapshotCache *cache)
{
    if (!cache) return;
    free(cache->a.of_row);
    free(cache->g.of_row);
    pf_int_free(&cache->changed_rows);
    pf_int_free(&cache->changed_cols);
    pf_int_free(&cache->changed_cones);
    pf_int_free(&cache->changed_affine);
    free(cache);
}

/* Covers the first `rows` rows, the new ones without a snapshot; at least doubles,
 * so that rows generated one at a time cost amortized constant time. */
static bool cover(Current *current, int64_t rows)
{
    if (rows <= current->rows) return true;
    if (rows < 2 * current->rows) rows = 2 * current->rows;
    int32_t *of_row = realloc(current->of_row, (size_t) rows * sizeof(int32_t));
    if (!of_row) return false;
    for (int64_t i = current->rows; i < rows; ++i) of_row[i] = -1;
    current->of_row = of_row;
    current->rows = rows;
    return true;
}

/* The sort of rows subscribes on its first snapshot: every later change of its
 * rows' entries reaches it. */
static bool open_sort(PfWorkspace *ws, Current *current, int64_t rows,
                      uint32_t kinds)
{
    if (current->subscriber >= 0) return cover(current, rows);
    if (!cover(current, rows)) return false;
    current->subscriber = pf_changes_subscribe(&ws->changes, kinds);
    return current->subscriber >= 0;
}

static struct PfSnapshotCache *open_cache(void)
{
    struct PfSnapshotCache *cache = calloc(1, sizeof(*cache));
    if (cache) cache->a.subscriber = cache->g.subscriber = -1;
    return cache;
}

/* The snapshot of line i of M, taken now unless the current one still holds. */
static int32_t take(PfTape *tape, Current *current, const PfMatrix *M, int32_t i)
{
    if (current->of_row[i] < 0)
        current->of_row[i] = pf_tape_snapshot(
            tape, pf_matrix_len(M, i), pf_matrix_cols(M, i), pf_matrix_vals(M, i));
    return current->of_row[i];
}

int32_t pf_snapshot_row(PfWorkspace *ws, int32_t i)
{
    PfTape *tape = ws->tape;
    if (!tape->cache) tape->cache = open_cache();
    struct PfSnapshotCache *cache = tape->cache;
    if (!cache || !open_sort(ws, &cache->a, ws->m, PF_ROW_ENTRIES))
    {
        tape->failed = true;
        return -1;
    }
    pf_changes_take(&ws->changes, cache->a.subscriber, &cache->changed_rows,
                    &cache->changed_cols);
    for (int64_t k = 0; k < cache->changed_rows.count; ++k)
        cache->a.of_row[cache->changed_rows.data[k]] = -1;
    return take(tape, &cache->a, &ws->A, i);
}

int32_t pf_snapshot_affine_row(PfWorkspace *ws, int32_t r)
{
    PfTape *tape = ws->tape;
    if (!tape->cache) tape->cache = open_cache();
    struct PfSnapshotCache *cache = tape->cache;
    if (!cache || !open_sort(ws, &cache->g, ws->G.rows, PF_AFFINE_ENTRIES))
    {
        tape->failed = true;
        return -1;
    }
    pf_changes_take_conic(&ws->changes, cache->g.subscriber, &cache->changed_cones,
                          &cache->changed_affine);
    for (int64_t k = 0; k < cache->changed_affine.count; ++k)
        cache->g.of_row[cache->changed_affine.data[k]] = -1;
    return take(tape, &cache->g, &ws->G, r);
}
