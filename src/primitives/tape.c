/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tape.h"
#include "snapshot.h"

#include <stdlib.h>
#include <string.h>

static int64_t grown(int64_t capacity, int64_t needed, int64_t initial)
{
    int64_t next = capacity > 0 ? capacity : initial;
    while (next < needed) next *= 2;
    return next;
}

/* Room for `needed` records: kind holds one per record, start one more. */
static bool reserve_records(PfTape *tape, int64_t needed)
{
    if (needed <= tape->kind_capacity) return true;
    const int64_t capacity = grown(tape->kind_capacity, needed, 256);
    uint8_t *kind = realloc(tape->kind, (size_t) capacity * sizeof(uint8_t));
    if (kind) tape->kind = kind;
    int64_t *start = realloc(tape->start, (size_t) (capacity + 1) * sizeof(int64_t));
    if (start) tape->start = start;
    if (!kind || !start) return false;
    tape->kind_capacity = capacity;
    return true;
}

/* Room for `needed` snapshots: start holds one more. */
static bool reserve_snapshots(PfSnapshots *snapshots, int64_t needed)
{
    if (needed + 1 <= snapshots->start_capacity) return true;
    const int64_t capacity = grown(snapshots->start_capacity, needed + 1, 256);
    int64_t *start = realloc(snapshots->start, (size_t) capacity * sizeof(int64_t));
    if (!start) return false;
    snapshots->start = start;
    snapshots->start_capacity = capacity;
    return true;
}

/* Room for `needed` entries in the parallel arrays idx and val. */
static bool reserve_entries(int32_t **idx, double **val, int64_t *capacity,
                            int64_t needed)
{
    if (needed <= *capacity) return true;
    const int64_t next = grown(*capacity, needed, 1024);
    int32_t *more_idx = realloc(*idx, (size_t) next * sizeof(int32_t));
    if (more_idx) *idx = more_idx;
    double *more_val = realloc(*val, (size_t) next * sizeof(double));
    if (more_val) *val = more_val;
    if (!more_idx || !more_val) return false;
    *capacity = next;
    return true;
}

void pf_tape_begin(PfTape *tape, PfRecordKind kind)
{
    if (!reserve_records(tape, tape->count + 1))
    {
        tape->failed = true;
        return;
    }
    tape->start[tape->count] = tape->size;
    tape->kind[tape->count] = (uint8_t) kind;
    tape->open = true;
}

void pf_tape_push(PfTape *tape, int32_t idx, double val)
{
    if (!reserve_entries(&tape->idx, &tape->val, &tape->entry_capacity,
                         tape->size + 1))
    {
        tape->failed = true;
        return;
    }
    tape->idx[tape->size] = idx;
    tape->val[tape->size++] = val;
}

void pf_tape_end(PfTape *tape)
{
    if (tape->failed || !tape->open) return;
    tape->start[++tape->count] = tape->size;
    tape->open = false;
}

int32_t pf_tape_snapshot(PfTape *tape, int64_t len, const int32_t *idx,
                         const double *val)
{
    PfSnapshots *snapshots = &tape->snapshots;
    if (snapshots->count == INT32_MAX ||
        !reserve_snapshots(snapshots, (int64_t) snapshots->count + 1) ||
        !reserve_entries(&snapshots->idx, &snapshots->val,
                         &snapshots->entry_capacity, snapshots->size + len))
    {
        tape->failed = true;
        return -1;
    }
    const int64_t first = snapshots->size;
    if (len > 0)
    {
        memcpy(snapshots->idx + first, idx, (size_t) len * sizeof(int32_t));
        memcpy(snapshots->val + first, val, (size_t) len * sizeof(double));
    }
    snapshots->size = first + len;
    snapshots->start[snapshots->count] = first;
    snapshots->start[++snapshots->count] = snapshots->size;
    return snapshots->count - 1;
}

void pf_tape_free(PfTape *tape)
{
    free(tape->kind);
    free(tape->start);
    free(tape->idx);
    free(tape->val);
    free(tape->snapshots.start);
    free(tape->snapshots.idx);
    free(tape->snapshots.val);
    pf_snapshot_cache_free(tape->cache);
    memset(tape, 0, sizeof(*tape));
}
