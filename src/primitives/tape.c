/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tape.h"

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

static bool reserve_entries(PfTape *tape, int64_t needed)
{
    if (needed <= tape->entry_capacity) return true;
    const int64_t capacity = grown(tape->entry_capacity, needed, 1024);
    int32_t *idx = realloc(tape->idx, (size_t) capacity * sizeof(int32_t));
    if (idx) tape->idx = idx;
    double *val = realloc(tape->val, (size_t) capacity * sizeof(double));
    if (val) tape->val = val;
    if (!idx || !val) return false;
    tape->entry_capacity = capacity;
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
    if (!reserve_entries(tape, tape->size + 1))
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

void pf_tape_free(PfTape *tape)
{
    free(tape->kind);
    free(tape->start);
    free(tape->idx);
    free(tape->val);
    memset(tape, 0, sizeof(*tape));
}
