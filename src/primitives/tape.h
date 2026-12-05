/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The tape (design §7): the ordered records of the primitives, laid out as in PSLP.
 * Record r owns the entries start[r] .. start[r + 1] of two parallel arrays, idx and
 * val; only the primitive that writes a kind of record knows its layout. */

#ifndef PF_TAPE_H
#define PF_TAPE_H

#include <stdbool.h>
#include <stdint.h>

typedef enum
{
    PF_REC_FIX = 0,
    PF_REC_FIX_AT_INFINITY,
    PF_REC_BOUND,
    PF_REC_SIDE,
    PF_REC_DROP_ROW,
    PF_REC_SUBSTITUTE,
    PF_REC_MERGE,
    PF_REC_ADD_ROWS,
    PF_REC_RESTRICT_CONE,
    PF_REC_SPLIT_CONE,
    PF_RECORD_KINDS
} PfRecordKind;

typedef struct PfTape
{
    uint8_t *kind;  /* [count] */
    int64_t *start; /* [count + 1] */
    int32_t *idx;   /* [size] */
    double *val;    /* [size] */
    int64_t count, kind_capacity;
    int64_t size, entry_capacity;
    bool open, failed;
} PfTape;

typedef struct
{
    PfRecordKind kind;
    const int32_t *idx;
    const double *val;
    int64_t len;
} PfRecord;

void pf_tape_begin(PfTape *tape, PfRecordKind kind);
void pf_tape_push(PfTape *tape, int32_t idx, double val);
void pf_tape_end(PfTape *tape);

static inline PfRecord pf_tape_record(const PfTape *tape, int64_t r)
{
    const int64_t first = tape->start[r];
    PfRecord record = {(PfRecordKind) tape->kind[r], tape->idx + first,
                       tape->val + first, tape->start[r + 1] - first};
    return record;
}

void pf_tape_free(PfTape *tape);

#endif
