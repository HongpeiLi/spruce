/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The tape (design §7): the ordered records of the primitives, laid out as in PSLP,
 * and the snapshots of rows that the records share.
 *
 * Record r owns the entries start[r] .. start[r + 1] of two parallel arrays, idx and
 * val; only the primitive that writes a kind of record knows its layout. A record
 * that needs the entries of a row its primitive leaves unchanged, such as the proof
 * row of a bound, holds the number of a snapshot of the row in place of a copy.
 * Snapshot s owns the entries start[s] .. start[s + 1] of the snapshots' own idx and
 * val: the row's columns and coefficients, in the order the row held them. The
 * records that need a row while it stays unchanged share one snapshot (snapshot.h).
 * A record keeps a copy of a line its primitive removes or rewrites: no later record
 * could share it. */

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
    PF_REC_PROJECT,
    PF_RECORD_KINDS
} PfRecordKind;

typedef struct
{
    int64_t *start; /* [count + 1] */
    int32_t *idx;   /* [size] */
    double *val;    /* [size] */
    int32_t count;  /* numbered from 0, as records hold them in idx */
    int64_t start_capacity;
    int64_t size, entry_capacity;
} PfSnapshots;

struct PfSnapshotCache;

typedef struct PfTape
{
    uint8_t *kind;  /* [count] */
    int64_t *start; /* [count + 1] */
    int32_t *idx;   /* [size] */
    double *val;    /* [size] */
    int64_t count, kind_capacity;
    int64_t size, entry_capacity;
    PfSnapshots snapshots;
    /* While the workspace that writes the tape presolves: the current snapshot of
     * each row, made on first use (snapshot.c). */
    struct PfSnapshotCache *cache;
    bool open, failed;
} PfTape;

typedef struct
{
    PfRecordKind kind;
    const int32_t *idx;
    const double *val;
    int64_t len;
    const PfSnapshots *snapshots; /* those of the tape, which the record refers to */
} PfRecord;

/* The entries of a row. */
typedef struct
{
    const int32_t *idx;
    const double *val;
    int64_t len;
} PfLine;

void pf_tape_begin(PfTape *tape, PfRecordKind kind);
void pf_tape_push(PfTape *tape, int32_t idx, double val);
void pf_tape_end(PfTape *tape);

/* Appends a snapshot of the line with entries (idx[k], val[k]), k < len, and
 * returns its number; -1 when memory runs out, which fails the tape. A record may
 * be open meanwhile: snapshots have entries of their own. */
int32_t pf_tape_snapshot(PfTape *tape, int64_t len, const int32_t *idx,
                         const double *val);

static inline PfRecord pf_tape_record(const PfTape *tape, int64_t r)
{
    const int64_t first = tape->start[r];
    PfRecord record = {(PfRecordKind) tape->kind[r], tape->idx + first,
                       tape->val + first, tape->start[r + 1] - first,
                       &tape->snapshots};
    return record;
}

/* Snapshot s, which the record refers to. */
static inline PfLine pf_record_line(const PfRecord *record, int32_t s)
{
    const PfSnapshots *snapshots = record->snapshots;
    const int64_t first = snapshots->start[s];
    PfLine line = {snapshots->idx + first, snapshots->val + first,
                   snapshots->start[s + 1] - first};
    return line;
}

void pf_tape_free(PfTape *tape);

#endif
