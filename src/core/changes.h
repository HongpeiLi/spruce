/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The change stream (design §6.3): every change to the workspace is appended once.
 * Each rule keeps a cursor and, before it runs, collects the rows and columns that
 * changed in ways it cares about; the device mirror reads the same stream. */

#ifndef PF_CHANGES_H
#define PF_CHANGES_H

#include "status.h"
#include "vec.h"
#include <stdbool.h>
#include <stdint.h>

typedef enum
{
    /* rows */
    PF_ROW_SIZE = 0, /* entries added or removed */
    PF_ROW_COEFS,    /* entries added, removed or changed */
    PF_ROW_SIDES,
    PF_ROW_ACTIVITY,
    PF_ROW_REMOVED,
    /* columns */
    PF_COL_SIZE,
    PF_COL_BOUNDS,
    PF_COL_COST,
    PF_COL_LOCKS,
    PF_COL_REMOVED,
    PF_CHANGE_KINDS
} PfChangeKind;

#define PF_FIRST_COL_CHANGE PF_COL_SIZE
#define PF_CHANGE(kind) (1u << (kind))

typedef struct
{
    uint8_t *kind;
    int32_t *id;
    int64_t count, capacity;
    int64_t base; /* sequence number of entry 0 */
    bool failed;  /* an append ran out of memory */
} PfChanges;

static inline int64_t pf_changes_end(const PfChanges *log)
{
    return log->base + log->count;
}

void pf_changes_emit(PfChanges *log, PfChangeKind kind, int32_t id);

/* Appends to `rows` and `cols` the distinct ids changed since sequence number
 * `since` in one of the kinds of `mask`. `row_seen` and `col_seen` are zeroed
 * scratch markers, left zeroed. */
PfStatus pf_changes_collect(const PfChanges *log, int64_t since, uint32_t mask,
                            PfIntVec *rows, PfIntVec *cols, uint8_t *row_seen,
                            uint8_t *col_seen);

/* Forgets the entries before sequence number `before`. */
void pf_changes_truncate(PfChanges *log, int64_t before);

void pf_changes_free(PfChanges *log);

#endif
