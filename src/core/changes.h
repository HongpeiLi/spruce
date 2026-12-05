/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Change subscriptions (design §6.3, §8). The maintenance functions report every
 * change as a kind and the id of the changed row or column. A subscriber, a rule
 * now and the device mirror later, watches some kinds. Each line holds a bitmask of
 * the subscribers for which it is pending, and each subscriber a list of its
 * pending rows and one of its pending columns, in the order of their first change
 * since it last took them. Nothing else is stored. A zeroed PfChanges has no
 * subscriber; the masks grow with the ids reported, generated rows included. */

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
#define PF_ROW_CHANGES (PF_CHANGE(PF_FIRST_COL_CHANGE) - 1u)
#define PF_COL_CHANGES (PF_CHANGE(PF_CHANGE_KINDS) - 1u - PF_ROW_CHANGES)

/* One bit per subscriber: every rule, and room for the few the mirror will hold. */
typedef uint32_t PfSubscribers;
#define PF_MAX_SUBSCRIBERS 32

/* The rows, or the columns. */
typedef struct
{
    PfSubscribers *pending; /* per line: the subscribers for which it is pending */
    int64_t count;          /* lines that `pending` covers */
    PfIntVec list[PF_MAX_SUBSCRIBERS]; /* per subscriber: its pending lines */
} PfPending;

typedef struct
{
    PfSubscribers watching[PF_CHANGE_KINDS]; /* the subscribers to each kind */
    PfPending rows, cols;
    int32_t subscribers; /* numbered from 0 */
    bool failed;         /* an allocation failed */
} PfChanges;

void pf_changes_free(PfChanges *changes);

/* A new subscriber to the kinds of `watches` (PF_CHANGE bits): from now on, a
 * change of one of these kinds makes its line pending for the subscriber. Returns
 * the subscriber's number, or -1 when every bit is taken. */
int32_t pf_changes_subscribe(PfChanges *changes, uint32_t watches);

/* Hands `subscriber` its pending rows and columns and clears its bits on them. The
 * lists are swapped into `rows` and `cols`: their contents are dropped, and their
 * storage takes the subscriber's next changes. */
void pf_changes_take(PfChanges *changes, int32_t subscriber, PfIntVec *rows,
                     PfIntVec *cols);

/* The rest of pf_changes_emit: covers the line if needed, sets the bits of the
 * subscribers to `kind` it is not pending for, and appends it to their lists. */
void pf_changes_mark(PfChanges *changes, PfChangeKind kind, int32_t id);

/* Reports a change: constant time, and nothing to do unless a subscriber to `kind`
 * does not have the line pending yet. */
static inline void pf_changes_emit(PfChanges *changes, PfChangeKind kind, int32_t id)
{
    const PfSubscribers watching = changes->watching[kind];
    if (watching == 0) return;
    const PfPending *lines =
        kind < PF_FIRST_COL_CHANGE ? &changes->rows : &changes->cols;
    if (id >= lines->count || (watching & ~lines->pending[id]) != 0)
        pf_changes_mark(changes, kind, id);
}

#endif
