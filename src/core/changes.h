/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Change subscriptions (design §6.3, §8). The maintenance functions report every
 * change as a kind and the id of the changed line: a row or a column, and for conic
 * problems a cone or a row of G, which are lines of their own. A subscriber, a rule
 * now and the device mirror later, watches some kinds. Each line holds a bitmask of
 * the subscribers for which it is pending, and each subscriber a list of its
 * pending lines of each sort, in the order of their first change since it last
 * took them. Nothing else is stored. A zeroed PfChanges has no subscriber; the
 * masks grow with the ids reported, generated rows and appended cones included. */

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
    PF_COL_RELEASED, /* left its direct cone: a coordinate no cone holds now */
    /* cones, direct and affine (design §6.7) */
    PF_CONE_COORDS,  /* its slots changed */
    PF_CONE_REMOVED, /* restricted to nothing, or split */
    /* rows of G */
    PF_AFFINE_COEFS,    /* entries, h or its cone changed */
    PF_AFFINE_ACTIVITY, /* its activity over the bounds */
    PF_AFFINE_REMOVED,  /* it left G: moved to A, or removed empty */
    PF_CHANGE_KINDS
} PfChangeKind;

#define PF_FIRST_COL_CHANGE PF_COL_SIZE
#define PF_FIRST_CONE_CHANGE PF_CONE_COORDS
#define PF_FIRST_AFFINE_CHANGE PF_AFFINE_COEFS
#define PF_CHANGE(kind) (1u << (kind))
#define PF_ROW_CHANGES (PF_CHANGE(PF_FIRST_COL_CHANGE) - 1u)
#define PF_COL_CHANGES                                                              \
    (PF_CHANGE(PF_FIRST_CONE_CHANGE) - PF_CHANGE(PF_FIRST_COL_CHANGE))
#define PF_CONE_CHANGES                                                             \
    (PF_CHANGE(PF_FIRST_AFFINE_CHANGE) - PF_CHANGE(PF_FIRST_CONE_CHANGE))
#define PF_AFFINE_CHANGES                                                           \
    (PF_CHANGE(PF_CHANGE_KINDS) - PF_CHANGE(PF_FIRST_AFFINE_CHANGE))

/* One bit per subscriber: every rule, and room for the few the mirror will hold. */
typedef uint32_t PfSubscribers;
#define PF_MAX_SUBSCRIBERS 32

/* The lines of one sort: rows, columns, cones or rows of G. */
typedef struct
{
    PfSubscribers *pending; /* per line: the subscribers for which it is pending */
    int64_t count;          /* lines that `pending` covers */
    PfIntVec list[PF_MAX_SUBSCRIBERS]; /* per subscriber: its pending lines */
} PfPending;

typedef struct
{
    PfSubscribers watching[PF_CHANGE_KINDS]; /* the subscribers to each kind */
    PfPending rows, cols, cones, affine;
    int32_t subscribers; /* numbered from 0 */
    bool failed;         /* an allocation failed */
} PfChanges;

void pf_changes_free(PfChanges *changes);

/* A new subscriber to the kinds of `watches` (PF_CHANGE bits): from now on, a
 * change of one of these kinds makes its line pending for the subscriber. Returns
 * the subscriber's number, or -1 when every bit is taken. */
int32_t pf_changes_subscribe(PfChanges *changes, uint32_t watches);

/* Ends a subscription: no change makes a line pending for `subscriber` from now
 * on. Its number is not reused, and what it has pending stays until freed. */
void pf_changes_unsubscribe(PfChanges *changes, int32_t subscriber);

/* Hands `subscriber` its pending rows and columns and clears its bits on them. The
 * lists are swapped into `rows` and `cols`: their contents are dropped, and their
 * storage takes the subscriber's next changes. */
void pf_changes_take(PfChanges *changes, int32_t subscriber, PfIntVec *rows,
                     PfIntVec *cols);

/* The same for its pending cones and rows of G. */
void pf_changes_take_conic(PfChanges *changes, int32_t subscriber, PfIntVec *cones,
                           PfIntVec *affine);

/* The lines that changes of `kind` concern. */
static inline PfPending *pf_changes_lines(PfChanges *changes, PfChangeKind kind)
{
    return kind < PF_FIRST_COL_CHANGE      ? &changes->rows
           : kind < PF_FIRST_CONE_CHANGE   ? &changes->cols
           : kind < PF_FIRST_AFFINE_CHANGE ? &changes->cones
                                           : &changes->affine;
}

/* The rest of pf_changes_emit: covers the line if needed, sets the bits of the
 * subscribers to `kind` it is not pending for, and appends it to their lists. */
void pf_changes_mark(PfChanges *changes, PfChangeKind kind, int32_t id);

/* Reports a change: constant time, and nothing to do unless a subscriber to `kind`
 * does not have the line pending yet. */
static inline void pf_changes_emit(PfChanges *changes, PfChangeKind kind, int32_t id)
{
    const PfSubscribers watching = changes->watching[kind];
    if (watching == 0) return;
    const PfPending *lines = pf_changes_lines(changes, kind);
    if (id >= lines->count || (watching & ~lines->pending[id]) != 0)
        pf_changes_mark(changes, kind, id);
}

#endif
