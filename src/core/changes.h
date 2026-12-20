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
 * took them. Nothing else is stored. A zeroed SpChanges has no subscriber; the
 * masks grow with the ids reported, generated rows and appended cones included. */

#ifndef SP_CHANGES_H
#define SP_CHANGES_H

#include "status.h"
#include "vec.h"
#include <stdbool.h>
#include <stdint.h>

typedef enum
{
    /* rows */
    SP_ROW_SIZE = 0, /* entries added or removed */
    SP_ROW_COEFS,    /* entries added, removed or changed */
    SP_ROW_SIDES,
    SP_ROW_ACTIVITY,
    SP_ROW_REMOVED,
    /* columns */
    SP_COL_SIZE,
    SP_COL_BOUNDS,
    SP_COL_COST,
    SP_COL_LOCKS,
    SP_COL_REMOVED,
    SP_COL_RELEASED, /* left its direct cone: a coordinate no cone holds now */
    /* cones, direct and affine (design §6.7) */
    SP_CONE_COORDS,  /* its slots changed */
    SP_CONE_REMOVED, /* restricted to nothing, or split */
    /* rows of G */
    SP_AFFINE_COEFS,    /* entries, h or its cone changed */
    SP_AFFINE_ACTIVITY, /* its activity over the bounds */
    SP_AFFINE_REMOVED,  /* it left G: moved to A, or removed empty */
    SP_CHANGE_KINDS
} SpChangeKind;

#define SP_FIRST_COL_CHANGE SP_COL_SIZE
#define SP_FIRST_CONE_CHANGE SP_CONE_COORDS
#define SP_FIRST_AFFINE_CHANGE SP_AFFINE_COEFS
#define SP_CHANGE(kind) (1u << (kind))
#define SP_ROW_CHANGES (SP_CHANGE(SP_FIRST_COL_CHANGE) - 1u)
#define SP_COL_CHANGES                                                              \
    (SP_CHANGE(SP_FIRST_CONE_CHANGE) - SP_CHANGE(SP_FIRST_COL_CHANGE))
#define SP_CONE_CHANGES                                                             \
    (SP_CHANGE(SP_FIRST_AFFINE_CHANGE) - SP_CHANGE(SP_FIRST_CONE_CHANGE))
#define SP_AFFINE_CHANGES                                                           \
    (SP_CHANGE(SP_CHANGE_KINDS) - SP_CHANGE(SP_FIRST_AFFINE_CHANGE))

/* One bit per subscriber: every rule, and room for the few the mirror will hold. */
typedef uint32_t SpSubscribers;
#define SP_MAX_SUBSCRIBERS 32

/* The lines of one sort: rows, columns, cones or rows of G. */
typedef struct
{
    SpSubscribers *pending; /* per line: the subscribers for which it is pending */
    int64_t count;          /* lines that `pending` covers */
    SpIntVec list[SP_MAX_SUBSCRIBERS]; /* per subscriber: its pending lines */
} SpPending;

typedef struct
{
    SpSubscribers watching[SP_CHANGE_KINDS]; /* the subscribers to each kind */
    SpPending rows, cols, cones, affine;
    int32_t subscribers; /* numbered from 0 */
    bool failed;         /* an allocation failed */
} SpChanges;

void sp_changes_free(SpChanges *changes);

/* A new subscriber to the kinds of `watches` (SP_CHANGE bits): from now on, a
 * change of one of these kinds makes its line pending for the subscriber. Returns
 * the subscriber's number, or -1 when every bit is taken. */
int32_t sp_changes_subscribe(SpChanges *changes, uint32_t watches);

/* Ends a subscription: no change makes a line pending for `subscriber` from now
 * on. Its number is not reused, and what it has pending stays until freed. */
void sp_changes_unsubscribe(SpChanges *changes, int32_t subscriber);

/* Hands `subscriber` its pending rows and columns and clears its bits on them. The
 * lists are swapped into `rows` and `cols`: their contents are dropped, and their
 * storage takes the subscriber's next changes. */
void sp_changes_take(SpChanges *changes, int32_t subscriber, SpIntVec *rows,
                     SpIntVec *cols);

/* The same for its pending cones and rows of G. */
void sp_changes_take_conic(SpChanges *changes, int32_t subscriber, SpIntVec *cones,
                           SpIntVec *affine);

/* The lines that changes of `kind` concern. */
static inline SpPending *sp_changes_lines(SpChanges *changes, SpChangeKind kind)
{
    return kind < SP_FIRST_COL_CHANGE      ? &changes->rows
           : kind < SP_FIRST_CONE_CHANGE   ? &changes->cols
           : kind < SP_FIRST_AFFINE_CHANGE ? &changes->cones
                                           : &changes->affine;
}

/* The rest of sp_changes_emit: covers the line if needed, sets the bits of the
 * subscribers to `kind` it is not pending for, and appends it to their lists. */
void sp_changes_mark(SpChanges *changes, SpChangeKind kind, int32_t id);

/* Reports a change: constant time, and nothing to do unless a subscriber to `kind`
 * does not have the line pending yet. */
static inline void sp_changes_emit(SpChanges *changes, SpChangeKind kind, int32_t id)
{
    const SpSubscribers watching = changes->watching[kind];
    if (watching == 0) return;
    const SpPending *lines = sp_changes_lines(changes, kind);
    if (id >= lines->count || (watching & ~lines->pending[id]) != 0)
        sp_changes_mark(changes, kind, id);
}

#endif
