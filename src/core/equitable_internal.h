/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The search behind sp_equitable_partition, in three files: equitable.c, which
 * drives it and tells what it does; the sums that compare lines, and the names made
 * of them (equitable_sums.c); and the classes and their splits
 * (equitable_classes.c). Not for other modules. */

#ifndef SP_EQUITABLE_INTERNAL_H
#define SP_EQUITABLE_INTERNAL_H

#include "equitable.h"
#include "modular.h"

#include <stdlib.h>
#include <string.h>

/* What a name stands for: a line of one of three sorts, the columns those outside
 * direct cones; a row of R or of G, which stands alone; a slot of a cone; or, with
 * NAME_ALONE added, a line of the three sorts that takes no part. */
enum
{
    NAME_ROW = 1,
    NAME_COL,
    NAME_CONE,
    NAME_R,
    NAME_G,
    NAME_SLOT,
    NAME_ALONE = 8
};

/* The sizes of classes, by powers of two. */
#define SP_SIZES 32

/* The open classes of one sort of line, numbered from 1; one that closed has size
 * 0. */
typedef struct
{
    int32_t count, open;   /* the classes; the lines in them */
    int32_t *line;         /* those lines, class after class */
    int32_t *first, *size; /* per class: where its lines begin, and their number */
    uint64_t *common;      /* per class: the sum of its lines that are not touched */
    int32_t *group;        /* per class, scratch: 1 + the first of its groups */
} Classes;

/* What the splits ask of a line, in one place: its sum; its class, 0 when it is in
 * none and negative while it is in `touched`; and its place in classes.line. */
typedef struct
{
    uint64_t sum;
    int32_t cls, at;
} Seat;

/* The lines of one sort. The arrays per line are zero where nothing writes, so that
 * lines that take no part cost no memory touched. */
typedef struct
{
    uint32_t kind;
    SpIntVec part;  /* the lines that take part, in increasing order */
    uint64_t *own;  /* per line: its own data; of a coordinate of a cone, the name of
                       its slot, 0 when it is in no term */
    uint64_t *name; /* per line; 0 when it takes no part; of a coordinate of a cone
                       that does, its name */
    Seat *seat;     /* per line */
    Classes classes;
    uint32_t names;   /* those given by splits so far */
    SpIntVec touched; /* the open lines whose sums changed since the last split */
    /* The lines renamed since the sums of those they cross last heard of them, by
     * the size of the class they came into: waiting[k] of 2^k to 2^(k + 1) - 1
     * lines. A line renamed twice may be in two; the first to be taken up speaks for
     * both. */
    SpIntVec waiting[SP_SIZES];
    uint64_t *heard; /* per line that waits: the name those sums hold; 0 elsewhere */
} Side;

/* A line to sort. */
typedef struct
{
    uint32_t key;
    int32_t line;
} Item;

/* The lines of one class with one sum, in a split. */
typedef struct
{
    int64_t first; /* among the sorted items */
    int32_t count, next;
} Group;

typedef struct
{
    const SpWorkspace *ws;
    Side rows, cols, cones;
    /* a linear program, whose lines that are equal entry by entry need no class
     * (sp_equitable_partition) */
    bool leaves_equals;
    Item *items, *scratch;
    int64_t item_capacity, scratch_capacity;
    Group *groups;
    int64_t n_groups, group_capacity;
    SpIntVec split; /* the classes that a split touches */
} Refinement;

/* ---- Names and sums (equitable_sums.c) ---------------------------------- */

static inline uint64_t name_of(const Side *x, int32_t v)
{
    return x->name[v] ? x->name[v] : sp_mod_name(NAME_ALONE + x->kind, (uint32_t) v);
}

/* Each line of x that takes part gets its own data, and a name made of them; the
 * coordinates of a cone get their slots' names. */
void sp_equitable_own(const Refinement *r, Side *x);

/* A round's work on the lines of x: each takes the name that its sum makes. */
void sp_equitable_round(const Refinement *r, Side *x);

/* The sums of the open lines of x. */
void sp_equitable_sums(const Refinement *r, Side *x);

/* Names the coordinates of cone k by its name and their slots. */
void sp_equitable_name_coords(const Refinement *r, int32_t k);

/* ---- Classes (equitable_classes.c) -------------------------------------- */

/* Opens the classes of the names that two lines of x or more have. False without
 * memory, as below. */
bool sp_equitable_open(Refinement *r, Side *x);

/* Splits the classes of x by the sums of the touched lines. All but the largest part
 * of each are renamed, and wait. */
bool sp_equitable_split(Refinement *r, Side *x);

void sp_equitable_classes_free(Classes *c);

/* The open line v's sum grew by `term`. */
static inline bool touch(Side *x, int32_t v, uint64_t term)
{
    Seat *seat = &x->seat[v];
    seat->sum = sp_mod_add(seat->sum, term);
    if (seat->cls < 0) return true;
    seat->cls = -seat->cls;
    return sp_int_push(&x->touched, v) == SP_OK;
}

#endif
