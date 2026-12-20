/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The cone tables of the workspace (design §6.7).
 *
 * Direct and affine cones share one index space: the input's direct cones (its
 * orthants aside, which are bounds, design §5), then its affine cones, each in the
 * input's order; the blocks of a split cone are appended after the others, and a
 * restricted cone keeps its index. PSD slots are the row-major lower triangle, slot
 * i (i + 1) / 2 + j holding X_ij for i >= j.
 *
 * A direct cone lists its columns in slot order, and each column knows its cone and
 * slot. An affine cone is a section of the input cone it came from, its base, on
 * an index map: a PSD cone keeps `order` matrix indices of the base, increasing, its
 * slot (i, j) the base's (index[i], index[j]); another type keeps `dim` slots of the
 * base, increasing. A slot's coordinate, the input's row of G, is computed from the
 * map (sp_affine_coord). The cone lists its rows of G (design §6.1: the coordinates
 * that are not identically zero) in slot order, and each row of G knows its cone and
 * slot; every other coordinate is 0 and appears nowhere.
 *
 * The columns and index maps of every cone live in one array, the rows of G in
 * another, cone by cone. A cone that shrinks keeps its place; an appended one takes
 * room at the end. A row of G that leaves its cone (sp_ws_move_affine) is marked
 * outside every cone and stays in the cone's list until the restriction of the cone
 * that follows. The tables change only through the membership functions of the
 * workspace (sp_ws_cone_restrict, sp_ws_cone_split). */

#ifndef SP_CONES_H
#define SP_CONES_H

#include "cone_geometry.h"
#include "model.h"
#include "status.h"

#include <stdbool.h>
#include <stdint.h>

typedef struct
{
    SpruceConeType type;
    int32_t dim;   /* slots */
    int32_t order; /* PSD: matrix order, dim = order (order + 1) / 2 */
    double alpha;  /* POW: exponent */
    /* direct: its columns, slot[first .. first + dim); affine: its index map,
     * slot[first .. first + sp_cone_indices(cone)) */
    int64_t first;
    bool affine, live;
    /* affine: its base, the input affine cone of which it is a section, and the
     * coordinate of the base's slot 0; its rows of G, row[rows .. rows + n_rows),
     * in slot order (a row that leaves the cone stays listed, outside every cone,
     * until the restriction or split that follows drops it) */
    int32_t base, base_coord;
    int64_t rows;
    int32_t n_rows;
} SpConeInfo;

typedef struct
{
    int32_t count, live; /* cones, the removed ones included, and those live */
    int32_t capacity;
    int64_t coords; /* the slots of the live cones, direct and affine */
    SpConeInfo *cone;
    int32_t *slot; /* the columns and index maps of the cones, cone by cone */
    int64_t slots, slot_capacity;
    int32_t *row; /* the rows of G of the affine cones, cone by cone */
    int64_t rows, row_capacity;
    /* Per column and per row of G: its cone and its slot there, -1 outside every
     * cone. NULL without direct cones, or without affine ones. */
    int32_t *col_cone, *col_slot;
    int32_t *row_cone, *row_slot;
    /* Per column of a direct cone: whether its slot weighs nonzero in the interior
     * vector of the cone (sp_geometry_probe); NULL without direct cones. */
    bool *col_weighs;
} SpCones;

/* The tables of the model's cones: its direct cones, then its affine cones, whose
 * coordinates come consecutively in the order of the cones, each the identity
 * section of itself. */
SpStatus sp_cones_create(SpCones *cones, const SpModel *model);

void sp_cones_free(SpCones *cones);

/* The columns of direct cone k, in slot order: cones->cone[k].dim of them. */
static inline const int32_t *sp_cone_coords(const SpCones *cones, int32_t k)
{
    return cones->slot + cones->cone[k].first;
}

/* The entries of a cone's index map, which restrictions and splits select: the
 * matrix indices of a PSD cone, the slots of another. */
static inline int32_t sp_cone_indices(const SpConeInfo *cone)
{
    return cone->type == SPRUCE_PSD ? cone->order : cone->dim;
}

/* The index map of affine cone k. */
static inline const int32_t *sp_cone_index(const SpCones *cones, int32_t k)
{
    return cones->slot + cones->cone[k].first;
}

/* The rows of G of affine cone k, in slot order: cones->cone[k].n_rows of them. */
static inline const int32_t *sp_cone_rows(const SpCones *cones, int32_t k)
{
    return cones->row + cones->cone[k].rows;
}

/* The coordinate of slot s of affine cone k: its base's coordinate of the slot
 * the index map gives. */
int32_t sp_affine_coord(const SpCones *cones, int32_t k, int32_t s);

/* The place in affine cone k's list of rows of G, from place `from` on, of the first
 * row at slot s or after (n_rows when none is): by galloping from `from`, then
 * bisection, in time logarithmic in the distance, so that slots read in increasing
 * order cost one pass of the list. */
int32_t sp_cone_row_bound(const SpCones *cones, int32_t k, int32_t from, int32_t s);

/* The row of G at slot s of affine cone k, -1 when the coordinate has none (it is
 * 0), searched from the place *from on (the whole list when `from` is NULL), which
 * it moves to the place of s (sp_cone_row_bound). */
int32_t sp_cone_row_at(const SpCones *cones, int32_t k, int32_t s, int32_t *from);

/* The cone of column j, or of row r of G; -1 outside every cone. */
static inline int32_t sp_cone_of_col(const SpCones *cones, int32_t j)
{
    return cones->col_cone ? cones->col_cone[j] : -1;
}

static inline int32_t sp_cone_of_row(const SpCones *cones, int32_t r)
{
    return cones->row_cone ? cones->row_cone[r] : -1;
}

/* Whether column j, a coordinate of a direct cone, weighs nonzero in the interior
 * vector of its cone at its slot (sp_geometry_probe). */
static inline bool sp_cone_weighs(const SpCones *cones, int32_t j)
{
    return cones->col_weighs[j];
}

/* Whether live cone k is an orthant (sp_cone_orthant). */
static inline bool sp_cone_is_orthant(const SpCones *cones, int32_t k)
{
    return sp_cone_orthant(cones->cone[k].type, cones->cone[k].dim);
}

#endif
