/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The cone tables of the workspace (design §6.7).
 *
 * Direct and affine cones share one index space: the input's direct cones (its
 * orthants aside, which are bounds, design §5), then its affine cones, each in the
 * input's order; the blocks of a split cone are appended after the others, and a
 * restricted cone keeps its index. A cone lists its coordinates in slot order:
 * columns for a direct cone, rows of G for an affine one, and each column and each
 * row of G knows its cone and slot. PSD slots are the row-major lower triangle,
 * slot i (i + 1) / 2 + j holding X_ij for i >= j.
 *
 * The coordinates of every cone live in one array, cone by cone. A cone that
 * shrinks keeps its place; an appended one takes room at the end. A row of G that
 * leaves its cone (pf_ws_move_affine) leaves -1 in its slot until the restriction
 * of the cone that follows. The tables change only through the membership
 * functions of the workspace (pf_ws_cone_restrict, pf_ws_cone_split). */

#ifndef PF_CONES_H
#define PF_CONES_H

#include "model.h"
#include "status.h"

#include <stdbool.h>
#include <stdint.h>

typedef struct
{
    PreFOSConeType type;
    int32_t dim;   /* slots */
    int32_t order; /* PSD: matrix order, dim = order (order + 1) / 2 */
    double alpha;  /* POW: exponent */
    int64_t first; /* its coordinates: slot[first .. first + dim) */
    bool affine, live;
} PfConeInfo;

typedef struct
{
    int32_t count, live; /* cones, the removed ones included, and those live */
    int32_t capacity;
    int64_t coords; /* the slots of the live cones, direct and affine */
    PfConeInfo *cone;
    int32_t *slot; /* the coordinates of the cones, cone by cone */
    int64_t slots, slot_capacity;
    /* Per column and per row of G: its cone and its slot there, -1 outside every
     * cone. NULL without direct cones, or without affine ones. */
    int32_t *col_cone, *col_slot;
    int32_t *row_cone, *row_slot;
    /* Per column of a direct cone: whether its slot weighs nonzero in the interior
     * vector of the cone (pf_geometry_probe); NULL without direct cones. */
    bool *col_weighs;
} PfCones;

/* The tables of the model's cones: its direct cones, then its affine cones, whose
 * rows of G come consecutively in the order of the cones. */
PfStatus pf_cones_create(PfCones *cones, const PfModel *model);

void pf_cones_free(PfCones *cones);

/* The coordinates of cone k, in slot order: cones->cone[k].dim of them. */
static inline const int32_t *pf_cone_coords(const PfCones *cones, int32_t k)
{
    return cones->slot + cones->cone[k].first;
}

/* The cone of column j, or of row r of G; -1 outside every cone. */
static inline int32_t pf_cone_of_col(const PfCones *cones, int32_t j)
{
    return cones->col_cone ? cones->col_cone[j] : -1;
}

static inline int32_t pf_cone_of_row(const PfCones *cones, int32_t r)
{
    return cones->row_cone ? cones->row_cone[r] : -1;
}

/* Whether column j, a coordinate of a direct cone, weighs nonzero in the interior
 * vector of its cone at its slot (pf_geometry_probe). */
static inline bool pf_cone_weighs(const PfCones *cones, int32_t j)
{
    return cones->col_weighs[j];
}

/* Whether live cone k is an orthant (pf_cone_orthant). */
static inline bool pf_cone_is_orthant(const PfCones *cones, int32_t k)
{
    return pf_cone_orthant(cones->cone[k].type, cones->cone[k].dim);
}

#endif
