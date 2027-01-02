/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* An owned, validated copy of a problem. The presolver keeps the input in this form
 * for recovery and verification, and builds the reduced problem in it. */

#ifndef SP_MODEL_H
#define SP_MODEL_H

#include "matrix.h"
#include "status.h"
#include <spruce/spruce.h>

typedef struct
{
    SpruceConeType type;
    int32_t dim, order;
    double alpha;
    int32_t *index; /* direct cones: member columns; affine cones: NULL */
} SpCone;

/* Whether a cone of this type and dimension is an orthant: a nonnegative cone, a PSD
 * cone of order 1, a second-order cone of dimension 1, or a rotated one of dimension
 * 2 (2uv >= 0 holds for u, v >= 0). Its coordinates are nonnegative, each on its
 * own: bounds for a direct cone, rows for an affine one. */
static inline bool sp_cone_orthant(SpruceConeType type, int32_t dim)
{
    return type == SPRUCE_NONNEGATIVE || (type == SPRUCE_SOC && dim == 1) ||
           (type == SPRUCE_RSOC && dim == 2) || (type == SPRUCE_PSD && dim == 1);
}

typedef struct
{
    int32_t n, m;
    SpCsr A; /* rows sorted by column */
    double *row_lo, *row_hi;
    double *col_lo, *col_hi;
    double *c;
    double c0;
    /* the largest |c_j|, found as c is validated (workspace.h) */
    double cost_scale;
    SpCsr Q; /* upper triangle, sorted; 0 x 0 when absent */
    SpCsr R; /* 0 x n when absent */
    double *D;
    int32_t n_cones;
    SpCone *cones; /* no orthants (sp_cone_orthant): they become bounds */
    /* G and h over the coordinates of the affine cones, the rows of G of the public
     * form, g_coords of them: G holds the rows of G of the coordinates that are not
     * identically zero, in coordinate order, g_coord[t] the coordinate of row t and
     * h[t] its offset; every other coordinate is 0. The reduced problem holds every
     * coordinate, as the public form does: g_coord NULL and G.rows = g_coords. G is
     * 0 x n without affine cones. */
    SpCsr G;
    int32_t *g_coord;
    double *h;
    int32_t g_coords;
    int32_t n_affine;
    SpCone *affine;
} SpModel;

/* Validates and copies a problem. Direct orthant cones (sp_cone_orthant) become zero
 * lower bounds. */
SpStatus sp_model_copy(SpModel *model, const SpruceProblem *problem);

/* The same on a pool (NULL: on the caller): the vectors and the matrices copied and
 * validated in parts; the model is the same, bit for bit. */
SpStatus sp_model_copy_on(SpModel *model, const SpruceProblem *problem,
                          SpPool *pool);

/* An empty linear program with room for n columns, m rows and nnz entries of A, in
 * the form of a copy, its arrays the caller's to fill. */
SpStatus sp_model_linear(SpModel *model, int32_t n, int32_t m, int64_t nnz);

void sp_model_free(SpModel *model);

/* A public view of the model's arrays, valid while the model lives: a model that
 * holds every coordinate (the reduced problem). The view's cones point into
 * `cones`, which must hold room for the model's cones and affine cones. */
void sp_model_view(const SpModel *model, SpruceProblem *view, SpruceCone *cones);

#endif
