/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* An owned, validated copy of a problem (design §5). The presolver keeps the input
 * in this form for recovery and verification, and builds the reduced problem in it.
 */

#ifndef PF_MODEL_H
#define PF_MODEL_H

#include "matrix.h"
#include "status.h"
#include <PreFOS/PreFOS.h>

typedef struct
{
    PreFOSConeType type;
    int32_t dim, order;
    double alpha;
    int32_t *index; /* direct cones: member columns; affine cones: NULL */
} PfCone;

/* Whether a cone of this type and dimension is an orthant (design §5): a
 * nonnegative cone, a PSD cone of order 1, a second-order cone of dimension 1, or a
 * rotated one of dimension 2 (2uv >= 0 holds for u, v >= 0). Its coordinates are
 * nonnegative, each on its own: bounds for a direct cone, rows for an affine one. */
static inline bool pf_cone_orthant(PreFOSConeType type, int32_t dim)
{
    return type == PREFOS_NONNEGATIVE || (type == PREFOS_SOC && dim == 1) ||
           (type == PREFOS_RSOC && dim == 2) || (type == PREFOS_PSD && dim == 1);
}

typedef struct
{
    int32_t n, m;
    PfCsr A; /* rows sorted by column */
    double *row_lo, *row_hi;
    double *col_lo, *col_hi;
    double *c;
    double c0;
    /* the largest |c_j|, found as c is validated (workspace.h) */
    double cost_scale;
    PfCsr Q; /* upper triangle, sorted; 0 x 0 when absent */
    PfCsr R; /* 0 x n when absent */
    double *D;
    int32_t n_cones;
    PfCone *cones; /* no orthants (pf_cone_orthant): they become bounds */
    PfCsr G;       /* 0 x n when absent */
    double *h;
    int32_t n_affine;
    PfCone *affine;
} PfModel;

/* Validates and copies a problem. Direct orthant cones (pf_cone_orthant) become zero
 * lower bounds. */
PfStatus pf_model_copy(PfModel *model, const PreFOSProblem *problem);

void pf_model_free(PfModel *model);

/* A public view of the model's arrays, valid while the model lives. The view's cones
 * point into `cones`, which must hold room for the model's cones and affine cones.
 */
void pf_model_view(const PfModel *model, PreFOSProblem *view, PreFOSCone *cones);

#endif
