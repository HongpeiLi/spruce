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

typedef struct
{
    int32_t n, m;
    PfCsr A; /* rows sorted by column */
    double *row_lo, *row_hi;
    double *col_lo, *col_hi;
    double *c;
    double c0;
    PfCsr Q; /* upper triangle, sorted; 0 x 0 when absent */
    PfCsr R; /* 0 x n when absent */
    double *D;
    int32_t n_cones;
    PfCone *cones; /* no nonnegative cones: they become bounds */
    PfCsr G;       /* 0 x n when absent */
    double *h;
    int32_t n_affine;
    PfCone *affine;
} PfModel;

/* Validates and copies a problem. Direct nonnegative cones become zero lower bounds.
 */
PfStatus pf_model_copy(PfModel *model, const PreFOSProblem *problem);

void pf_model_free(PfModel *model);

/* A public view of the model's arrays, valid while the model lives. The view's cones
 * point into `cones`, which must hold room for the model's cones and affine cones.
 */
void pf_model_view(const PfModel *model, PreFOSProblem *view, PreFOSCone *cones);

#endif
