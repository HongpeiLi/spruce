/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Exact free stationarity: the least-norm change of the reduced y on
 * the rows of F that can take one that makes the stationarity of the reduced
 * problem's free columns exact, applied to the reduced point before the replay when
 * a PRIMAL_DUAL request asks for it (SpruceRequest.free_stationarity). */

#ifndef SP_RECOVER_FREE_H
#define SP_RECOVER_FREE_H

#include "core/model.h"
#include "core/numerics.h"

/* What the correction reads of the reduced problem, built by the request that reads
 * it, or kept apart from the reduced problem when the caller releases it: F, the
 * reduced columns with both bounds infinite, in no direct cone and in no row of G;
 * their costs, their rows of Q and their columns of R; and the rows of A that hold
 * an entry of F, split into F and the other columns. Empty when F is. */
typedef struct
{
    int32_t n_free;
    int32_t *column; /* [n_free] the reduced columns of F, increasing */
    double *cost;    /* [n_free] their reduced costs */
    SpCsr hessian;   /* n_free x n: row f is row column[f] of Q, both triangles */
    SpCsr factor;    /* n_free x rows of R: row f is column column[f] of R */
    int32_t n_rows;  /* rows of A with an entry in F */
    int32_t n_equal; /* of which the first n_equal are equality rows */
    int32_t *row;    /* [n_rows] their reduced rows */
    double *lower;   /* [n_rows] their sides */
    double *upper;
    SpCsr part; /* n_rows x n_free: A on those rows and F */
    SpCsr rest; /* n_rows x n_touched: A on those rows and the other columns */
    int32_t n_touched;
    int32_t *touched;    /* [n_touched] the reduced column of each column of rest */
    int32_t *group;      /* [n_touched] its direct cone among those below, or -1 */
    int32_t n_cones;     /* direct cones with a column in rest */
    int64_t *cone_start; /* [n_cones + 1] */
    int32_t *member;     /* the reduced columns of those cones */
} SpFreeSystem;

/* Builds the system of a reduced problem (a zeroed one when F is empty). */
SpStatus sp_free_build(SpFreeSystem *system, const SpModel *reduced);

void sp_free_destroy(SpFreeSystem *system);

/* Corrects the reduced point (x, y, z) in place for PRIMAL_DUAL: y on E, the
 * equality rows of F and its inequality rows that x meets within `tolerance` (or
 * violates), by the least-norm dy with A_EF'dy = -r_F, r_F = c_F + (Qx)_F + (R'D
 * Rx)_F + (A'y)_F (in the least-squares sense when A_EF is rank-deficient), the
 * normals of the other columns of those rows by -A'dy, and z_F to 0; unless another
 * normal, or the y of an inequality row, would move by more than `tolerance` at its
 * scale, or nothing improves. The solve stops as nm's free_* say. R is the reduced R
 * (rows x n, 0 rows without one) and D its weights, read only as factors. `report`
 * may be NULL. Fails only for memory, with the point unchanged. */
SpStatus sp_free_correct(const SpFreeSystem *system, const SpNumerics *nm,
                         const SpCsr *R, const double *D, const double *x,
                         double tolerance, double *y, double *z,
                         SpruceFreeReport *report);

#endif
