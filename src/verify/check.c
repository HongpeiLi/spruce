/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "check.h"
#include "cones.h"

#include <math.h>

static bool lower_valid(double l)
{
    return !isnan(l) && l < INFINITY;
}

static bool upper_valid(double u)
{
    return !isnan(u) && u > -INFINITY;
}

static bool all_finite(const double *v, int64_t n)
{
    for (int64_t i = 0; i < n; ++i)
        if (!isfinite(v[i])) return false;
    return true;
}

/* An absent matrix (rows == 0) passes whatever its other fields hold. */
static bool sparse_valid(const PreFOSSparse *M, int32_t cols, bool upper,
                         int32_t *mark)
{
    if (M->rows < 0) return false;
    if (M->rows == 0) return true;
    if (M->cols != cols || !M->row_start || M->row_start[0] != 0 || M->nnz < 0 ||
        M->row_start[M->rows] != M->nnz || (M->nnz > 0 && (!M->col || !M->val)))
        return false;
    for (int32_t j = 0; j < cols; ++j) mark[j] = -1;
    for (int32_t i = 0; i < M->rows; ++i)
    {
        if (M->row_start[i + 1] < M->row_start[i]) return false;
        for (int64_t p = M->row_start[i]; p < M->row_start[i + 1]; ++p)
        {
            const int32_t j = M->col[p];
            if (j < 0 || j >= cols || mark[j] == i || !isfinite(M->val[p]) ||
                (upper && j < i))
                return false;
            mark[j] = i;
        }
    }
    return true;
}

static bool sides_valid(const double *lower, const double *upper, int64_t n)
{
    for (int64_t i = 0; i < n; ++i)
        if (!lower_valid(lower[i]) || !upper_valid(upper[i])) return false;
    return true;
}

static bool direct_cones_valid(const PreFOSProblem *p, int32_t *mark)
{
    if (p->n_cones > 0 && !p->cones) return false;
    for (int32_t j = 0; j < p->n; ++j) mark[j] = -1;
    for (int32_t k = 0; k < p->n_cones; ++k)
    {
        const PreFOSCone *cone = &p->cones[k];
        if (!pf_verify_cone_valid(cone) || (cone->dim > 0 && !cone->index))
            return false;
        for (int32_t t = 0; t < cone->dim; ++t)
        {
            const int32_t j = cone->index[t];
            if (j < 0 || j >= p->n || mark[j] >= 0) return false;
            mark[j] = k;
            if (cone->type != PREFOS_NONNEGATIVE &&
                (p->col_lower[j] != -INFINITY || p->col_upper[j] != INFINITY))
                return false;
        }
    }
    return true;
}

static bool affine_cones_valid(const PreFOSProblem *p)
{
    if (p->n_affine > 0 && !p->affine) return false;
    int64_t rows = 0;
    for (int32_t k = 0; k < p->n_affine; ++k)
    {
        if (!pf_verify_cone_valid(&p->affine[k])) return false;
        rows += p->affine[k].dim;
    }
    if (rows != p->G.rows) return false;
    return p->G.rows == 0 || (p->h && all_finite(p->h, p->G.rows));
}

bool pf_verify_check_problem(const PreFOSProblem *p, int32_t *mark)
{
    const int32_t n = p->n;
    if (n < 0 || p->n_cones < 0 || p->n_affine < 0 || !isfinite(p->c0)) return false;
    if (n > 0 && (!p->c || !p->col_lower || !p->col_upper)) return false;
    if (!all_finite(p->c, n) || !sides_valid(p->col_lower, p->col_upper, n))
        return false;
    if (!sparse_valid(&p->A, n, false, mark)) return false;
    if (p->A.rows > 0 && (!p->row_lower || !p->row_upper ||
                          !sides_valid(p->row_lower, p->row_upper, p->A.rows)))
        return false;
    if ((p->Q.rows != 0 && p->Q.rows != n) || !sparse_valid(&p->Q, n, true, mark))
        return false;
    if (!sparse_valid(&p->R, n, false, mark)) return false;
    if (p->R.rows > 0 && !p->D) return false;
    for (int32_t i = 0; i < p->R.rows; ++i)
        if (!(p->D[i] >= 0.0) || !isfinite(p->D[i])) return false;
    if (!sparse_valid(&p->G, n, false, mark) || !affine_cones_valid(p)) return false;
    return direct_cones_valid(p, mark);
}

/* The vectors a kind reads. */
typedef struct
{
    bool x, y, z, affine_z;
} PfVerifyNeeds;

static bool needs_of(PreFOSRecovery kind, PfVerifyNeeds *needs)
{
    switch (kind)
    {
        case PREFOS_PRIMAL:
        case PREFOS_RAY:
            *needs = (PfVerifyNeeds) {true, false, false, false};
            return true;
        case PREFOS_PRIMAL_DUAL:
            *needs = (PfVerifyNeeds) {true, true, true, true};
            return true;
        case PREFOS_FARKAS:
            *needs = (PfVerifyNeeds) {false, true, true, true};
            return true;
    }
    return false;
}

bool pf_verify_check_point(const PreFOSProblem *p, PreFOSRecovery kind,
                           const PreFOSPointView *point)
{
    PfVerifyNeeds needs;
    if (!needs_of(kind, &needs)) return false;
    return !(needs.x && p->n > 0 && !point->x) &&
           !(needs.y && p->A.rows > 0 && !point->y) &&
           !(needs.z && p->n > 0 && !point->z) &&
           !(needs.affine_z && p->G.rows > 0 && !point->affine_z);
}

bool pf_verify_point_finite(const PreFOSProblem *p, PreFOSRecovery kind,
                            const PreFOSPointView *point)
{
    PfVerifyNeeds needs;
    if (!needs_of(kind, &needs)) return false;
    return (!needs.x || all_finite(point->x, p->n)) &&
           (!needs.y || all_finite(point->y, p->A.rows)) &&
           (!needs.z || all_finite(point->z, p->n)) &&
           (!needs.affine_z || all_finite(point->affine_z, p->G.rows));
}
