/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "model.h"
#include "numerics.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Copies a sparse matrix in one pass, which sorts only unsorted rows, drops zeros
 * and rejects duplicates, out-of-range columns and nonfinite values. */
static PfStatus copy_sparse(PfCsr *out, const PreFOSSparse *in, int32_t cols)
{
    memset(out, 0, sizeof(*out));
    out->cols = cols;
    if (in->rows == 0) return PF_OK;
    if (in->rows < 0 || in->cols != cols || !in->row_start ||
        in->nnz != in->row_start[in->rows])
        return PF_INVALID;
    return pf_csr_copy(out, in->rows, cols, in->row_start, in->col, in->val);
}

static double *copy_doubles(const double *src, int64_t count)
{
    double *dst = malloc((size_t) (count > 0 ? count : 1) * sizeof(double));
    if (dst && count > 0) memcpy(dst, src, (size_t) count * sizeof(double));
    return dst;
}

/* Whether every value is finite, and the largest magnitude, from the same pass. */
static bool finite_scale(const double *x, int64_t count, double *largest)
{
    double scale = 0.0;
    for (int64_t k = 0; k < count; ++k)
    {
        const double v = fabs(x[k]);
        if (!(v <= DBL_MAX)) return false;
        scale = v > scale ? v : scale;
    }
    *largest = scale;
    return true;
}

static bool no_nan(const double *x, int64_t count)
{
    for (int64_t k = 0; k < count; ++k)
        if (isnan(x[k])) return false;
    return true;
}

static bool cone_shape_valid(const PreFOSCone *cone)
{
    switch (cone->type)
    {
        case PREFOS_NONNEGATIVE:
        case PREFOS_SOC:
            return cone->dim >= 1;
        case PREFOS_RSOC:
            return cone->dim >= 2;
        case PREFOS_PSD:
            return cone->order >= 1 && (int64_t) cone->dim == (int64_t) cone->order *
                                                                  (cone->order + 1) /
                                                                  2;
        case PREFOS_EXP:
            return cone->dim == 3;
        case PREFOS_POW:
            return cone->dim == 3 && cone->alpha > 0.0 && cone->alpha < 1.0;
    }
    return false;
}

static PfStatus copy_cone(PfCone *dst, const PreFOSCone *src, bool direct)
{
    *dst = (PfCone) {src->type, src->dim, src->order, src->alpha, NULL};
    if (!direct) return PF_OK;
    dst->index = malloc((size_t) src->dim * sizeof(int32_t));
    if (!dst->index) return PF_NO_MEMORY;
    memcpy(dst->index, src->index, (size_t) src->dim * sizeof(int32_t));
    return PF_OK;
}

/* Direct cones: valid shapes, columns in range and disjoint, and free columns except
 * in nonnegative cones. Orthants become zero lower bounds (design §5): the members
 * of a nonnegative cone keep their bounds, raised to zero, and those of the other
 * orthants, free, take the lower bound zero. */
static PfStatus copy_direct_cones(PfModel *model, const PreFOSProblem *p)
{
    if (p->n_cones < 0 || (p->n_cones > 0 && !p->cones)) return PF_INVALID;
    uint8_t *owned = calloc((size_t) (model->n > 0 ? model->n : 1), 1);
    model->cones =
        calloc((size_t) (p->n_cones > 0 ? p->n_cones : 1), sizeof(PfCone));
    if (!owned || !model->cones)
    {
        free(owned);
        return PF_NO_MEMORY;
    }
    PfStatus status = PF_OK;
    for (int32_t k = 0; k < p->n_cones && status == PF_OK; ++k)
    {
        const PreFOSCone *cone = &p->cones[k];
        if (!cone_shape_valid(cone) || !cone->index)
        {
            status = PF_INVALID;
            break;
        }
        for (int32_t s = 0; s < cone->dim && status == PF_OK; ++s)
        {
            const int32_t j = cone->index[s];
            if (j < 0 || j >= model->n || owned[j])
                status = PF_INVALID;
            else if (cone->type != PREFOS_NONNEGATIVE &&
                     (!(isinf(model->col_lo[j]) && model->col_lo[j] < 0) ||
                      !(isinf(model->col_hi[j]) && model->col_hi[j] > 0)))
                status = PF_INVALID;
            else if (pf_cone_orthant(cone->type, cone->dim))
                model->col_lo[j] = pf_max(model->col_lo[j], 0.0);
            if (status == PF_OK) owned[j] = 1;
        }
        if (status == PF_OK && !pf_cone_orthant(cone->type, cone->dim))
            status = copy_cone(&model->cones[model->n_cones++], cone, true);
    }
    free(owned);
    return status;
}

static PfStatus copy_affine_cones(PfModel *model, const PreFOSProblem *p)
{
    if (p->n_affine < 0 || (p->n_affine > 0 && !p->affine)) return PF_INVALID;
    int64_t rows = 0;
    for (int32_t k = 0; k < p->n_affine; ++k)
    {
        if (!cone_shape_valid(&p->affine[k])) return PF_INVALID;
        rows += p->affine[k].dim;
    }
    if (rows != p->G.rows) return PF_INVALID;
    model->G.cols = model->n;
    model->g_coords = (int32_t) rows;
    if (rows > 0)
    {
        /* the rows of G that are not identically zero, h validated with them */
        const PreFOSSparse *G = &p->G;
        if (!p->h || G->cols != model->n || !G->row_start ||
            G->nnz != G->row_start[rows])
            return PF_INVALID;
        const PfStatus status =
            pf_csr_copy_keyed(&model->G, &model->g_coord, &model->h, (int32_t) rows,
                              model->n, G->row_start, G->col, G->val, p->h);
        if (status != PF_OK) return status;
    }
    model->affine =
        calloc((size_t) (p->n_affine > 0 ? p->n_affine : 1), sizeof(PfCone));
    if (!model->affine) return PF_NO_MEMORY;
    for (int32_t k = 0; k < p->n_affine; ++k)
        copy_cone(&model->affine[model->n_affine++], &p->affine[k], false);
    return PF_OK;
}

static PfStatus copy_objective(PfModel *model, const PreFOSProblem *p)
{
    if (!finite_scale(p->c, model->n, &model->cost_scale) || !isfinite(p->c0))
        return PF_INVALID;
    model->c = copy_doubles(p->c, model->n);
    model->c0 = p->c0;
    if (!model->c) return PF_NO_MEMORY;
    if (p->Q.rows != 0 && p->Q.rows != model->n) return PF_INVALID;
    PfStatus status = copy_sparse(&model->Q, &p->Q, model->n);
    if (status != PF_OK) return status;
    for (int32_t i = 0; i < model->Q.rows; ++i)
        for (int64_t k = model->Q.row_start[i]; k < model->Q.row_start[i + 1]; ++k)
            if (model->Q.col[k] < i) /* upper triangle only */
                return PF_INVALID;
    status = copy_sparse(&model->R, &p->R, model->n);
    if (status != PF_OK) return status;
    if (model->R.rows > 0)
    {
        if (!p->D) return PF_INVALID;
        for (int32_t r = 0; r < model->R.rows; ++r)
            if (!isfinite(p->D[r])) return PF_INVALID;
        model->D = copy_doubles(p->D, model->R.rows);
        if (!model->D) return PF_NO_MEMORY;
    }
    return PF_OK;
}

PfStatus pf_model_copy(PfModel *model, const PreFOSProblem *p)
{
    memset(model, 0, sizeof(*model));
    if (!p || p->n < 0 || p->A.rows < 0 ||
        (p->n > 0 && (!p->c || !p->col_lower || !p->col_upper)))
        return PF_INVALID;
    const int32_t m = p->A.rows;
    if (m > 0 && (!p->row_lower || !p->row_upper || !no_nan(p->row_lower, m) ||
                  !no_nan(p->row_upper, m)))
        return PF_INVALID;
    if (!no_nan(p->col_lower, p->n) || !no_nan(p->col_upper, p->n))
        return PF_INVALID;
    model->n = p->n;
    model->m = m;
    PfStatus status = copy_sparse(&model->A, &p->A, p->n);
    if (status == PF_OK)
    {
        model->A.rows = m;
        model->row_lo = copy_doubles(p->row_lower, m);
        model->row_hi = copy_doubles(p->row_upper, m);
        model->col_lo = copy_doubles(p->col_lower, p->n);
        model->col_hi = copy_doubles(p->col_upper, p->n);
        if (!model->row_lo || !model->row_hi || !model->col_lo || !model->col_hi)
            status = PF_NO_MEMORY;
    }
    if (status == PF_OK && m == 0)
    {
        free(model->A.row_start);
        model->A.row_start = calloc(1, sizeof(int64_t));
        status = model->A.row_start ? PF_OK : PF_NO_MEMORY;
    }
    if (status == PF_OK) status = copy_objective(model, p);
    if (status == PF_OK) status = copy_direct_cones(model, p);
    if (status == PF_OK) status = copy_affine_cones(model, p);
    if (status != PF_OK) pf_model_free(model);
    return status;
}

void pf_model_free(PfModel *model)
{
    pf_csr_destroy(&model->A);
    pf_csr_destroy(&model->Q);
    pf_csr_destroy(&model->R);
    pf_csr_destroy(&model->G);
    free(model->g_coord);
    free(model->row_lo);
    free(model->row_hi);
    free(model->col_lo);
    free(model->col_hi);
    free(model->c);
    free(model->D);
    free(model->h);
    for (int32_t k = 0; k < model->n_cones; ++k) free(model->cones[k].index);
    free(model->cones);
    free(model->affine);
    memset(model, 0, sizeof(*model));
}

static PreFOSSparse view_sparse(const PfCsr *csr)
{
    return (PreFOSSparse) {csr->rows,      csr->cols, csr->nnz,
                           csr->row_start, csr->col,  csr->val};
}

void pf_model_view(const PfModel *model, PreFOSProblem *view, PreFOSCone *cones)
{
    memset(view, 0, sizeof(*view));
    view->n = model->n;
    view->A = view_sparse(&model->A);
    view->row_lower = model->row_lo;
    view->row_upper = model->row_hi;
    view->col_lower = model->col_lo;
    view->col_upper = model->col_hi;
    view->c = model->c;
    view->c0 = model->c0;
    view->Q = view_sparse(&model->Q);
    view->R = view_sparse(&model->R);
    view->D = model->D;
    view->G = view_sparse(&model->G);
    view->h = model->h;
    for (int32_t k = 0; k < model->n_cones; ++k)
    {
        const PfCone *cone = &model->cones[k];
        cones[k] = (PreFOSCone) {cone->type, cone->dim, cone->order, cone->alpha,
                                 cone->index};
    }
    for (int32_t k = 0; k < model->n_affine; ++k)
    {
        const PfCone *cone = &model->affine[k];
        cones[model->n_cones + k] =
            (PreFOSCone) {cone->type, cone->dim, cone->order, cone->alpha, NULL};
    }
    view->n_cones = model->n_cones;
    view->cones = cones;
    view->n_affine = model->n_affine;
    view->affine = cones + model->n_cones;
}
