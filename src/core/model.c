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
static SpStatus copy_sparse(SpCsr *out, const SpruceSparse *in, int32_t cols,
                            SpPool *pool)
{
    memset(out, 0, sizeof(*out));
    out->cols = cols;
    if (in->rows == 0) return SP_OK;
    if (in->rows < 0 || in->cols != cols || !in->row_start ||
        in->nnz != in->row_start[in->rows])
        return SP_INVALID;
    return sp_csr_copy(out, in->rows, cols, in->row_start, in->col, in->val, pool);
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

/* The same in parts on a pool: per part, whether its values pass, and their largest
 * magnitude, the largest of the parts' being the largest of all, whatever the
 * parts. */
typedef struct
{
    const double *x;
    bool finite; /* finite_scale; else no_nan */
    bool pass[SP_POOL_MOST_PARTS];
    double largest[SP_POOL_MOST_PARTS];
} Scan;

static void scan_part(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    (void) worker;
    Scan *s = context;
    s->pass[part] = s->finite
                        ? finite_scale(s->x + begin, end - begin, &s->largest[part])
                        : no_nan(s->x + begin, end - begin);
}

static bool scan_on(const double *x, int64_t count, bool finite, double *largest,
                    SpPool *pool)
{
    Scan s = {.x = x, .finite = finite};
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, count, NULL, NULL, 0);
    sp_pool_for(pool, &ranges, scan_part, &s);
    double scale = 0.0;
    for (int32_t k = 0; k < ranges.parts; ++k)
    {
        if (!s.pass[k]) return false;
        scale = s.largest[k] > scale ? s.largest[k] : scale;
    }
    if (largest) *largest = scale;
    return true;
}

static bool finite_scale_on(const double *x, int64_t count, double *largest,
                            SpPool *pool)
{
    return pool ? scan_on(x, count, true, largest, pool)
                : finite_scale(x, count, largest);
}

static bool no_nan_on(const double *x, int64_t count, SpPool *pool)
{
    return pool ? scan_on(x, count, false, NULL, pool) : no_nan(x, count);
}

/* Whether rows [begin, end) of a CSR matrix hold only columns from their index on:
 * an upper triangle. */
static bool rows_upper(const SpCsr *csr, int64_t begin, int64_t end)
{
    for (int64_t i = begin; i < end; ++i)
        for (int64_t k = csr->row_start[i]; k < csr->row_start[i + 1]; ++k)
            if (csr->col[k] < i) return false;
    return true;
}

typedef struct
{
    const SpCsr *csr;
    bool upper[SP_POOL_MOST_PARTS];
} Upper;

static void upper_part(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) worker;
    Upper *u = context;
    u->upper[part] = rows_upper(u->csr, begin, end);
}

static bool upper_triangle(const SpCsr *csr, SpPool *pool)
{
    if (!pool) return rows_upper(csr, 0, csr->rows);
    Upper u = {.csr = csr};
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, csr->rows, sp_pool_starts, csr->row_start, 0);
    sp_pool_for(pool, &ranges, upper_part, &u);
    for (int32_t k = 0; k < ranges.parts; ++k)
        if (!u.upper[k]) return false;
    return true;
}

static bool cone_shape_valid(const SpruceCone *cone)
{
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
        case SPRUCE_SOC:
            return cone->dim >= 1;
        case SPRUCE_RSOC:
            return cone->dim >= 2;
        case SPRUCE_PSD:
            return cone->order >= 1 && (int64_t) cone->dim == (int64_t) cone->order *
                                                                  (cone->order + 1) /
                                                                  2;
        case SPRUCE_EXP:
            return cone->dim == 3;
        case SPRUCE_POW:
            return cone->dim == 3 && cone->alpha > 0.0 && cone->alpha < 1.0;
    }
    return false;
}

static SpStatus copy_cone(SpCone *dst, const SpruceCone *src, bool direct)
{
    *dst = (SpCone) {src->type, src->dim, src->order, src->alpha, NULL};
    if (!direct) return SP_OK;
    dst->index = malloc((size_t) src->dim * sizeof(int32_t));
    if (!dst->index) return SP_NO_MEMORY;
    memcpy(dst->index, src->index, (size_t) src->dim * sizeof(int32_t));
    return SP_OK;
}

/* Direct cones: valid shapes, columns in range and disjoint, and free columns except
 * in nonnegative cones. Orthants become zero lower bounds: the members of a
 * nonnegative cone keep their bounds, raised to zero, and those of the other
 * orthants, free, take the lower bound zero. */
static SpStatus copy_direct_cones(SpModel *model, const SpruceProblem *p)
{
    if (p->n_cones < 0 || (p->n_cones > 0 && !p->cones)) return SP_INVALID;
    uint8_t *owned = calloc((size_t) (model->n > 0 ? model->n : 1), 1);
    model->cones =
        calloc((size_t) (p->n_cones > 0 ? p->n_cones : 1), sizeof(SpCone));
    if (!owned || !model->cones)
    {
        free(owned);
        return SP_NO_MEMORY;
    }
    SpStatus status = SP_OK;
    for (int32_t k = 0; k < p->n_cones && status == SP_OK; ++k)
    {
        const SpruceCone *cone = &p->cones[k];
        if (!cone_shape_valid(cone) || !cone->index)
        {
            status = SP_INVALID;
            break;
        }
        for (int32_t s = 0; s < cone->dim && status == SP_OK; ++s)
        {
            const int32_t j = cone->index[s];
            if (j < 0 || j >= model->n || owned[j])
                status = SP_INVALID;
            else if (cone->type != SPRUCE_NONNEGATIVE &&
                     (!(isinf(model->col_lo[j]) && model->col_lo[j] < 0) ||
                      !(isinf(model->col_hi[j]) && model->col_hi[j] > 0)))
                status = SP_INVALID;
            else if (sp_cone_orthant(cone->type, cone->dim))
                model->col_lo[j] = sp_max(model->col_lo[j], 0.0);
            if (status == SP_OK) owned[j] = 1;
        }
        if (status == SP_OK && !sp_cone_orthant(cone->type, cone->dim))
            status = copy_cone(&model->cones[model->n_cones++], cone, true);
    }
    free(owned);
    return status;
}

static SpStatus copy_affine_cones(SpModel *model, const SpruceProblem *p,
                                  SpPool *pool)
{
    if (p->n_affine < 0 || (p->n_affine > 0 && !p->affine)) return SP_INVALID;
    int64_t rows = 0;
    for (int32_t k = 0; k < p->n_affine; ++k)
    {
        if (!cone_shape_valid(&p->affine[k])) return SP_INVALID;
        rows += p->affine[k].dim;
    }
    if (rows != p->G.rows) return SP_INVALID;
    model->G.cols = model->n;
    model->g_coords = (int32_t) rows;
    if (rows > 0)
    {
        /* the rows of G that are not identically zero, h validated with them */
        const SpruceSparse *G = &p->G;
        if (!p->h || G->cols != model->n || !G->row_start ||
            G->nnz != G->row_start[rows])
            return SP_INVALID;
        const SpStatus status =
            sp_csr_copy_keyed(&model->G, &model->g_coord, &model->h, (int32_t) rows,
                              model->n, G->row_start, G->col, G->val, p->h, pool);
        if (status != SP_OK) return status;
    }
    model->affine =
        calloc((size_t) (p->n_affine > 0 ? p->n_affine : 1), sizeof(SpCone));
    if (!model->affine) return SP_NO_MEMORY;
    for (int32_t k = 0; k < p->n_affine; ++k)
        copy_cone(&model->affine[model->n_affine++], &p->affine[k], false);
    return SP_OK;
}

static SpStatus copy_objective(SpModel *model, const SpruceProblem *p, SpPool *pool)
{
    if (!finite_scale_on(p->c, model->n, &model->cost_scale, pool) ||
        !isfinite(p->c0))
        return SP_INVALID;
    model->c = sp_pool_copy_doubles(pool, p->c, model->n);
    model->c0 = p->c0;
    if (!model->c) return SP_NO_MEMORY;
    if (p->Q.rows != 0 && p->Q.rows != model->n) return SP_INVALID;
    SpStatus status = copy_sparse(&model->Q, &p->Q, model->n, pool);
    if (status != SP_OK) return status;
    if (!upper_triangle(&model->Q, pool)) return SP_INVALID;
    status = copy_sparse(&model->R, &p->R, model->n, pool);
    if (status != SP_OK) return status;
    if (model->R.rows > 0)
    {
        if (!p->D) return SP_INVALID;
        for (int32_t r = 0; r < model->R.rows; ++r)
            if (!isfinite(p->D[r])) return SP_INVALID;
        model->D = sp_pool_copy_doubles(pool, p->D, model->R.rows);
        if (!model->D) return SP_NO_MEMORY;
    }
    return SP_OK;
}

SpStatus sp_model_copy(SpModel *model, const SpruceProblem *p)
{
    return sp_model_copy_on(model, p, NULL);
}

SpStatus sp_model_copy_on(SpModel *model, const SpruceProblem *p, SpPool *pool)
{
    memset(model, 0, sizeof(*model));
    if (!p || p->n < 0 || p->A.rows < 0 ||
        (p->n > 0 && (!p->c || !p->col_lower || !p->col_upper)))
        return SP_INVALID;
    const int32_t m = p->A.rows;
    if (m > 0 &&
        (!p->row_lower || !p->row_upper || !no_nan_on(p->row_lower, m, pool) ||
         !no_nan_on(p->row_upper, m, pool)))
        return SP_INVALID;
    if (!no_nan_on(p->col_lower, p->n, pool) || !no_nan_on(p->col_upper, p->n, pool))
        return SP_INVALID;
    model->n = p->n;
    model->m = m;
    SpStatus status = copy_sparse(&model->A, &p->A, p->n, pool);
    if (status == SP_OK)
    {
        model->A.rows = m;
        model->row_lo = sp_pool_copy_doubles(pool, p->row_lower, m);
        model->row_hi = sp_pool_copy_doubles(pool, p->row_upper, m);
        model->col_lo = sp_pool_copy_doubles(pool, p->col_lower, p->n);
        model->col_hi = sp_pool_copy_doubles(pool, p->col_upper, p->n);
        if (!model->row_lo || !model->row_hi || !model->col_lo || !model->col_hi)
            status = SP_NO_MEMORY;
    }
    if (status == SP_OK && m == 0)
    {
        free(model->A.row_start);
        model->A.row_start = calloc(1, sizeof(int64_t));
        status = model->A.row_start ? SP_OK : SP_NO_MEMORY;
    }
    if (status == SP_OK) status = copy_objective(model, p, pool);
    if (status == SP_OK) status = copy_direct_cones(model, p);
    if (status == SP_OK) status = copy_affine_cones(model, p, pool);
    if (status != SP_OK) sp_model_free(model);
    return status;
}

static void *room(int64_t count, size_t size)
{
    return malloc((size_t) (count > 0 ? count : 1) * size);
}

SpStatus sp_model_linear(SpModel *model, int32_t n, int32_t m, int64_t nnz)
{
    memset(model, 0, sizeof(*model));
    model->n = n;
    model->m = m;
    model->A = (SpCsr) {m,
                        n,
                        nnz,
                        room((int64_t) m + 1, sizeof(int64_t)),
                        room(nnz, sizeof(int32_t)),
                        room(nnz, sizeof(double))};
    model->Q.cols = model->R.cols = model->G.cols = n;
    model->row_lo = room(m, sizeof(double));
    model->row_hi = room(m, sizeof(double));
    model->col_lo = room(n, sizeof(double));
    model->col_hi = room(n, sizeof(double));
    model->c = room(n, sizeof(double));
    if (model->A.row_start && model->A.col && model->A.val && model->row_lo &&
        model->row_hi && model->col_lo && model->col_hi && model->c)
        return SP_OK;
    sp_model_free(model);
    return SP_NO_MEMORY;
}

void sp_model_free(SpModel *model)
{
    sp_csr_destroy(&model->A);
    sp_csr_destroy(&model->Q);
    sp_csr_destroy(&model->R);
    sp_csr_destroy(&model->G);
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

static SpruceSparse view_sparse(const SpCsr *csr)
{
    return (SpruceSparse) {csr->rows,      csr->cols, csr->nnz,
                           csr->row_start, csr->col,  csr->val};
}

void sp_model_view(const SpModel *model, SpruceProblem *view, SpruceCone *cones)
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
        const SpCone *cone = &model->cones[k];
        cones[k] = (SpruceCone) {cone->type, cone->dim, cone->order, cone->alpha,
                                 cone->index};
    }
    for (int32_t k = 0; k < model->n_affine; ++k)
    {
        const SpCone *cone = &model->affine[k];
        cones[model->n_cones + k] =
            (SpruceCone) {cone->type, cone->dim, cone->order, cone->alpha, NULL};
    }
    view->n_cones = model->n_cones;
    view->cones = cones;
    view->n_affine = model->n_affine;
    view->affine = cones + model->n_cones;
}
