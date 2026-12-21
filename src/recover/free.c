/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Exact free stationarity.
 *
 * dy is the least-norm least-squares solution of A_EF' dy = -r_F, A_EF the rows E
 * that hold an entry of F, on the columns F: dy = -(A_EF')^+ r_F. E is the equality
 * rows and the inequality rows the solver's x meets, within the request's tolerance:
 * an inactive row's y is complementary to its slack and stays. CGLS from
 * dy = 0 finds it: its iterates stay in the range of A_EF, so it converges to the
 * least-norm solution without a shift, also when A_EF is rank-deficient or r_F lies
 * outside the range of A_EF'. It takes products with A_EF and its transpose only,
 * O(nnz) each, and no factorization. */

#include "free.h"

#include "core/clock.h"
#include "core/numerics.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- Building ------------------------------------------------------------------
 */

static SpStatus csr_begin(SpCsr *M, int32_t rows, int32_t cols)
{
    M->rows = rows;
    M->cols = cols;
    M->row_start = calloc((size_t) rows + 1, sizeof(int64_t));
    return M->row_start ? SP_OK : SP_NO_MEMORY;
}

/* Turns the row lengths in row_start[1..rows] into offsets and allocates the
 * entries. */
static SpStatus csr_shape(SpCsr *M)
{
    for (int32_t i = 0; i < M->rows; ++i) M->row_start[i + 1] += M->row_start[i];
    M->nnz = M->row_start[M->rows];
    const size_t room = (size_t) (M->nnz > 0 ? M->nnz : 1);
    M->col = malloc(room * sizeof(int32_t));
    M->val = malloc(room * sizeof(double));
    return M->col && M->val ? SP_OK : SP_NO_MEMORY;
}

/* A cursor per row, at the row's start. */
static int64_t *csr_cursor(const SpCsr *M)
{
    int64_t *at = malloc((size_t) (M->rows > 0 ? M->rows : 1) * sizeof(int64_t));
    if (at) memcpy(at, M->row_start, (size_t) M->rows * sizeof(int64_t));
    return at;
}

static void csr_put(SpCsr *M, int64_t *at, int32_t row, int32_t col, double val)
{
    M->col[at[row]] = col;
    M->val[at[row]++] = val;
}

/* pos[j]: the place of column j in F, or -1. Returns |F|. A column of G is one with
 * an entry in a stored row of G: the rows the model keeps hold every entry, whatever
 * coordinates they stand for (SpModel.g_coord), so the pattern is all that is read.
 */
static int32_t mark_free(const SpModel *m, int32_t *pos)
{
    for (int32_t j = 0; j < m->n; ++j)
        pos[j] = !sp_finite(m->col_lo[j]) && !sp_finite(m->col_hi[j]) ? 0 : -1;
    for (int32_t k = 0; k < m->n_cones; ++k)
        for (int32_t t = 0; t < m->cones[k].dim; ++t) pos[m->cones[k].index[t]] = -1;
    for (int32_t r = 0; r < m->G.rows; ++r)
        for (int64_t e = m->G.row_start[r]; e < m->G.row_start[r + 1]; ++e)
            pos[m->G.col[e]] = -1;
    int32_t count = 0;
    for (int32_t j = 0; j < m->n; ++j)
        if (pos[j] >= 0) pos[j] = count++;
    return count;
}

static SpStatus gather_columns(SpFreeSystem *s, const SpModel *m, const int32_t *pos)
{
    s->column = malloc((size_t) s->n_free * sizeof(int32_t));
    s->cost = malloc((size_t) s->n_free * sizeof(double));
    if (!s->column || !s->cost) return SP_NO_MEMORY;
    for (int32_t j = 0; j < m->n; ++j)
        if (pos[j] >= 0)
        {
            s->column[pos[j]] = j;
            s->cost[pos[j]] = m->c[j];
        }
    return SP_OK;
}

/* The rows of Q of F, both triangles, from Q's upper triangle. */
static SpStatus gather_hessian(SpFreeSystem *s, const SpModel *m, const int32_t *pos)
{
    SpCsr *H = &s->hessian;
    const SpCsr *Q = &m->Q;
    if (csr_begin(H, s->n_free, m->n) != SP_OK) return SP_NO_MEMORY;
    for (int32_t i = 0; i < Q->rows; ++i)
        for (int64_t k = Q->row_start[i]; k < Q->row_start[i + 1]; ++k)
        {
            if (pos[i] >= 0) ++H->row_start[pos[i] + 1];
            if (Q->col[k] != i && pos[Q->col[k]] >= 0)
                ++H->row_start[pos[Q->col[k]] + 1];
        }
    int64_t *at = NULL;
    if (csr_shape(H) != SP_OK || !(at = csr_cursor(H))) return SP_NO_MEMORY;
    for (int32_t i = 0; i < Q->rows; ++i)
        for (int64_t k = Q->row_start[i]; k < Q->row_start[i + 1]; ++k)
        {
            const int32_t j = Q->col[k];
            if (pos[i] >= 0) csr_put(H, at, pos[i], j, Q->val[k]);
            if (j != i && pos[j] >= 0) csr_put(H, at, pos[j], i, Q->val[k]);
        }
    free(at);
    return SP_OK;
}

/* The columns of R of F, as rows. */
static SpStatus gather_factor(SpFreeSystem *s, const SpModel *m, const int32_t *pos)
{
    SpCsr *F = &s->factor;
    const SpCsr *R = &m->R;
    if (csr_begin(F, s->n_free, R->rows) != SP_OK) return SP_NO_MEMORY;
    for (int32_t t = 0; t < R->rows; ++t)
        for (int64_t k = R->row_start[t]; k < R->row_start[t + 1]; ++k)
            if (pos[R->col[k]] >= 0) ++F->row_start[pos[R->col[k]] + 1];
    int64_t *at = NULL;
    if (csr_shape(F) != SP_OK || !(at = csr_cursor(F))) return SP_NO_MEMORY;
    for (int32_t t = 0; t < R->rows; ++t)
        for (int64_t k = R->row_start[t]; k < R->row_start[t + 1]; ++k)
            if (pos[R->col[k]] >= 0) csr_put(F, at, pos[R->col[k]], t, R->val[k]);
    free(at);
    return SP_OK;
}

/* The rows of A with an entry in F, equality rows first, and A on them and F. */
static SpStatus gather_rows(SpFreeSystem *s, const SpModel *m, const int32_t *pos)
{
    const SpCsr *A = &m->A;
    unsigned char *kind = calloc((size_t) (m->m > 0 ? m->m : 1), 1);
    if (!kind) return SP_NO_MEMORY;
    for (int32_t i = 0; i < m->m; ++i)
        for (int64_t k = A->row_start[i]; k < A->row_start[i + 1] && !kind[i]; ++k)
            if (pos[A->col[k]] >= 0)
            {
                const bool equal =
                    sp_finite(m->row_lo[i]) && m->row_lo[i] == m->row_hi[i];
                kind[i] = equal ? 1 : 2;
                ++s->n_rows;
                s->n_equal += equal;
            }
    const size_t rows = (size_t) (s->n_rows > 0 ? s->n_rows : 1);
    s->row = malloc(rows * sizeof(int32_t));
    s->lower = malloc(rows * sizeof(double));
    s->upper = malloc(rows * sizeof(double));
    if (!s->row || !s->lower || !s->upper ||
        csr_begin(&s->part, s->n_rows, s->n_free) != SP_OK)
    {
        free(kind);
        return SP_NO_MEMORY;
    }
    int32_t equal = 0, other = s->n_equal;
    for (int32_t i = 0; i < m->m; ++i)
        if (kind[i]) s->row[kind[i] == 1 ? equal++ : other++] = i;
    free(kind);
    for (int32_t l = 0; l < s->n_rows; ++l)
    {
        s->lower[l] = m->row_lo[s->row[l]];
        s->upper[l] = m->row_hi[s->row[l]];
    }
    SpCsr *P = &s->part;
    for (int32_t l = 0; l < s->n_rows; ++l)
        for (int64_t k = A->row_start[s->row[l]]; k < A->row_start[s->row[l] + 1];
             ++k)
            P->row_start[l + 1] += pos[A->col[k]] >= 0;
    if (csr_shape(P) != SP_OK) return SP_NO_MEMORY;
    int64_t e = 0;
    for (int32_t l = 0; l < s->n_rows; ++l)
        for (int64_t k = A->row_start[s->row[l]]; k < A->row_start[s->row[l] + 1];
             ++k)
            if (pos[A->col[k]] >= 0)
            {
                P->col[e] = pos[A->col[k]];
                P->val[e++] = A->val[k];
            }
    return SP_OK;
}

/* A on the rows of F and the columns outside F, numbered by `map`. */
static SpStatus gather_rest(SpFreeSystem *s, const SpModel *m, const int32_t *pos,
                            int32_t *map)
{
    const SpCsr *A = &m->A;
    for (int32_t j = 0; j < m->n; ++j) map[j] = -1;
    for (int32_t l = 0; l < s->n_rows; ++l)
        for (int64_t k = A->row_start[s->row[l]]; k < A->row_start[s->row[l] + 1];
             ++k)
            if (pos[A->col[k]] < 0) map[A->col[k]] = 0;
    for (int32_t j = 0; j < m->n; ++j)
        if (map[j] >= 0) map[j] = s->n_touched++;
    s->touched =
        malloc((size_t) (s->n_touched > 0 ? s->n_touched : 1) * sizeof(int32_t));
    if (!s->touched || csr_begin(&s->rest, s->n_rows, s->n_touched) != SP_OK)
        return SP_NO_MEMORY;
    for (int32_t j = 0; j < m->n; ++j)
        if (map[j] >= 0) s->touched[map[j]] = j;
    SpCsr *T = &s->rest;
    for (int32_t l = 0; l < s->n_rows; ++l)
        for (int64_t k = A->row_start[s->row[l]]; k < A->row_start[s->row[l] + 1];
             ++k)
            T->row_start[l + 1] += pos[A->col[k]] < 0;
    if (csr_shape(T) != SP_OK) return SP_NO_MEMORY;
    int64_t e = 0;
    for (int32_t l = 0; l < s->n_rows; ++l)
        for (int64_t k = A->row_start[s->row[l]]; k < A->row_start[s->row[l] + 1];
             ++k)
            if (pos[A->col[k]] < 0)
            {
                T->col[e] = map[A->col[k]];
                T->val[e++] = A->val[k];
            }
    return SP_OK;
}

/* The direct cones of the touched columns: each column's group and the cones'
 * members. `map` has room for the model's columns. */
static SpStatus gather_cones(SpFreeSystem *s, const SpModel *m, int32_t *map)
{
    s->group =
        malloc((size_t) (s->n_touched > 0 ? s->n_touched : 1) * sizeof(int32_t));
    int32_t *local =
        malloc((size_t) (m->n_cones > 0 ? m->n_cones : 1) * sizeof(int32_t));
    int32_t *model =
        malloc((size_t) (m->n_cones > 0 ? m->n_cones : 1) * sizeof(int32_t));
    SpStatus status = s->group && local && model ? SP_OK : SP_NO_MEMORY;
    if (status == SP_OK)
    {
        for (int32_t j = 0; j < m->n; ++j) map[j] = -1;
        for (int32_t k = 0; k < m->n_cones; ++k)
        {
            local[k] = -1;
            for (int32_t t = 0; t < m->cones[k].dim; ++t)
                map[m->cones[k].index[t]] = k;
        }
        for (int32_t t = 0; t < s->n_touched; ++t)
        {
            const int32_t k = map[s->touched[t]];
            if (k >= 0 && local[k] < 0) model[local[k] = s->n_cones++] = k;
            s->group[t] = k >= 0 ? local[k] : -1;
        }
        s->cone_start = calloc((size_t) s->n_cones + 1, sizeof(int64_t));
        if (!s->cone_start) status = SP_NO_MEMORY;
    }
    for (int32_t c = 0; status == SP_OK && c < s->n_cones; ++c)
        s->cone_start[c + 1] = s->cone_start[c] + m->cones[model[c]].dim;
    if (status == SP_OK)
    {
        const int64_t members = s->cone_start[s->n_cones];
        s->member = malloc((size_t) (members > 0 ? members : 1) * sizeof(int32_t));
        if (!s->member) status = SP_NO_MEMORY;
    }
    for (int32_t c = 0; status == SP_OK && c < s->n_cones; ++c)
        memcpy(s->member + s->cone_start[c], m->cones[model[c]].index,
               (size_t) m->cones[model[c]].dim * sizeof(int32_t));
    free(local);
    free(model);
    return status;
}

SpStatus sp_free_build(SpFreeSystem *s, const SpModel *m)
{
    memset(s, 0, sizeof(*s));
    if (m->n == 0) return SP_OK;
    int32_t *pos = malloc((size_t) m->n * sizeof(int32_t));
    int32_t *map = malloc((size_t) m->n * sizeof(int32_t));
    SpStatus status = pos && map ? SP_OK : SP_NO_MEMORY;
    if (status == SP_OK) s->n_free = mark_free(m, pos);
    if (status == SP_OK && s->n_free > 0)
    {
        status = gather_columns(s, m, pos);
        if (status == SP_OK) status = gather_hessian(s, m, pos);
        if (status == SP_OK) status = gather_factor(s, m, pos);
        if (status == SP_OK) status = gather_rows(s, m, pos);
        if (status == SP_OK) status = gather_rest(s, m, pos, map);
        if (status == SP_OK) status = gather_cones(s, m, map);
    }
    free(pos);
    free(map);
    if (status != SP_OK) sp_free_destroy(s);
    return status;
}

void sp_free_destroy(SpFreeSystem *s)
{
    free(s->column);
    free(s->cost);
    sp_csr_destroy(&s->hessian);
    sp_csr_destroy(&s->factor);
    free(s->row);
    free(s->lower);
    free(s->upper);
    sp_csr_destroy(&s->part);
    sp_csr_destroy(&s->rest);
    free(s->touched);
    free(s->group);
    free(s->cone_start);
    free(s->member);
    memset(s, 0, sizeof(*s));
}

/* ---- Correcting ----------------------------------------------------------------
 */

static double max_abs(const double *v, int64_t n)
{
    double largest = 0.0;
    for (int64_t k = 0; k < n; ++k) largest = sp_max(largest, fabs(v[k]));
    return largest;
}

static double dot(const double *a, const double *b, int64_t n)
{
    double sum = 0.0;
    for (int64_t k = 0; k < n; ++k) sum += a[k] * b[k];
    return sum;
}

/* g = c_F + (Qx)_F + (R'u)_F with u = D(Rx), and the magnitude of its terms. */
static void gradient(const SpFreeSystem *s, const double *x, const double *u,
                     double *g, double *size)
{
    const SpCsr *H = &s->hessian, *F = &s->factor;
    for (int32_t f = 0; f < s->n_free; ++f)
    {
        double sum = s->cost[f], magnitude = fabs(s->cost[f]);
        for (int64_t k = H->row_start[f]; k < H->row_start[f + 1]; ++k)
        {
            const double term = H->val[k] * x[H->col[k]];
            sum += term;
            magnitude += fabs(term);
        }
        for (int64_t k = F->row_start[f]; u && k < F->row_start[f + 1]; ++k)
        {
            const double term = F->val[k] * u[F->col[k]];
            sum += term;
            magnitude += fabs(term);
        }
        g[f] = sum;
        size[f] = magnitude;
    }
}

/* r = g + (A'y)_F over every row with an entry in F, plus (A_EF'dy) when dy is given
 * (on the rows `use`, |use| = ne), adding the magnitudes of the terms of y to `size`
 * when it is given. */
static void residual(const SpFreeSystem *s, const double *g, const double *y,
                     const double *dy, const int32_t *use, int32_t ne, double *r,
                     double *size)
{
    const SpCsr *P = &s->part;
    memcpy(r, g, (size_t) s->n_free * sizeof(double));
    for (int32_t l = 0; l < s->n_rows; ++l)
        for (int64_t k = P->row_start[l]; k < P->row_start[l + 1]; ++k)
        {
            const double term = P->val[k] * y[s->row[l]];
            r[P->col[k]] += term;
            if (size) size[P->col[k]] += fabs(term);
        }
    for (int32_t i = 0; dy && i < ne; ++i)
        for (int64_t k = P->row_start[use[i]]; k < P->row_start[use[i] + 1]; ++k)
            r[P->col[k]] += P->val[k] * dy[i];
}

/* The rows of E: the equality rows of F, and its inequality rows whose activity at x
 * is within `tolerance` of a side at the side's scale, or beyond it. Returns |E|. */
static int32_t active_rows(const SpFreeSystem *s, const double *x, double tolerance,
                           int32_t *use)
{
    const SpCsr *P = &s->part, *T = &s->rest;
    int32_t ne = 0;
    for (int32_t l = 0; l < s->n_rows; ++l)
    {
        if (l < s->n_equal)
        {
            use[ne++] = l;
            continue;
        }
        double ax = 0.0;
        for (int64_t k = P->row_start[l]; k < P->row_start[l + 1]; ++k)
            ax += P->val[k] * x[s->column[P->col[k]]];
        for (int64_t k = T->row_start[l]; k < T->row_start[l + 1]; ++k)
            ax += T->val[k] * x[s->touched[T->col[k]]];
        const double lo = s->lower[l], hi = s->upper[l];
        if ((sp_finite(lo) && ax <= lo + tolerance * sp_max(1.0, fabs(lo))) ||
            (sp_finite(hi) && ax >= hi - tolerance * sp_max(1.0, fabs(hi))))
            use[ne++] = l;
    }
    return ne;
}

/* out = A_EF' v (|F|) and back = A_EF w (|E|). */
static void forward(const SpFreeSystem *s, const int32_t *use, int32_t ne,
                    const double *v, double *out)
{
    const SpCsr *P = &s->part;
    memset(out, 0, (size_t) s->n_free * sizeof(double));
    for (int32_t i = 0; i < ne; ++i)
        for (int64_t k = P->row_start[use[i]]; k < P->row_start[use[i] + 1]; ++k)
            out[P->col[k]] += P->val[k] * v[i];
}

static void backward(const SpFreeSystem *s, const int32_t *use, int32_t ne,
                     const double *w, double *out)
{
    const SpCsr *P = &s->part;
    for (int32_t i = 0; i < ne; ++i)
    {
        double sum = 0.0;
        for (int64_t k = P->row_start[use[i]]; k < P->row_start[use[i] + 1]; ++k)
            sum += P->val[k] * w[P->col[k]];
        out[i] = sum;
    }
}

/* CGLS for min ||A_EF' dy + r|| from dy = 0, with work vectors e, q (|F|) and t,
 * p (|E|). Returns its iterations. It stops when every residual of F is within eta
 * (nm.free_residual) of the magnitude of the largest terms of a residual (exact to
 * the rounding of the residual itself), when the residual is orthogonal to the
 * range of A_EF' within eta (the least-squares solution of an inconsistent system),
 * or after 2 min(|F|, |E|) + nm.free_extra iterations, at most nm.free_iterations.
 * In exact arithmetic it ends within rank(A_EF). */
static int32_t cgls(const SpFreeSystem *s, const SpNumerics *nm, const int32_t *use,
                    int32_t ne, const double *r, double scale, double *dy, double *e,
                    double *q, double *t, double *p)
{
    const int32_t nf = s->n_free;
    double frobenius = 0.0;
    for (int32_t i = 0; i < ne; ++i)
        for (int64_t k = s->part.row_start[use[i]];
             k < s->part.row_start[use[i] + 1]; ++k)
            frobenius += s->part.val[k] * s->part.val[k];
    for (int32_t f = 0; f < nf; ++f) e[f] = -r[f];
    memset(dy, 0, (size_t) ne * sizeof(double));
    backward(s, use, ne, e, t);
    memcpy(p, t, (size_t) ne * sizeof(double));
    double gamma = dot(t, t, ne);
    const double eta = nm->free_residual;
    const int64_t bound = 2 * (int64_t) (nf < ne ? nf : ne) + nm->free_extra;
    const int32_t limit =
        (int32_t) (bound < nm->free_iterations ? bound : nm->free_iterations);
    int32_t k = 0;
    for (; k < limit; ++k)
    {
        if (max_abs(e, nf) <= eta * scale ||
            sqrt(gamma) <= eta * sqrt(frobenius * dot(e, e, nf)))
            break;
        forward(s, use, ne, p, q);
        const double qq = dot(q, q, nf);
        if (!(qq > 0.0)) break;
        const double alpha = gamma / qq;
        for (int32_t i = 0; i < ne; ++i) dy[i] += alpha * p[i];
        for (int32_t f = 0; f < nf; ++f) e[f] -= alpha * q[f];
        backward(s, use, ne, e, t);
        const double next = dot(t, t, ne);
        const double beta = next / gamma;
        gamma = next;
        for (int32_t i = 0; i < ne; ++i) p[i] = t[i] + beta * p[i];
    }
    return k;
}

/* dz = -A_E'dy on the touched columns, and the largest move relative to its scale:
 * |dz_j| / max(1, |z_j|) for a column outside the direct cones, ||dz_K||_2 /
 * max(1, max |z_K|) for a cone (sums: |n_cones| work entries), and |dy_i| /
 * max(1, |y_i|) for an inequality row, whose y has a sign as a bounded column's z.
 */
static double moves(const SpFreeSystem *s, const int32_t *use, int32_t ne,
                    const double *dy, const double *y, const double *z, double *dz,
                    double *sums)
{
    const SpCsr *T = &s->rest;
    memset(dz, 0, (size_t) s->n_touched * sizeof(double));
    memset(sums, 0, (size_t) s->n_cones * sizeof(double));
    double worst = 0.0;
    for (int32_t i = 0; i < ne; ++i)
    {
        for (int64_t k = T->row_start[use[i]]; k < T->row_start[use[i] + 1]; ++k)
            dz[T->col[k]] -= T->val[k] * dy[i];
        if (use[i] >= s->n_equal)
            worst =
                sp_max(worst, fabs(dy[i]) / sp_max(1.0, fabs(y[s->row[use[i]]])));
    }
    for (int32_t t = 0; t < s->n_touched; ++t)
    {
        if (s->group[t] >= 0)
            sums[s->group[t]] += dz[t] * dz[t];
        else
            worst = sp_max(worst, fabs(dz[t]) / sp_max(1.0, fabs(z[s->touched[t]])));
    }
    for (int32_t c = 0; c < s->n_cones; ++c)
    {
        double scale = 1.0;
        for (int64_t k = s->cone_start[c]; k < s->cone_start[c + 1]; ++k)
            scale = sp_max(scale, fabs(z[s->member[k]]));
        worst = sp_max(worst, sqrt(sums[c]) / scale);
    }
    return worst;
}

/* u = D(Rx) over the rows of R. */
static void factor_point(const SpCsr *R, const double *D, const double *x, double *u)
{
    for (int32_t t = 0; t < R->rows; ++t)
    {
        double rx = 0.0;
        for (int64_t k = R->row_start[t]; k < R->row_start[t + 1]; ++k)
            rx += R->val[k] * x[R->col[k]];
        u[t] = D[t] * rx;
    }
}

/* The solve and its verdict on a point whose residual r (magnitudes `size`) is
 * known, on the rows `use` (|use| = ne); applies dy and dz when they pass. `w` holds
 * the work vectors. */
static void correct(const SpFreeSystem *s, const SpNumerics *nm, const int32_t *use,
                    int32_t ne, const double *g, double *r, const double *size,
                    double tolerance, double *y, double *z, double *w,
                    SpruceFreeReport *report)
{
    const int32_t nf = s->n_free;
    double *dy = w, *e = dy + ne, *q = e + nf, *t = q + nf, *p = t + ne;
    double *dz = p + ne, *sums = dz + s->n_touched;
    report->iterations = cgls(s, nm, use, ne, r, max_abs(size, nf), dy, e, q, t, p);
    residual(s, g, y, dy, use, ne, r, NULL);
    report->residual_after = max_abs(r, nf);
    report->step = max_abs(dy, ne);
    if (!(report->residual_after < report->residual)) return; /* nothing gained */
    report->move = moves(s, use, ne, dy, y, z, dz, sums);
    if (!(report->move <= tolerance))
    {
        report->refused = 1;
        return;
    }
    for (int32_t i = 0; i < ne; ++i) y[s->row[use[i]]] += dy[i];
    for (int32_t k = 0; k < s->n_touched; ++k) z[s->touched[k]] += dz[k];
    for (int32_t f = 0; f < nf; ++f) z[s->column[f]] = 0.0;
    report->applied = 1;
}

SpStatus sp_free_correct(const SpFreeSystem *s, const SpNumerics *nm, const SpCsr *R,
                         const double *D, const double *x, double tolerance,
                         double *y, double *z, SpruceFreeReport *out)
{
    const double start = sp_seconds();
    SpruceFreeReport report = {0};
    report.columns = s->n_free;
    const int32_t nf = s->n_free, nr = s->n_rows;
    /* g, size, r, u, then the solve's dy, e, q, t, p, dz and sums */
    const int64_t room = 5 * (int64_t) nf + 3 * (int64_t) nr + s->n_touched +
                         s->n_cones + (s->factor.nnz > 0 ? R->rows : 0);
    double *work = nf > 0 ? malloc((size_t) room * sizeof(double)) : NULL;
    int32_t *use =
        nf > 0 ? malloc((size_t) (nr > 0 ? nr : 1) * sizeof(int32_t)) : NULL;
    if (nf > 0 && (!work || !use))
    {
        free(work);
        free(use);
        return SP_NO_MEMORY;
    }
    if (nf > 0)
    {
        const int32_t ne = active_rows(s, x, tolerance, use);
        report.rows = ne;
        double *g = work, *size = g + nf, *r = size + nf;
        double *u = s->factor.nnz > 0 ? r + nf : NULL;
        if (u) factor_point(R, D, x, u);
        gradient(s, x, u, g, size);
        residual(s, g, y, NULL, use, 0, r, size);
        report.residual = report.residual_after = max_abs(r, nf);
        /* the solve's vectors follow u */
        double *rest = r + nf + (u ? R->rows : 0);
        if (ne > 0 && report.residual > 0.0)
            correct(s, nm, use, ne, g, r, size, tolerance, y, z, rest, &report);
    }
    free(work);
    free(use);
    report.seconds = sp_seconds() - start;
    if (out) *out = report;
    return SP_OK;
}
