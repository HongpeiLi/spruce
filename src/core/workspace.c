/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "workspace.h"
#include "maintain.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void *zalloc(int64_t count, size_t size)
{
    return calloc((size_t) (count > 0 ? count : 1), size);
}

static double *copy_doubles(const double *src, int64_t count)
{
    double *dst = malloc((size_t) (count > 0 ? count : 1) * sizeof(double));
    if (dst && count > 0) memcpy(dst, src, (size_t) count * sizeof(double));
    return dst;
}

/* The full symmetric pattern of Q from its upper triangle. */
static PfStatus build_q(PfMatrix *Q, const PfCsr *upper, int32_t n)
{
    const int64_t empty[1] = {0};
    if (upper->rows == 0) return pf_matrix_from_csr(Q, 0, 0, empty, NULL, NULL);
    int64_t *start = zalloc(n + 1, sizeof(int64_t));
    int64_t *fill = zalloc(n, sizeof(int64_t));
    int32_t *col = zalloc(2 * upper->nnz, sizeof(int32_t));
    double *val = zalloc(2 * upper->nnz, sizeof(double));
    PfStatus status = PF_NO_MEMORY;
    if (!start || !fill || !col || !val) goto done;
    for (int32_t i = 0; i < n; ++i)
        for (int64_t k = upper->row_start[i]; k < upper->row_start[i + 1]; ++k)
        {
            ++start[i + 1];
            start[upper->col[k] + 1] += upper->col[k] != i;
        }
    for (int32_t i = 0; i < n; ++i) start[i + 1] += start[i];
    for (int32_t i = 0; i < n; ++i)
        for (int64_t k = upper->row_start[i]; k < upper->row_start[i + 1]; ++k)
        {
            const int32_t j = upper->col[k];
            col[start[i] + fill[i]] = j;
            val[start[i] + fill[i]++] = upper->val[k];
            if (j != i)
            {
                col[start[j] + fill[j]] = i;
                val[start[j] + fill[j]++] = upper->val[k];
            }
        }
    status = pf_matrix_from_csr(Q, n, n, start, col, val);
done:
    free(start);
    free(fill);
    free(col);
    free(val);
    return status;
}

/* Columns in the factor term, an affine cone or a direct cone are left to their own
 * rules. */
static void tag_carried_columns(PfWorkspace *ws, const PfModel *model)
{
    for (int64_t k = 0; k < model->R.nnz; ++k)
        ws->col_tag[model->R.col[k]] |= PF_COL_IN_R;
    for (int64_t k = 0; k < model->G.nnz; ++k)
        ws->col_tag[model->G.col[k]] |= PF_COL_IN_G;
    for (int32_t c = 0; c < model->n_cones; ++c)
        for (int32_t s = 0; s < model->cones[c].dim; ++s)
            ws->col_tag[model->cones[c].index[s]] |= PF_COL_IN_CONE;
    for (int32_t j = 0; j < ws->Q.rows; ++j)
        if (pf_matrix_len(&ws->Q, j) > 0) ws->col_tag[j] |= PF_COL_IN_Q;
}

PfStatus pf_ws_create(PfWorkspace **out, const PfModel *model, const PfNumerics *nm,
                      struct PfTape *tape)
{
    PfWorkspace *ws = calloc(1, sizeof(PfWorkspace));
    *out = ws;
    if (!ws) return PF_NO_MEMORY;
    ws->nm = *nm;
    ws->n = ws->live_cols = model->n;
    ws->m = ws->m_input = ws->live_rows = model->m;
    ws->c0 = model->c0;
    ws->carried = model;
    ws->tape = tape;
    ws->row_lo = copy_doubles(model->row_lo, model->m);
    ws->row_hi = copy_doubles(model->row_hi, model->m);
    ws->col_lo = copy_doubles(model->col_lo, model->n);
    ws->col_hi = copy_doubles(model->col_hi, model->n);
    ws->c = copy_doubles(model->c, model->n);
    ws->row_tag = zalloc(model->m, sizeof(PfRowTag));
    ws->col_tag = zalloc(model->n, sizeof(PfColTag));
    ws->act = zalloc(model->m, sizeof(PfActivity));
    ws->locks = zalloc(model->n, sizeof(PfLocks));
    ws->mark_row = zalloc(model->m, 1);
    ws->mark_col = zalloc(model->n, 1);
    if (!ws->row_lo || !ws->row_hi || !ws->col_lo || !ws->col_hi || !ws->c ||
        !ws->row_tag || !ws->col_tag || !ws->act || !ws->locks || !ws->mark_row ||
        !ws->mark_col)
        return PF_NO_MEMORY;
    PfStatus status = pf_matrix_from_csr(
        &ws->A, model->m, model->n, model->A.row_start, model->A.col, model->A.val);
    if (status == PF_OK) status = pf_matrix_transpose(&ws->A, &ws->AT);
    if (status == PF_OK) status = build_q(&ws->Q, &model->Q, model->n);
    if (status != PF_OK) return status;
    for (int32_t i = 0; i < ws->m; ++i)
        ws->row_tag[i] = pf_row_tags(ws->row_lo[i], ws->row_hi[i]);
    for (int32_t j = 0; j < ws->n; ++j)
        ws->col_tag[j] = pf_col_bound_tags(ws->col_lo[j], ws->col_hi[j], &ws->nm);
    tag_carried_columns(ws, model);
    for (int32_t i = 0; i < ws->m; ++i)
    {
        pf_ws_refresh_activity(ws, i);
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        const double *vals = pf_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < pf_matrix_len(&ws->A, i); ++k)
            pf_lock_update(&ws->locks[cols[k]], vals[k], ws->row_tag[i], +1);
    }
    return PF_OK;
}

void pf_ws_destroy(PfWorkspace *ws)
{
    if (!ws) return;
    pf_matrix_destroy(&ws->A);
    pf_matrix_destroy(&ws->AT);
    pf_matrix_destroy(&ws->Q);
    pf_changes_free(&ws->changes);
    free(ws->row_lo);
    free(ws->row_hi);
    free(ws->row_tag);
    free(ws->col_lo);
    free(ws->col_hi);
    free(ws->col_tag);
    free(ws->c);
    free(ws->act);
    free(ws->locks);
    free(ws->mark_row);
    free(ws->mark_col);
    pf_int_free(&ws->merge_cols);
    pf_dbl_free(&ws->merge_vals);
    free(ws);
}

/* ---- Emission ----------------------------------------------------------- */

/* Upper triangle of the live part of Q, renumbered. */
static PfStatus emit_q(const PfWorkspace *ws, const int32_t *col_map, int32_t n,
                       PfCsr *out)
{
    memset(out, 0, sizeof(*out));
    if (ws->Q.rows == 0) return PF_OK;
    out->rows = out->cols = n;
    out->row_start = zalloc(n + 1, sizeof(int64_t));
    if (!out->row_start) return PF_NO_MEMORY;
    for (int32_t i = 0; i < ws->n; ++i)
        if (col_map[i] >= 0)
            for (int64_t p = ws->Q.span[i].start; p < ws->Q.span[i].end; ++p)
                out->row_start[col_map[i] + 1] += ws->Q.col[p] >= i;
    for (int32_t r = 0; r < n; ++r) out->row_start[r + 1] += out->row_start[r];
    out->nnz = out->row_start[n];
    out->col = zalloc(out->nnz, sizeof(int32_t));
    out->val = zalloc(out->nnz, sizeof(double));
    if (!out->col || !out->val) return PF_NO_MEMORY;
    for (int32_t i = 0; i < ws->n; ++i)
    {
        if (col_map[i] < 0) continue;
        int64_t at = out->row_start[col_map[i]];
        for (int64_t p = ws->Q.span[i].start; p < ws->Q.span[i].end; ++p)
            if (ws->Q.col[p] >= i)
            {
                out->col[at] = col_map[ws->Q.col[p]];
                out->val[at++] = ws->Q.val[p];
            }
    }
    return PF_OK;
}

/* A carried matrix with its columns renumbered; carried columns are never removed.
 */
static PfStatus emit_carried(const PfCsr *in, const int32_t *col_map, int32_t n,
                             PfCsr *out)
{
    *out = (PfCsr) {in->rows, n, in->nnz, NULL, NULL, NULL};
    if (in->rows == 0) return PF_OK;
    out->row_start = zalloc(in->rows + 1, sizeof(int64_t));
    out->col = zalloc(in->nnz, sizeof(int32_t));
    out->val = copy_doubles(in->val, in->nnz);
    if (!out->row_start || !out->col || !out->val) return PF_NO_MEMORY;
    memcpy(out->row_start, in->row_start, (size_t) (in->rows + 1) * sizeof(int64_t));
    for (int64_t k = 0; k < in->nnz; ++k) out->col[k] = col_map[in->col[k]];
    return PF_OK;
}

static PfStatus emit_cones(const PfCone *in, int32_t count, const int32_t *col_map,
                           PfCone **out)
{
    *out = zalloc(count, sizeof(PfCone));
    if (!*out) return PF_NO_MEMORY;
    for (int32_t k = 0; k < count; ++k)
    {
        (*out)[k] = in[k];
        (*out)[k].index = NULL;
        if (!in[k].index) continue;
        (*out)[k].index = malloc((size_t) in[k].dim * sizeof(int32_t));
        if (!(*out)[k].index) return PF_NO_MEMORY;
        for (int32_t s = 0; s < in[k].dim; ++s)
            (*out)[k].index[s] = col_map[in[k].index[s]];
    }
    return PF_OK;
}

static PfStatus emit_carried_data(const PfWorkspace *ws, const int32_t *col_map,
                                  PfModel *out)
{
    const PfModel *carried = ws->carried;
    PfStatus status = emit_carried(&carried->R, col_map, out->n, &out->R);
    if (status == PF_OK && carried->R.rows > 0)
        status = (out->D = copy_doubles(carried->D, carried->R.rows)) ? PF_OK
                                                                      : PF_NO_MEMORY;
    if (status == PF_OK)
        status = emit_carried(&carried->G, col_map, out->n, &out->G);
    if (status == PF_OK && carried->G.rows > 0)
        status = (out->h = copy_doubles(carried->h, carried->G.rows)) ? PF_OK
                                                                      : PF_NO_MEMORY;
    if (status == PF_OK)
        status = emit_cones(carried->cones, carried->n_cones, col_map, &out->cones);
    out->n_cones = out->cones ? carried->n_cones : 0;
    if (status == PF_OK)
        status =
            emit_cones(carried->affine, carried->n_affine, col_map, &out->affine);
    out->n_affine = out->affine ? carried->n_affine : 0;
    return status;
}

PfStatus pf_ws_emit(const PfWorkspace *ws, PfModel *out, int32_t **col_of,
                    int32_t **row_of)
{
    memset(out, 0, sizeof(*out));
    int32_t *col_map = zalloc(ws->n, sizeof(int32_t));
    int32_t *row_map = zalloc(ws->m, sizeof(int32_t));
    *col_of = zalloc(ws->live_cols, sizeof(int32_t));
    *row_of = zalloc(ws->live_rows, sizeof(int32_t));
    PfStatus status = PF_NO_MEMORY;
    if (!col_map || !row_map || !*col_of || !*row_of) goto done;
    for (int32_t j = 0; j < ws->n; ++j)
    {
        col_map[j] = pf_ws_col_live(ws, j) ? out->n : -1;
        if (col_map[j] >= 0) (*col_of)[out->n++] = j;
    }
    for (int32_t i = 0; i < ws->m; ++i)
    {
        row_map[i] = pf_ws_row_live(ws, i) ? out->m : -1;
        if (row_map[i] >= 0) (*row_of)[out->m++] = i;
    }
    out->row_lo = zalloc(out->m, sizeof(double));
    out->row_hi = zalloc(out->m, sizeof(double));
    out->col_lo = zalloc(out->n, sizeof(double));
    out->col_hi = zalloc(out->n, sizeof(double));
    out->c = zalloc(out->n, sizeof(double));
    if (!out->row_lo || !out->row_hi || !out->col_lo || !out->col_hi || !out->c)
        goto done;
    for (int32_t r = 0; r < out->m; ++r)
    {
        out->row_lo[r] = ws->row_lo[(*row_of)[r]];
        out->row_hi[r] = ws->row_hi[(*row_of)[r]];
    }
    for (int32_t k = 0; k < out->n; ++k)
    {
        const int32_t j = (*col_of)[k];
        out->col_lo[k] = ws->col_lo[j];
        out->col_hi[k] = ws->col_hi[j];
        out->c[k] = ws->c[j];
    }
    out->c0 = ws->c0;
    status = pf_matrix_to_csr(&ws->A, row_map, out->m, col_map, out->n, &out->A);
    if (status == PF_OK) status = emit_q(ws, col_map, out->n, &out->Q);
    if (status == PF_OK) status = emit_carried_data(ws, col_map, out);
done:
    free(col_map);
    free(row_map);
    if (status != PF_OK)
    {
        pf_model_free(out);
        free(*col_of);
        free(*row_of);
        *col_of = *row_of = NULL;
    }
    return status;
}

/* ---- Checking ----------------------------------------------------------- */

static bool activity_matches(const PfWorkspace *ws, int32_t i)
{
    const PfActivity have = ws->act[i], exact = pf_activity_exact(ws, i);
    const double tol = 1e-9 * (1.0 + fabs(exact.min) + fabs(exact.max));
    return have.inf_min == exact.inf_min && have.inf_max == exact.inf_max &&
           fabs(have.min - exact.min) <= tol && fabs(have.max - exact.max) <= tol;
}

bool pf_ws_check(const PfWorkspace *ws)
{
    if (!pf_matrix_check(&ws->A) || !pf_matrix_check(&ws->AT) ||
        !pf_matrix_check(&ws->Q) || ws->A.nnz != ws->AT.nnz)
        return false;
    PfLocks *locks = zalloc(ws->n, sizeof(PfLocks));
    if (!locks) return false;
    bool ok = true;
    for (int32_t i = 0; i < ws->m && ok; ++i)
    {
        const bool live = pf_ws_row_live(ws, i);
        ok = live || pf_matrix_len(&ws->A, i) == 0;
        for (int64_t p = ws->A.span[i].start; p < ws->A.span[i].end && ok; ++p)
        {
            const int32_t j = ws->A.col[p];
            ok = pf_ws_col_live(ws, j) &&
                 pf_matrix_get(&ws->AT, j, i) == ws->A.val[p];
            pf_lock_update(&locks[j], ws->A.val[p], ws->row_tag[i], +1);
        }
        ok = ok && (!live || activity_matches(ws, i));
    }
    for (int32_t j = 0; j < ws->n && ok; ++j)
        ok = (pf_ws_col_live(ws, j) || pf_matrix_len(&ws->AT, j) == 0) &&
             (!pf_ws_col_live(ws, j) || (locks[j].up == ws->locks[j].up &&
                                         locks[j].down == ws->locks[j].down));
    free(locks);
    return ok;
}
