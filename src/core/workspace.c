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

/* The vectors: copies of the model's data, and the derived state, which the passes
 * below fill. */
static PfStatus allocate_vectors(PfWorkspace *ws, const PfModel *model)
{
    ws->row_lo = copy_doubles(model->row_lo, model->m);
    ws->row_hi = copy_doubles(model->row_hi, model->m);
    ws->col_lo = copy_doubles(model->col_lo, model->n);
    ws->col_hi = copy_doubles(model->col_hi, model->n);
    ws->c = copy_doubles(model->c, model->n);
    ws->row_tag = zalloc(model->m, sizeof(PfRowTag));
    ws->col_tag = zalloc(model->n, sizeof(PfColTag));
    ws->act = zalloc(model->m, sizeof(PfActivity));
    ws->locks = zalloc(model->n, sizeof(PfLocks));
    const int32_t lines = model->n > model->m ? model->n : model->m;
    ws->scatter = malloc((size_t) (lines > 0 ? lines : 1) * sizeof(int32_t));
    if (ws->scatter)
        for (int32_t k = 0; k < lines; ++k) ws->scatter[k] = -1;
    return ws->row_lo && ws->row_hi && ws->col_lo && ws->col_hi && ws->c &&
                   ws->row_tag && ws->col_tag && ws->act && ws->locks && ws->scatter
               ? PF_OK
               : PF_NO_MEMORY;
}

/* Bound tags, then the columns in the factor term, an affine cone, a direct cone or
 * Q. */
static void tag_columns(PfWorkspace *ws, const PfModel *model)
{
    for (int32_t j = 0; j < ws->n; ++j)
        ws->col_tag[j] = pf_col_bound_tags(ws->col_lo[j], ws->col_hi[j], &ws->nm);
    for (int32_t j = 0; j < ws->RT.rows; ++j)
        if (pf_matrix_len(&ws->RT, j) > 0) ws->col_tag[j] |= PF_COL_IN_R;
    for (int64_t k = 0; k < model->G.nnz; ++k)
        ws->col_tag[model->G.col[k]] |= PF_COL_IN_G;
    for (int32_t c = 0; c < model->n_cones; ++c)
        for (int32_t s = 0; s < model->cones[c].dim; ++s)
            ws->col_tag[model->cones[c].index[s]] |= PF_COL_IN_CONE;
    for (int32_t j = 0; j < ws->Q.rows; ++j)
        if (pf_matrix_len(&ws->Q, j) > 0) ws->col_tag[j] |= PF_COL_IN_Q;
}

/* Row tags, locks and activities, row by row; the activities are exact. */
static void derive_rows(PfWorkspace *ws)
{
    for (int32_t i = 0; i < ws->m; ++i)
    {
        const PfRowTag tag = pf_row_tags(ws->row_lo[i], ws->row_hi[i]);
        ws->row_tag[i] = tag;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        const double *vals = pf_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < pf_matrix_len(&ws->A, i); ++k)
            pf_lock_update(&ws->locks[cols[k]], vals[k], tag, +1);
        ws->act[i] = pf_activity_exact(ws, i);
    }
}

/* R row by row, R' its transpose, and zero offsets. */
static PfStatus create_factor(PfWorkspace *ws, const PfModel *model)
{
    const PfCsr *R = &model->R;
    PfStatus status =
        pf_matrix_from_csr(&ws->R, R->rows, model->n, R->row_start, R->col, R->val);
    if (status == PF_OK) status = pf_matrix_transpose(&ws->R, &ws->RT);
    ws->h_R = zalloc(R->rows, sizeof(double));
    return status == PF_OK && !ws->h_R ? PF_NO_MEMORY : status;
}

/* The model holds the input validated and sorted, so creation copies A row by row
 * into its room, sorting nothing, transposes it once into A', which links the
 * twins, and derives the tags, activities and locks in one pass over the columns
 * and one over the rows. */
PfStatus pf_ws_create(PfWorkspace **out, const PfModel *model, const PfNumerics *nm,
                      struct PfTape *tape)
{
    PfWorkspace *ws = calloc(1, sizeof(PfWorkspace));
    *out = ws;
    if (!ws) return PF_NO_MEMORY;
    ws->nm = *nm;
    ws->n = ws->live_cols = model->n;
    ws->m = ws->m_input = ws->live_rows = ws->row_capacity = model->m;
    ws->c0 = model->c0;
    ws->carried = model;
    ws->tape = tape;
    PfStatus status = allocate_vectors(ws, model);
    if (status == PF_OK)
        status = pf_matrix_from_csr(&ws->A, model->m, model->n, model->A.row_start,
                                    model->A.col, model->A.val);
    if (status == PF_OK) status = pf_matrix_transpose(&ws->A, &ws->AT);
    if (status == PF_OK)
        status =
            pf_matrix_from_upper(&ws->Q, model->Q.rows > 0 ? model->n : 0,
                                 model->Q.row_start, model->Q.col, model->Q.val);
    if (status == PF_OK && model->R.rows > 0) status = create_factor(ws, model);
    if (status != PF_OK) return status;
    tag_columns(ws, model);
    derive_rows(ws);
    return PF_OK;
}

void pf_ws_destroy(PfWorkspace *ws)
{
    if (!ws) return;
    pf_matrix_destroy(&ws->A);
    pf_matrix_destroy(&ws->AT);
    pf_matrix_destroy(&ws->Q);
    pf_matrix_destroy(&ws->R);
    pf_matrix_destroy(&ws->RT);
    free(ws->h_R);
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
    free(ws->scatter);
    pf_dbl_free(&ws->quad_qe);
    pf_int_free(&ws->quad_eq);
    pf_int_free(&ws->quad_only);
    free(ws);
}

/* ---- Emission ----------------------------------------------------------- */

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

/* R with its columns renumbered, every row kept, and D; the offsets fold into the
 * objective, (Rx + h)'D(Rx + h) / 2 = (Rx)'D(Rx) / 2 + (R'D h)'x + h'D h / 2, so
 * that the reduced problem has the input's form. */
static PfStatus emit_factor(const PfWorkspace *ws, const int32_t *col_map,
                            PfModel *out)
{
    const int32_t rows = ws->R.rows;
    int32_t *row_of = malloc((size_t) rows * sizeof(int32_t));
    if (!row_of) return PF_NO_MEMORY;
    for (int32_t t = 0; t < rows; ++t) row_of[t] = t;
    PfStatus status =
        pf_matrix_to_csr(&ws->R, row_of, rows, col_map, out->n, false, &out->R);
    free(row_of);
    if (status != PF_OK) return status;
    const double *D = ws->carried->D;
    if (!(out->D = copy_doubles(D, rows))) return PF_NO_MEMORY;
    for (int32_t t = 0; t < rows; ++t)
    {
        const double h = ws->h_R[t];
        if (h == 0.0) continue;
        for (int64_t k = out->R.row_start[t]; k < out->R.row_start[t + 1]; ++k)
            out->c[out->R.col[k]] += out->R.val[k] * D[t] * h;
        out->c0 += 0.5 * D[t] * h * h;
    }
    return PF_OK;
}

static PfStatus emit_carried_data(const PfWorkspace *ws, const int32_t *col_map,
                                  PfModel *out)
{
    const PfModel *carried = ws->carried;
    PfStatus status = PF_OK;
    out->R = (PfCsr) {0, out->n, 0, NULL, NULL, NULL};
    if (ws->R.rows > 0) status = emit_factor(ws, col_map, out);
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
    int32_t n = 0, m = 0;
    int32_t *col_map = zalloc(ws->n, sizeof(int32_t));
    int32_t *cols = *col_of = zalloc(ws->live_cols, sizeof(int32_t));
    int32_t *rows = *row_of = zalloc(ws->live_rows, sizeof(int32_t));
    out->col_lo = zalloc(ws->live_cols, sizeof(double));
    out->col_hi = zalloc(ws->live_cols, sizeof(double));
    out->c = zalloc(ws->live_cols, sizeof(double));
    out->row_lo = zalloc(ws->live_rows, sizeof(double));
    out->row_hi = zalloc(ws->live_rows, sizeof(double));
    PfStatus status = PF_NO_MEMORY;
    if (!col_map || !cols || !rows || !out->col_lo || !out->col_hi || !out->c ||
        !out->row_lo || !out->row_hi)
        goto done;
    /* The live columns and rows, renumbered in order, with their data; col_map
     * takes a removed column to -1. */
    for (int32_t j = 0; j < ws->n; ++j)
    {
        col_map[j] = pf_ws_col_live(ws, j) ? n : -1;
        if (col_map[j] < 0) continue;
        cols[n] = j;
        out->col_lo[n] = ws->col_lo[j];
        out->col_hi[n] = ws->col_hi[j];
        out->c[n++] = ws->c[j];
    }
    for (int32_t i = 0; i < ws->m; ++i)
    {
        if (!pf_ws_row_live(ws, i)) continue;
        rows[m] = i;
        out->row_lo[m] = ws->row_lo[i];
        out->row_hi[m++] = ws->row_hi[i];
    }
    out->n = n;
    out->m = m;
    out->c0 = ws->c0;
    /* Live rows hold only live columns, so A's entries are the reduced ones, and
     * removed columns have left Q: the upper triangle of the live rows of Q. */
    status = pf_matrix_to_csr(&ws->A, rows, m, col_map, n, false, &out->A);
    if (status == PF_OK && ws->Q.rows > 0)
        status = pf_matrix_to_csr(&ws->Q, cols, n, col_map, n, true, &out->Q);
    if (status == PF_OK) status = emit_carried_data(ws, col_map, out);
done:
    free(col_map);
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

/* A, A', Q, R and R' hold valid storage, and every entry its twin. The scratch map
 * is clean. */
static bool storage_valid(const PfWorkspace *ws)
{
    if (!pf_matrix_check(&ws->A) || !pf_matrix_check(&ws->AT) ||
        !pf_matrix_check(&ws->Q) || !pf_matrix_twins(&ws->A, &ws->AT) ||
        !pf_matrix_twins(&ws->Q, &ws->Q) || !pf_matrix_check(&ws->R) ||
        !pf_matrix_check(&ws->RT) || !pf_matrix_twins(&ws->R, &ws->RT))
        return false;
    const int32_t lines = ws->n > ws->m ? ws->n : ws->m;
    for (int32_t k = 0; k < lines; ++k)
        if (ws->scatter[k] != -1) return false;
    return true;
}

/* A removed column has left Q and R, and a live one is tagged as in Q or R when it
 * has entries there. */
static bool quad_tagged(const PfWorkspace *ws, int32_t j)
{
    const int64_t q = ws->Q.rows > 0 ? pf_matrix_len(&ws->Q, j) : 0;
    const int64_t r = ws->RT.rows > 0 ? pf_matrix_len(&ws->RT, j) : 0;
    if (!pf_ws_col_live(ws, j)) return q == 0 && r == 0;
    return (q > 0) == ((ws->col_tag[j] & PF_COL_IN_Q) != 0) &&
           (r > 0) == ((ws->col_tag[j] & PF_COL_IN_R) != 0);
}

bool pf_ws_check(const PfWorkspace *ws)
{
    if (!storage_valid(ws)) return false;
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
            ok = pf_ws_col_live(ws, j);
            pf_lock_update(&locks[j], ws->A.val[p], ws->row_tag[i], +1);
        }
        ok = ok && (!live || activity_matches(ws, i));
    }
    for (int32_t j = 0; j < ws->n && ok; ++j)
        ok = (pf_ws_col_live(ws, j) || pf_matrix_len(&ws->AT, j) == 0) &&
             (!pf_ws_col_live(ws, j) || (locks[j].up == ws->locks[j].up &&
                                         locks[j].down == ws->locks[j].down)) &&
             quad_tagged(ws, j);
    free(locks);
    return ok;
}
