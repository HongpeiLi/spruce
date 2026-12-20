/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "workspace.h"
#include "maintain.h"
#include "support.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void *zalloc(int64_t count, size_t size)
{
    return calloc((size_t) (count > 0 ? count : 1), size);
}

/* A vector of the derived state: zeroed, unless the passes on a pool write it in
 * full (`filled`). On a pool it is zeroed in parts: libmalloc hands back a large
 * block freed before as it was, and calloc then zeroes it on one thread. */
static void *state_vector(PfPool *pool, int64_t count, size_t size, bool filled)
{
    if (!pool) return zalloc(count, size);
    void *vector = malloc((size_t) (count > 0 ? count : 1) * size);
    if (vector && !filled && count > 0)
        pf_pool_zero(pool, vector, (size_t) count * size);
    return vector;
}

static double *copy_doubles(const double *src, int64_t count, PfPool *pool)
{
    double *dst = malloc((size_t) (count > 0 ? count : 1) * sizeof(double));
    if (dst && count > 0)
        pf_pool_copy(pool, dst, src, (size_t) count * sizeof(double));
    return dst;
}

/* The vectors: copies of the model's data, and the derived state, which the passes
 * below fill. */
static PfStatus allocate_vectors(PfWorkspace *ws, const PfModel *model)
{
    ws->row_lo = copy_doubles(model->row_lo, model->m, ws->pool);
    ws->row_hi = copy_doubles(model->row_hi, model->m, ws->pool);
    ws->col_lo = copy_doubles(model->col_lo, model->n, ws->pool);
    ws->col_hi = copy_doubles(model->col_hi, model->n, ws->pool);
    ws->c = copy_doubles(model->c, model->n, ws->pool);
    ws->row_tag = state_vector(ws->pool, model->m, sizeof(PfRowTag), true);
    ws->col_tag = state_vector(ws->pool, model->n, sizeof(PfColTag), true);
    ws->act = state_vector(ws->pool, model->m, sizeof(PfActivity), true);
    ws->epoch = state_vector(ws->pool, model->m, sizeof(uint32_t), false);
    /* A' laid out from its entries (pf_matrix_build): the locks come from the rows,
     * into zeros that only the columns with entries touch (derive_rows_on). */
    ws->locks = model->n > model->A.nnz
                    ? zalloc(model->n, sizeof(PfLocks))
                    : state_vector(ws->pool, model->n, sizeof(PfLocks), true);
    int32_t lines = model->n > model->m ? model->n : model->m;
    if (model->G.rows > lines) lines = model->G.rows;
    ws->scatter = malloc((size_t) (lines > 0 ? lines : 1) * sizeof(int32_t));
    ws->scatter_lines = lines;
    if (ws->scatter) pf_pool_fill(ws->pool, ws->scatter, -1, lines);
    return ws->row_lo && ws->row_hi && ws->col_lo && ws->col_hi && ws->c &&
                   ws->row_tag && ws->col_tag && ws->act && ws->epoch && ws->locks &&
                   ws->scatter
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

/* Row tags, locks, activities and cone entries, row by row, and the activities and
 * cone entries of the rows of G; the activities are exact. */
static void derive_rows(PfWorkspace *ws)
{
    for (int32_t r = 0; r < ws->G.rows; ++r)
    {
        ws->g_act[r] = pf_affine_activity_exact(ws, r);
        if (ws->cone_entries)
            ws->g_cone_entries[r] = pf_cone_entries_exact(ws, true, r);
    }
    for (int32_t i = 0; i < ws->m; ++i)
    {
        const PfRowTag tag = pf_row_tags(ws->row_lo[i], ws->row_hi[i]);
        ws->row_tag[i] = tag;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        const double *vals = pf_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < pf_matrix_len(&ws->A, i); ++k)
            pf_lock_update(&ws->locks[cols[k]], vals[k], tag, +1);
        ws->act[i] = pf_activity_exact(ws, i);
        if (ws->cone_entries)
            ws->cone_entries[i] = pf_cone_entries_exact(ws, false, i);
    }
}

/* The same on the workspace's pool: the tags of each column from its bounds and its
 * lines of R', G' and Q (G' has the model's entries of G), then the cones'. */
static void tag_part(void *context, int64_t begin, int64_t end, int32_t part,
                     int32_t worker)
{
    (void) part;
    (void) worker;
    PfWorkspace *ws = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t j = (int32_t) k;
        PfColTag tag = pf_col_bound_tags(ws->col_lo[j], ws->col_hi[j], &ws->nm);
        if (j < ws->RT.rows && pf_matrix_len(&ws->RT, j) > 0) tag |= PF_COL_IN_R;
        if (pf_ws_col_affine_len(ws, j) > 0) tag |= PF_COL_IN_G;
        if (j < ws->Q.rows && pf_matrix_len(&ws->Q, j) > 0) tag |= PF_COL_IN_Q;
        ws->col_tag[j] = tag;
    }
}

static void tag_columns_on(PfWorkspace *ws, const PfModel *model)
{
    PfRanges ranges;
    pf_pool_ranges(ws->pool, &ranges, ws->n, NULL, NULL, 0);
    pf_pool_for(ws->pool, &ranges, tag_part, ws);
    for (int32_t c = 0; c < model->n_cones; ++c)
        for (int32_t s = 0; s < model->cones[c].dim; ++s)
            ws->col_tag[model->cones[c].index[s]] |= PF_COL_IN_CONE;
}

/* derive_rows on the workspace's pool, in three loops: the rows of G, the rows of A
 * (tags, activities, cone entries), each a function of its row; then the locks of
 * each column from its line of A', which counts in integers what the rows' entries
 * add to it. */
static void derive_affine_part(void *context, int64_t begin, int64_t end,
                               int32_t part, int32_t worker)
{
    (void) part;
    (void) worker;
    PfWorkspace *ws = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t r = (int32_t) k;
        ws->g_act[r] = pf_affine_activity_exact(ws, r);
        if (ws->cone_entries)
            ws->g_cone_entries[r] = pf_cone_entries_exact(ws, true, r);
    }
}

static void derive_row_part(void *context, int64_t begin, int64_t end, int32_t part,
                            int32_t worker)
{
    (void) part;
    (void) worker;
    PfWorkspace *ws = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t i = (int32_t) k;
        ws->row_tag[i] = pf_row_tags(ws->row_lo[i], ws->row_hi[i]);
        ws->act[i] = pf_activity_exact(ws, i);
        if (ws->cone_entries)
            ws->cone_entries[i] = pf_cone_entries_exact(ws, false, i);
    }
}

static void derive_lock_part(void *context, int64_t begin, int64_t end, int32_t part,
                             int32_t worker)
{
    (void) part;
    (void) worker;
    PfWorkspace *ws = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t j = (int32_t) k;
        PfLocks locks = {0, 0};
        const int32_t *rows = pf_matrix_cols(&ws->AT, j);
        const double *vals = pf_matrix_vals(&ws->AT, j);
        for (int64_t q = 0; q < pf_matrix_len(&ws->AT, j); ++q)
            pf_lock_update(&locks, vals[q], ws->row_tag[rows[q]], +1);
        ws->locks[j] = locks;
    }
}

/* The weight of the lines before j of a matrix laid out in order, a span for
 * every line, as the build leaves A' when it has no more lines than entries: their
 * room. */
static int64_t laid_out_weight(const void *data, int64_t j)
{
    const PfMatrix *M = data;
    return (j < M->rows ? M->span[j].start : M->used) + j;
}

static void derive_rows_on(PfWorkspace *ws, const PfModel *model)
{
    PfRanges ranges;
    if (ws->G.rows > 0)
    {
        pf_pool_ranges(ws->pool, &ranges, ws->G.rows, pf_pool_starts,
                       model->G.row_start, 0);
        pf_pool_for(ws->pool, &ranges, derive_affine_part, ws);
    }
    if (ws->m > 0)
    {
        pf_pool_ranges(ws->pool, &ranges, ws->m, pf_pool_starts, model->A.row_start,
                       0);
        pf_pool_for(ws->pool, &ranges, derive_row_part, ws);
    }
    if (ws->n > ws->AT.nnz)
    {
        /* A' laid out from its entries, its empty lines untouched: the locks from
         * the rows, as derive_rows takes them, in the counts they sum to */
        for (int32_t i = 0; i < ws->m; ++i)
        {
            const int32_t *cols = pf_matrix_cols(&ws->A, i);
            const double *vals = pf_matrix_vals(&ws->A, i);
            for (int64_t k = 0; k < pf_matrix_len(&ws->A, i); ++k)
                pf_lock_update(&ws->locks[cols[k]], vals[k], ws->row_tag[i], +1);
        }
        return;
    }
    pf_pool_ranges(ws->pool, &ranges, ws->n, laid_out_weight, &ws->AT, 0);
    pf_pool_for(ws->pool, &ranges, derive_lock_part, ws);
}

/* R row by row, R' its transpose, and zero offsets. */
static PfStatus create_factor(PfWorkspace *ws, const PfModel *model)
{
    const PfStatus status = pf_matrix_build(&ws->R, &ws->RT, &model->R, ws->pool);
    ws->h_R = state_vector(ws->pool, model->R.rows, sizeof(double), false);
    return status == PF_OK && !ws->h_R ? PF_NO_MEMORY : status;
}

/* The rows of G row by row, G' its transpose, their coordinates (the model's) and
 * offsets h, and their vectors. */
static PfStatus create_affine(PfWorkspace *ws, const PfModel *model)
{
    const PfCsr *G = &model->G;
    const PfStatus status = pf_matrix_build(&ws->G, &ws->GT, G, ws->pool);
    ws->g_coord = model->g_coord;
    ws->h = copy_doubles(model->h, G->rows, ws->pool);
    ws->g_act = state_vector(ws->pool, G->rows, sizeof(PfActivity), true);
    ws->g_tag = state_vector(ws->pool, G->rows, sizeof(PfAffineTag), false);
    ws->g_epoch = state_vector(ws->pool, G->rows, sizeof(uint32_t), false);
    ws->live_g_rows = G->rows;
    return status == PF_OK && (!ws->h || !ws->g_act || !ws->g_tag || !ws->g_epoch)
               ? PF_NO_MEMORY
               : status;
}

/* The model holds the input validated and sorted, so creation builds A and A' (R
 * and R', G and G') from it with pf_matrix_build, validating and sorting nothing:
 * a count pass over the columns, a pass over the rows that copies each into its
 * room and places its twins, and a sequential pass over A' that links them. It
 * fills the cone tables, and derives the tags, activities and locks in one pass
 * over the columns and one over the rows. The affine orthant coordinates move to A
 * afterwards, through the primitive that records it (restrict_cone, ORTHANT). */
PfStatus pf_ws_create(PfWorkspace **out, const PfModel *model, const PfNumerics *nm,
                      struct PfTape *tape)
{
    return pf_ws_create_on(out, model, nm, tape, NULL);
}

PfStatus pf_ws_create_on(PfWorkspace **out, const PfModel *model,
                         const PfNumerics *nm, struct PfTape *tape, PfPool *pool)
{
    PfWorkspace *ws = calloc(1, sizeof(PfWorkspace));
    *out = ws;
    if (!ws) return PF_NO_MEMORY;
    ws->pool = pool;
    ws->nm = *nm;
    ws->n = ws->live_cols = model->n;
    ws->m = ws->m_input = ws->live_rows = ws->row_capacity = model->m;
    ws->c0 = model->c0;
    ws->cost_scale = model->cost_scale;
    ws->input = model;
    ws->tape = tape;
    PfStatus status = allocate_vectors(ws, model);
    if (status == PF_OK) status = pf_matrix_build(&ws->A, &ws->AT, &model->A, pool);
    if (status == PF_OK)
        status = pf_matrix_from_upper(&ws->Q, model->Q.rows > 0 ? model->n : 0,
                                      model->Q.row_start, model->Q.col, model->Q.val,
                                      pool);
    if (status == PF_OK && model->R.rows > 0) status = create_factor(ws, model);
    if (status == PF_OK && model->G.rows > 0) status = create_affine(ws, model);
    if (status == PF_OK) status = pf_cones_create(&ws->cones, model);
    if (status == PF_OK && model->n_cones > 0 &&
        (!(ws->support = pf_support_create()) ||
         !(ws->cone_entries =
               state_vector(pool, model->m, sizeof(PfConeEntries), true)) ||
         !(ws->g_cone_entries =
               state_vector(pool, model->G.rows, sizeof(PfConeEntries), true))))
        status = PF_NO_MEMORY;
    if (status != PF_OK) return status;
    if (pool)
    {
        tag_columns_on(ws, model);
        derive_rows_on(ws, model);
    }
    else
    {
        tag_columns(ws, model);
        derive_rows(ws);
    }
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
    pf_matrix_destroy(&ws->G);
    pf_matrix_destroy(&ws->GT);
    free(ws->h);
    free(ws->g_act);
    free(ws->g_tag);
    free(ws->g_epoch);
    pf_cones_free(&ws->cones);
    pf_support_free(ws->support);
    free(ws->cone_entries);
    free(ws->g_cone_entries);
    free(ws->epoch);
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
    pf_quad_scratch_free(&ws->quad);
    pf_combination_free(&ws->rows_plan);
    pf_combination_free(&ws->affine_plan);
    pf_combination_free(&ws->factor_plan);
    free(ws);
}

/* ---- Emission ----------------------------------------------------------- */

/* The live cones of one kind, direct or affine, in index order. */
static int32_t count_cones(const PfCones *c, bool affine)
{
    int32_t count = 0;
    for (int32_t k = 0; k < c->count; ++k)
        count += c->cone[k].live && c->cone[k].affine == affine;
    return count;
}

static PfCone cone_out(const PfConeInfo *cone)
{
    PfCone out = {cone->type, cone->dim, cone->order, cone->alpha, NULL};
    return out;
}

/* The live direct cones in index order, their columns renumbered. */
static PfStatus emit_direct(const PfWorkspace *ws, const int32_t *col_map,
                            PfModel *out)
{
    const PfCones *c = &ws->cones;
    out->n_cones = count_cones(c, false);
    if (!(out->cones = zalloc(out->n_cones, sizeof(PfCone)))) return PF_NO_MEMORY;
    int32_t at = 0;
    for (int32_t k = 0; k < c->count; ++k)
    {
        const PfConeInfo *cone = &c->cone[k];
        if (!cone->live || cone->affine) continue;
        PfCone *to = &out->cones[at++];
        *to = cone_out(cone);
        if (!(to->index = malloc((size_t) cone->dim * sizeof(int32_t))))
            return PF_NO_MEMORY;
        const int32_t *coords = pf_cone_coords(c, k);
        for (int32_t s = 0; s < cone->dim; ++s) to->index[s] = col_map[coords[s]];
    }
    return PF_OK;
}

/* The coordinates of the live affine cones in index order, each cone's in slot
 * order: their number, and into `coord` unless NULL the input coordinate of each,
 * from the cone's index map. */
static int64_t affine_coords(const PfWorkspace *ws, int32_t *coord)
{
    const PfCones *c = &ws->cones;
    int64_t count = 0;
    for (int32_t k = 0; k < c->count; ++k)
    {
        const PfConeInfo *cone = &c->cone[k];
        if (!cone->live || !cone->affine) continue;
        if (!coord)
        {
            count += cone->dim;
            continue;
        }
        const int32_t *index = pf_cone_index(c, k);
        if (cone->type != PREFOS_PSD)
            for (int32_t s = 0; s < cone->dim; ++s)
                coord[count++] = cone->base_coord + index[s];
        else
            for (int32_t i = 0; i < cone->order; ++i)
            {
                /* row i of the triangle, X_ij at the base's (index[i], index[j]) */
                const int32_t row =
                    cone->base_coord + pf_geometry_psd_slot(index[i], 0);
                for (int32_t j = 0; j <= i; ++j) coord[count++] = row + index[j];
            }
    }
    return count;
}

PfStatus pf_ws_affine_map(const PfWorkspace *ws, int32_t **affine_of, int32_t *rows)
{
    *rows = (int32_t) affine_coords(ws, NULL);
    if (!(*affine_of = zalloc(*rows, sizeof(int32_t)))) return PF_NO_MEMORY;
    affine_coords(ws, *affine_of);
    return PF_OK;
}

/* The live affine cones in index order, with G and h in the public form: a row and
 * an offset per coordinate, each cone's in slot order, the entries of its rows of G
 * with their columns renumbered, every other coordinate 0. */
static PfStatus emit_affine(const PfWorkspace *ws, const int32_t *col_map,
                            PfModel *out)
{
    const PfCones *c = &ws->cones;
    memset(&out->G, 0, sizeof(out->G));
    out->G.cols = out->n;
    out->n_affine = count_cones(c, true);
    if (!(out->affine = zalloc(out->n_affine, sizeof(PfCone)))) return PF_NO_MEMORY;
    int32_t at = 0, coords = 0, rows = 0;
    for (int32_t k = 0; k < c->count; ++k)
        if (c->cone[k].live && c->cone[k].affine)
        {
            out->affine[at++] = cone_out(&c->cone[k]);
            coords += c->cone[k].dim;
            rows += c->cone[k].n_rows;
        }
    out->g_coords = coords;
    if (coords == 0) return PF_OK;
    /* the rows of G, each keyed by its reduced coordinate, and h there */
    int32_t *row_of = malloc((size_t) (rows > 0 ? rows : 1) * sizeof(int32_t)),
            *key = malloc((size_t) (rows > 0 ? rows : 1) * sizeof(int32_t));
    out->h = zalloc(coords, sizeof(double));
    PfStatus status = row_of && key && out->h ? PF_OK : PF_NO_MEMORY;
    for (int32_t k = 0, t = 0, first = 0; status == PF_OK && k < c->count; ++k)
    {
        if (!c->cone[k].live || !c->cone[k].affine) continue;
        const int32_t *in = pf_cone_rows(c, k), n_rows = c->cone[k].n_rows;
        for (int32_t q = 0; q < n_rows; ++q, ++t)
        {
            row_of[t] = in[q];
            key[t] = first + c->row_slot[in[q]];
            out->h[key[t]] = ws->h[in[q]];
        }
        first += c->cone[k].dim;
    }
    if (status == PF_OK)
        status = pf_matrix_to_csr_keyed(&ws->G, &ws->GT, row_of, key, rows, coords,
                                        col_map, out->n, &out->G, ws->pool);
    free(row_of);
    free(key);
    return status;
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
    PfStatus status = pf_matrix_to_csr(&ws->R, &ws->RT, row_of, rows, col_map,
                                       out->n, false, &out->R, ws->pool);
    free(row_of);
    if (status != PF_OK) return status;
    const double *D = ws->input->D;
    if (!(out->D = copy_doubles(D, rows, ws->pool))) return PF_NO_MEMORY;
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

/* R with D and the offsets folded, the direct cones, and the affine cones with G
 * and h. */
static PfStatus emit_terms(const PfWorkspace *ws, const int32_t *col_map,
                           PfModel *out)
{
    PfStatus status = PF_OK;
    out->R = (PfCsr) {0, out->n, 0, NULL, NULL, NULL};
    if (ws->R.rows > 0) status = emit_factor(ws, col_map, out);
    if (status == PF_OK) status = emit_direct(ws, col_map, out);
    if (status == PF_OK) status = emit_affine(ws, col_map, out);
    return status;
}

/* The live columns and rows, renumbered in order, with their data, compacted in
 * place in the vectors the workspace handed to `out`; col_map takes a removed
 * column to -1. */
static void renumber(const PfWorkspace *ws, PfModel *out, int32_t *col_map,
                     int32_t *cols, int32_t *rows)
{
    int32_t n = 0, m = 0;
    for (int32_t j = 0; j < ws->n; ++j)
    {
        col_map[j] = pf_ws_col_live(ws, j) ? n : -1;
        if (col_map[j] < 0) continue;
        cols[n] = j;
        out->col_lo[n] = out->col_lo[j];
        out->col_hi[n] = out->col_hi[j];
        out->c[n++] = out->c[j];
    }
    for (int32_t i = 0; i < ws->m; ++i)
    {
        if (!pf_ws_row_live(ws, i)) continue;
        rows[m] = i;
        out->row_lo[m] = out->row_lo[i];
        out->row_hi[m++] = out->row_hi[i];
    }
    out->n = n;
    out->m = m;
}

/* The same on the workspace's pool. Per part its live columns (rows), whose number,
 * put together in the order of the parts, gives each part where its first goes in
 * the maps; each part then writes its maps and compacts its data to the front of
 * its own range, and the parts' data move down to their places in the order of the
 * parts, each into room the parts before it left (none when nothing was removed). */
typedef struct
{
    const PfWorkspace *ws;
    PfModel *out;
    int32_t *col_map, *cols, *rows;
    int64_t live[PF_POOL_MOST_PARTS];  /* per part: its live lines, then its place */
    int64_t begin[PF_POOL_MOST_PARTS]; /* per part: the start of its range */
} Renumber;

static void count_live_cols(void *context, int64_t begin, int64_t end, int32_t part,
                            int32_t worker)
{
    (void) worker;
    Renumber *r = context;
    int64_t live = 0;
    for (int64_t j = begin; j < end; ++j) live += pf_ws_col_live(r->ws, (int32_t) j);
    r->live[part] = live;
    r->begin[part] = begin;
}

static void renumber_cols(void *context, int64_t begin, int64_t end, int32_t part,
                          int32_t worker)
{
    (void) worker;
    Renumber *r = context;
    const PfWorkspace *ws = r->ws;
    PfModel *out = r->out;
    int64_t n = r->live[part], at = begin;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t j = (int32_t) k;
        r->col_map[j] = pf_ws_col_live(ws, j) ? (int32_t) n : -1;
        if (r->col_map[j] < 0) continue;
        r->cols[n++] = j;
        out->col_lo[at] = out->col_lo[j];
        out->col_hi[at] = out->col_hi[j];
        out->c[at++] = out->c[j];
    }
}

static void count_live_rows(void *context, int64_t begin, int64_t end, int32_t part,
                            int32_t worker)
{
    (void) worker;
    Renumber *r = context;
    int64_t live = 0;
    for (int64_t i = begin; i < end; ++i) live += pf_ws_row_live(r->ws, (int32_t) i);
    r->live[part] = live;
    r->begin[part] = begin;
}

static void renumber_rows(void *context, int64_t begin, int64_t end, int32_t part,
                          int32_t worker)
{
    (void) worker;
    Renumber *r = context;
    const PfWorkspace *ws = r->ws;
    PfModel *out = r->out;
    int64_t m = r->live[part], at = begin;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t i = (int32_t) k;
        if (!pf_ws_row_live(ws, i)) continue;
        r->rows[m++] = i;
        out->row_lo[at] = out->row_lo[i];
        out->row_hi[at++] = out->row_hi[i];
    }
}

/* Each part's data, compacted to the front of its range, down to its place: in the
 * order of the parts, each place lies below its part's range and above the places
 * of the parts before. `live` holds the places, `total` the lines kept. */
static void move_down(double *const *vectors, int32_t count, const Renumber *r,
                      int32_t parts, int64_t total)
{
    for (int32_t p = 0; p < parts; ++p)
    {
        const int64_t to = r->live[p],
                      length = (p + 1 < parts ? r->live[p + 1] : total) - to;
        if (to == r->begin[p] || length == 0) continue;
        for (int32_t v = 0; v < count; ++v)
            memmove(vectors[v] + to, vectors[v] + r->begin[p],
                    (size_t) length * sizeof(double));
    }
}

static void renumber_on(const PfWorkspace *ws, PfModel *out, int32_t *col_map,
                        int32_t *cols, int32_t *rows)
{
    Renumber r = {ws, out, col_map, cols, rows, {0}, {0}};
    PfRanges ranges;
    pf_pool_ranges(ws->pool, &ranges, ws->n, NULL, NULL, 0);
    pf_pool_for(ws->pool, &ranges, count_live_cols, &r);
    out->n = (int32_t) pf_pool_offsets(r.live, ranges.parts);
    pf_pool_for(ws->pool, &ranges, renumber_cols, &r);
    double *const col_vectors[3] = {out->col_lo, out->col_hi, out->c};
    move_down(col_vectors, 3, &r, ranges.parts, out->n);
    pf_pool_ranges(ws->pool, &ranges, ws->m, NULL, NULL, 0);
    pf_pool_for(ws->pool, &ranges, count_live_rows, &r);
    out->m = (int32_t) pf_pool_offsets(r.live, ranges.parts);
    pf_pool_for(ws->pool, &ranges, renumber_rows, &r);
    double *const row_vectors[2] = {out->row_lo, out->row_hi};
    move_down(row_vectors, 2, &r, ranges.parts, out->m);
}

/* The emission, from the vectors in `out`, each a copy of the workspace's or the
 * workspace's own, which the renumbering compacts in place, and the column map,
 * which this frees. */
static PfStatus emit_into(const PfWorkspace *ws, PfModel *out, int32_t *col_map,
                          int32_t **col_of, int32_t **row_of)
{
    int32_t n = 0, m = 0;
    /* the renumbering writes them in full */
    PfPool *pool = ws->pool;
    int32_t *cols = *col_of =
        state_vector(pool, ws->live_cols, sizeof(int32_t), true);
    int32_t *rows = *row_of =
        state_vector(pool, ws->live_rows, sizeof(int32_t), true);
    PfStatus status = PF_NO_MEMORY;
    if (!col_map || !cols || !rows || !out->col_lo || !out->col_hi || !out->c ||
        !out->row_lo || !out->row_hi)
        goto done;
    if (ws->pool)
        renumber_on(ws, out, col_map, cols, rows);
    else
        renumber(ws, out, col_map, cols, rows);
    n = out->n;
    m = out->m;
    out->c0 = ws->c0;
    /* Live rows hold only live columns, so A's entries are the reduced ones, and
     * removed columns have left Q: the upper triangle of the live rows of Q. */
    status = pf_matrix_to_csr(&ws->A, &ws->AT, rows, m, col_map, n, false, &out->A,
                              ws->pool);
    if (status == PF_OK && ws->Q.rows > 0)
        status = pf_matrix_to_csr(&ws->Q, &ws->Q, cols, n, col_map, n, true, &out->Q,
                                  ws->pool);
    if (status == PF_OK) status = emit_terms(ws, col_map, out);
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

PfStatus pf_ws_emit(const PfWorkspace *ws, PfModel *out, int32_t **col_of,
                    int32_t **row_of)
{
    memset(out, 0, sizeof(*out));
    PfPool *pool = ws->pool;
    out->col_lo = copy_doubles(ws->col_lo, ws->n, pool);
    out->col_hi = copy_doubles(ws->col_hi, ws->n, pool);
    out->c = copy_doubles(ws->c, ws->n, pool);
    out->row_lo = copy_doubles(ws->row_lo, ws->m, pool);
    out->row_hi = copy_doubles(ws->row_hi, ws->m, pool);
    int32_t *col_map = state_vector(pool, ws->n, sizeof(int32_t), true);
    return emit_into(ws, out, col_map, col_of, row_of);
}

PfStatus pf_ws_emit_taking(PfWorkspace *ws, PfModel *out, int32_t **col_of,
                           int32_t **row_of)
{
    memset(out, 0, sizeof(*out));
    out->col_lo = ws->col_lo;
    out->col_hi = ws->col_hi;
    out->c = ws->c;
    out->row_lo = ws->row_lo;
    out->row_hi = ws->row_hi;
    int32_t *col_map = ws->scatter;
    ws->col_lo = ws->col_hi = ws->c = ws->row_lo = ws->row_hi = NULL;
    ws->scatter = NULL;
    ws->scatter_lines = 0;
    return emit_into(ws, out, col_map, col_of, row_of);
}

/* ---- Checking ----------------------------------------------------------- */

static bool activity_matches(const PfWorkspace *ws, int32_t i)
{
    const PfActivity have = ws->act[i], exact = pf_activity_exact(ws, i);
    const double tol = 1e-9 * (1.0 + fabs(exact.min) + fabs(exact.max));
    return have.inf_min == exact.inf_min && have.inf_max == exact.inf_max &&
           fabs(have.min - exact.min) <= tol && fabs(have.max - exact.max) <= tol;
}

/* The cone entries of row i of A, or of G, are its count. */
static bool cone_entries_match(const PfWorkspace *ws, bool affine, int32_t i)
{
    if (!ws->cone_entries) return true;
    const PfConeEntries have = (affine ? ws->g_cone_entries : ws->cone_entries)[i];
    const PfConeEntries exact = pf_cone_entries_exact(ws, affine, i);
    return have.entries == exact.entries && have.weighed == exact.weighed;
}

/* A, A', Q, R, R', G and G' hold valid storage, and every entry its twin. The
 * scratch map is clean. */
static bool storage_valid(const PfWorkspace *ws)
{
    if (!pf_matrix_check(&ws->A) || !pf_matrix_check(&ws->AT) ||
        !pf_matrix_check(&ws->Q) || !pf_matrix_twins(&ws->A, &ws->AT) ||
        !pf_matrix_twins(&ws->Q, &ws->Q) || !pf_matrix_check(&ws->R) ||
        !pf_matrix_check(&ws->RT) || !pf_matrix_twins(&ws->R, &ws->RT) ||
        !pf_matrix_check(&ws->G) || !pf_matrix_check(&ws->GT) ||
        !pf_matrix_twins(&ws->G, &ws->GT))
        return false;
    for (int32_t k = 0; k < ws->scatter_lines; ++k)
        if (ws->scatter[k] != -1) return false;
    return true;
}

static bool affine_activity_matches(const PfWorkspace *ws, int32_t r)
{
    const PfActivity have = ws->g_act[r], exact = pf_affine_activity_exact(ws, r);
    const double tol = 1e-9 * (1.0 + fabs(exact.min) + fabs(exact.max));
    return have.inf_min == exact.inf_min && have.inf_max == exact.inf_max &&
           fabs(have.min - exact.min) <= tol && fabs(have.max - exact.max) <= tol;
}

/* Invariants 1 to 3 for G: a live row of G holds live columns only and its
 * activity, a removed one nothing; a column is tagged as in G exactly when it is
 * live with entries there. */
static bool affine_valid(const PfWorkspace *ws)
{
    int32_t live = 0;
    for (int32_t r = 0; r < ws->G.rows; ++r)
    {
        if (!pf_ws_affine_live(ws, r))
        {
            if (pf_ws_affine_len(ws, r) > 0) return false;
            continue;
        }
        ++live;
        const int32_t *cols = pf_matrix_cols(&ws->G, r);
        for (int64_t p = 0; p < pf_ws_affine_len(ws, r); ++p)
            if (!pf_ws_col_live(ws, cols[p])) return false;
        if (!affine_activity_matches(ws, r)) return false;
    }
    for (int32_t j = 0; j < ws->n; ++j)
    {
        const bool entries = pf_ws_col_affine_len(ws, j) > 0;
        if (!pf_ws_col_live(ws, j)
                ? entries
                : entries != ((ws->col_tag[j] & PF_COL_IN_G) != 0))
            return false;
    }
    return live == ws->live_g_rows;
}

/* Whether column x of live direct cone k, at slot s, is placed there: a live column
 * tagged PF_COL_IN_CONE with infinite bounds, weighing as its slot does. */
static bool coordinate_valid(const PfWorkspace *ws, int32_t k, int32_t s, int32_t x)
{
    const PfCones *c = &ws->cones;
    const PfConeShape shape = {c->cone[k].type, c->cone[k].dim, c->cone[k].order,
                               c->cone[k].alpha};
    return x >= 0 && x < ws->n && pf_ws_col_live(ws, x) &&
           (ws->col_tag[x] & PF_COL_IN_CONE) && isinf(ws->col_lo[x]) &&
           ws->col_lo[x] < 0 && isinf(ws->col_hi[x]) && ws->col_hi[x] > 0 &&
           c->col_cone[x] == k && c->col_slot[x] == s &&
           pf_cone_weighs(c, x) == (pf_geometry_probe(&shape, s) != 0.0);
}

static bool direct_cone_valid(const PfWorkspace *ws, int32_t k)
{
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    for (int32_t s = 0; s < ws->cones.cone[k].dim; ++s)
        if (!coordinate_valid(ws, k, s, coords[s])) return false;
    return true;
}

/* An affine cone's index map: increasing entries of its base; and its rows of G:
 * live, in slot order, each at its slot with the coordinate the map gives it. */
static bool affine_cone_valid(const PfWorkspace *ws, int32_t k)
{
    const PfCones *c = &ws->cones;
    const PfConeInfo *cone = &c->cone[k];
    if (cone->base < 0 || cone->base >= ws->input->n_affine) return false;
    const PfCone *base = &ws->input->affine[cone->base];
    const int32_t *index = pf_cone_index(c, k);
    for (int32_t e = 0; e < pf_cone_indices(cone); ++e)
        if (index[e] < (e > 0 ? index[e - 1] + 1 : 0) ||
            index[e] >= (cone->type == PREFOS_PSD ? base->order : base->dim))
            return false;
    const int32_t *rows = pf_cone_rows(c, k);
    for (int32_t t = 0; t < cone->n_rows; ++t)
    {
        const int32_t r = rows[t], s = c->row_slot[r];
        if (r < 0 || r >= ws->G.rows || !pf_ws_affine_live(ws, r) ||
            c->row_cone[r] != k || s < 0 || s >= cone->dim ||
            (t > 0 && s <= c->row_slot[rows[t - 1]]) ||
            ws->g_coord[r] != pf_affine_coord(c, k, s))
            return false;
    }
    return true;
}

/* Invariant 6: every live cone lists its coordinates at their slots, a PSD cone as
 * many as its order makes, and their count is the tables'; every column tagged
 * PF_COL_IN_CONE, and every live row of G, lies in a live cone. */
static bool cones_valid(const PfWorkspace *ws)
{
    const PfCones *c = &ws->cones;
    int32_t live = 0, listed = 0;
    int64_t slots = 0;
    for (int32_t k = 0; k < c->count; ++k)
    {
        const PfConeInfo *cone = &c->cone[k];
        if (!cone->live) continue;
        ++live;
        slots += cone->dim;
        listed += cone->affine ? cone->n_rows : 0;
        if (cone->dim < 1 ||
            (cone->type == PREFOS_PSD &&
             (int64_t) cone->dim != (int64_t) cone->order * (cone->order + 1) / 2))
            return false;
        if (cone->affine ? !affine_cone_valid(ws, k) : !direct_cone_valid(ws, k))
            return false;
    }
    for (int32_t j = 0; j < ws->n; ++j)
    {
        const int32_t k = pf_cone_of_col(c, j);
        if (((ws->col_tag[j] & PF_COL_IN_CONE) && pf_ws_col_live(ws, j)) !=
            (k >= 0 && c->cone[k].live))
            return false;
    }
    for (int32_t r = 0; r < ws->G.rows; ++r)
    {
        const int32_t k = pf_cone_of_row(c, r);
        if (pf_ws_affine_live(ws, r) != (k >= 0 && c->cone[k].live)) return false;
    }
    return live == c->live && slots == c->coords && listed == ws->live_g_rows;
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
    if (!storage_valid(ws) || !affine_valid(ws) || !cones_valid(ws)) return false;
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
        ok = ok && (!live || activity_matches(ws, i)) &&
             cone_entries_match(ws, false, i);
    }
    for (int32_t r = 0; r < ws->G.rows && ok; ++r)
        ok = cone_entries_match(ws, true, r);
    for (int32_t j = 0; j < ws->n && ok; ++j)
        ok = (pf_ws_col_live(ws, j) || pf_matrix_len(&ws->AT, j) == 0) &&
             (!pf_ws_col_live(ws, j) || (locks[j].up == ws->locks[j].up &&
                                         locks[j].down == ws->locks[j].down)) &&
             quad_tagged(ws, j);
    free(locks);
    return ok;
}
