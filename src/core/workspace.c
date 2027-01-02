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
static void *state_vector(SpPool *pool, int64_t count, size_t size, bool filled)
{
    if (!pool) return zalloc(count, size);
    void *vector = malloc((size_t) (count > 0 ? count : 1) * size);
    if (vector && !filled && count > 0)
        sp_pool_zero(pool, vector, (size_t) count * size);
    return vector;
}

/* The vectors: copies of the model's data, and the derived state, which the passes
 * below fill. */
static SpStatus allocate_vectors(SpWorkspace *ws, const SpModel *model)
{
    ws->row_lo = sp_pool_copy_doubles(ws->pool, model->row_lo, model->m);
    ws->row_hi = sp_pool_copy_doubles(ws->pool, model->row_hi, model->m);
    ws->col_lo = sp_pool_copy_doubles(ws->pool, model->col_lo, model->n);
    ws->col_hi = sp_pool_copy_doubles(ws->pool, model->col_hi, model->n);
    ws->c = sp_pool_copy_doubles(ws->pool, model->c, model->n);
    ws->row_tag = state_vector(ws->pool, model->m, sizeof(SpRowTag), true);
    ws->col_tag = state_vector(ws->pool, model->n, sizeof(SpColTag), true);
    ws->act = state_vector(ws->pool, model->m, sizeof(SpActivity), true);
    ws->epoch = state_vector(ws->pool, model->m, sizeof(uint32_t), false);
    /* A' laid out from its entries (sp_matrix_build): the locks come from the rows,
     * into zeros that only the columns with entries touch (derive_rows_on). */
    ws->locks = model->n > model->A.nnz
                    ? zalloc(model->n, sizeof(SpLocks))
                    : state_vector(ws->pool, model->n, sizeof(SpLocks), true);
    int32_t lines = model->n > model->m ? model->n : model->m;
    if (model->G.rows > lines) lines = model->G.rows;
    ws->scatter = malloc((size_t) (lines > 0 ? lines : 1) * sizeof(int32_t));
    ws->scatter_lines = lines;
    if (ws->scatter) sp_pool_fill(ws->pool, ws->scatter, -1, lines);
    return ws->row_lo && ws->row_hi && ws->col_lo && ws->col_hi && ws->c &&
                   ws->row_tag && ws->col_tag && ws->act && ws->epoch && ws->locks &&
                   ws->scatter
               ? SP_OK
               : SP_NO_MEMORY;
}

/* Bound tags, then the columns in the factor term, an affine cone, a direct cone or
 * Q. */
static void tag_columns(SpWorkspace *ws, const SpModel *model)
{
    for (int32_t j = 0; j < ws->n; ++j)
        ws->col_tag[j] = sp_col_bound_tags(ws->col_lo[j], ws->col_hi[j], &ws->nm);
    for (int32_t j = 0; j < ws->RT.rows; ++j)
        if (sp_matrix_len(&ws->RT, j) > 0) ws->col_tag[j] |= SP_COL_IN_R;
    for (int64_t k = 0; k < model->G.nnz; ++k)
        ws->col_tag[model->G.col[k]] |= SP_COL_IN_G;
    for (int32_t c = 0; c < model->n_cones; ++c)
        for (int32_t s = 0; s < model->cones[c].dim; ++s)
            ws->col_tag[model->cones[c].index[s]] |= SP_COL_IN_CONE;
    for (int32_t j = 0; j < ws->Q.rows; ++j)
        if (sp_matrix_len(&ws->Q, j) > 0) ws->col_tag[j] |= SP_COL_IN_Q;
}

/* Row tags, locks, activities and cone entries, row by row, and the activities and
 * cone entries of the rows of G; the activities are exact. */
static void derive_rows(SpWorkspace *ws)
{
    for (int32_t r = 0; r < ws->G.rows; ++r)
    {
        ws->g_act[r] = sp_affine_activity_exact(ws, r);
        if (ws->cone_entries)
            ws->g_cone_entries[r] = sp_cone_entries_exact(ws, true, r);
    }
    for (int32_t i = 0; i < ws->m; ++i)
    {
        const SpRowTag tag = sp_row_tags(ws->row_lo[i], ws->row_hi[i]);
        ws->row_tag[i] = tag;
        const int32_t *cols = sp_matrix_cols(&ws->A, i);
        const double *vals = sp_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < sp_matrix_len(&ws->A, i); ++k)
            sp_lock_update(&ws->locks[cols[k]], vals[k], tag, +1);
        ws->act[i] = sp_activity_exact(ws, i);
        if (ws->cone_entries)
            ws->cone_entries[i] = sp_cone_entries_exact(ws, false, i);
    }
}

/* The same on the workspace's pool: the tags of each column from its bounds and its
 * lines of R', G' and Q (G' has the model's entries of G), then the cones'. */
static void tag_part(void *context, int64_t begin, int64_t end, int32_t part,
                     int32_t worker)
{
    (void) part;
    (void) worker;
    SpWorkspace *ws = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t j = (int32_t) k;
        SpColTag tag = sp_col_bound_tags(ws->col_lo[j], ws->col_hi[j], &ws->nm);
        if (j < ws->RT.rows && sp_matrix_len(&ws->RT, j) > 0) tag |= SP_COL_IN_R;
        if (sp_ws_col_affine_len(ws, j) > 0) tag |= SP_COL_IN_G;
        if (j < ws->Q.rows && sp_matrix_len(&ws->Q, j) > 0) tag |= SP_COL_IN_Q;
        ws->col_tag[j] = tag;
    }
}

static void tag_columns_on(SpWorkspace *ws, const SpModel *model)
{
    SpRanges ranges;
    sp_pool_ranges(ws->pool, &ranges, ws->n, NULL, NULL, 0);
    sp_pool_for(ws->pool, &ranges, tag_part, ws);
    for (int32_t c = 0; c < model->n_cones; ++c)
        for (int32_t s = 0; s < model->cones[c].dim; ++s)
            ws->col_tag[model->cones[c].index[s]] |= SP_COL_IN_CONE;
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
    SpWorkspace *ws = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t r = (int32_t) k;
        ws->g_act[r] = sp_affine_activity_exact(ws, r);
        if (ws->cone_entries)
            ws->g_cone_entries[r] = sp_cone_entries_exact(ws, true, r);
    }
}

static void derive_row_part(void *context, int64_t begin, int64_t end, int32_t part,
                            int32_t worker)
{
    (void) part;
    (void) worker;
    SpWorkspace *ws = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t i = (int32_t) k;
        ws->row_tag[i] = sp_row_tags(ws->row_lo[i], ws->row_hi[i]);
        ws->act[i] = sp_activity_exact(ws, i);
        if (ws->cone_entries)
            ws->cone_entries[i] = sp_cone_entries_exact(ws, false, i);
    }
}

static void derive_lock_part(void *context, int64_t begin, int64_t end, int32_t part,
                             int32_t worker)
{
    (void) part;
    (void) worker;
    SpWorkspace *ws = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t j = (int32_t) k;
        SpLocks locks = {0, 0};
        const int32_t *rows = sp_matrix_cols(&ws->AT, j);
        const double *vals = sp_matrix_vals(&ws->AT, j);
        for (int64_t q = 0; q < sp_matrix_len(&ws->AT, j); ++q)
            sp_lock_update(&locks, vals[q], ws->row_tag[rows[q]], +1);
        ws->locks[j] = locks;
    }
}

/* The weight of the lines before j of a matrix laid out in order, a span for
 * every line, as the build leaves A' when it has no more lines than entries: their
 * room. */
static int64_t laid_out_weight(const void *data, int64_t j)
{
    const SpMatrix *M = data;
    return (j < M->rows ? M->span[j].start : M->used) + j;
}

static void derive_rows_on(SpWorkspace *ws, const SpModel *model)
{
    SpRanges ranges;
    if (ws->G.rows > 0)
    {
        sp_pool_ranges(ws->pool, &ranges, ws->G.rows, sp_pool_starts,
                       model->G.row_start, 0);
        sp_pool_for(ws->pool, &ranges, derive_affine_part, ws);
    }
    if (ws->m > 0)
    {
        sp_pool_ranges(ws->pool, &ranges, ws->m, sp_pool_starts, model->A.row_start,
                       0);
        sp_pool_for(ws->pool, &ranges, derive_row_part, ws);
    }
    if (ws->n > ws->AT.nnz)
    {
        /* A' laid out from its entries, its empty lines untouched: the locks from
         * the rows, as derive_rows takes them, in the counts they sum to */
        for (int32_t i = 0; i < ws->m; ++i)
        {
            const int32_t *cols = sp_matrix_cols(&ws->A, i);
            const double *vals = sp_matrix_vals(&ws->A, i);
            for (int64_t k = 0; k < sp_matrix_len(&ws->A, i); ++k)
                sp_lock_update(&ws->locks[cols[k]], vals[k], ws->row_tag[i], +1);
        }
        return;
    }
    sp_pool_ranges(ws->pool, &ranges, ws->n, laid_out_weight, &ws->AT, 0);
    sp_pool_for(ws->pool, &ranges, derive_lock_part, ws);
}

/* R row by row, R' its transpose, and zero offsets. */
static SpStatus create_factor(SpWorkspace *ws, const SpModel *model)
{
    const SpStatus status = sp_matrix_build(&ws->R, &ws->RT, &model->R, ws->pool);
    ws->h_R = state_vector(ws->pool, model->R.rows, sizeof(double), false);
    return status == SP_OK && !ws->h_R ? SP_NO_MEMORY : status;
}

/* The rows of G row by row, G' its transpose, their coordinates (the model's) and
 * offsets h, and their vectors. */
static SpStatus create_affine(SpWorkspace *ws, const SpModel *model)
{
    const SpCsr *G = &model->G;
    const SpStatus status = sp_matrix_build(&ws->G, &ws->GT, G, ws->pool);
    ws->g_coord = model->g_coord;
    ws->h = sp_pool_copy_doubles(ws->pool, model->h, G->rows);
    ws->g_act = state_vector(ws->pool, G->rows, sizeof(SpActivity), true);
    ws->g_tag = state_vector(ws->pool, G->rows, sizeof(SpAffineTag), false);
    ws->g_epoch = state_vector(ws->pool, G->rows, sizeof(uint32_t), false);
    ws->live_g_rows = G->rows;
    return status == SP_OK && (!ws->h || !ws->g_act || !ws->g_tag || !ws->g_epoch)
               ? SP_NO_MEMORY
               : status;
}

/* The model holds the input validated and sorted, so creation builds A and A' (R
 * and R', G and G') from it with sp_matrix_build, validating and sorting nothing:
 * a count pass over the columns, a pass over the rows that copies each into its
 * room and places its twins, and a sequential pass over A' that links them. It
 * fills the cone tables, and derives the tags, activities and locks in one pass
 * over the columns and one over the rows. The affine orthant coordinates move to A
 * afterwards, through the primitive that records it (restrict_cone, ORTHANT). */
SpStatus sp_ws_create(SpWorkspace **out, const SpModel *model, const SpNumerics *nm,
                      struct SpTape *tape)
{
    return sp_ws_create_on(out, model, nm, tape, NULL);
}

SpStatus sp_ws_create_on(SpWorkspace **out, const SpModel *model,
                         const SpNumerics *nm, struct SpTape *tape, SpPool *pool)
{
    SpWorkspace *ws = calloc(1, sizeof(SpWorkspace));
    *out = ws;
    if (!ws) return SP_NO_MEMORY;
    ws->pool = pool;
    ws->nm = *nm;
    ws->n = ws->live_cols = model->n;
    ws->m = ws->live_rows = ws->row_capacity = model->m;
    ws->c0 = model->c0;
    ws->cost_scale = model->cost_scale;
    ws->input = model;
    ws->tape = tape;
    SpStatus status = allocate_vectors(ws, model);
    if (status == SP_OK) status = sp_matrix_build(&ws->A, &ws->AT, &model->A, pool);
    if (status == SP_OK)
        status = sp_matrix_from_upper(&ws->Q, model->Q.rows > 0 ? model->n : 0,
                                      model->Q.row_start, model->Q.col, model->Q.val,
                                      pool);
    if (status == SP_OK && model->R.rows > 0) status = create_factor(ws, model);
    if (status == SP_OK && model->G.rows > 0) status = create_affine(ws, model);
    if (status == SP_OK) status = sp_cones_create(&ws->cones, model);
    if (status == SP_OK && model->n_cones > 0 &&
        (!(ws->support = sp_support_create()) ||
         !(ws->cone_entries =
               state_vector(pool, model->m, sizeof(SpConeEntries), true)) ||
         !(ws->g_cone_entries =
               state_vector(pool, model->G.rows, sizeof(SpConeEntries), true))))
        status = SP_NO_MEMORY;
    if (status != SP_OK) return status;
    ws->input_size = (double) (ws->A.nnz + ws->Q.nnz + ws->G.nnz);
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
    return SP_OK;
}

void sp_ws_destroy(SpWorkspace *ws)
{
    if (!ws) return;
    sp_matrix_destroy(&ws->A);
    sp_matrix_destroy(&ws->AT);
    sp_matrix_destroy(&ws->Q);
    sp_matrix_destroy(&ws->R);
    sp_matrix_destroy(&ws->RT);
    free(ws->h_R);
    sp_matrix_destroy(&ws->G);
    sp_matrix_destroy(&ws->GT);
    free(ws->h);
    free(ws->g_act);
    free(ws->g_tag);
    free(ws->g_epoch);
    sp_cones_free(&ws->cones);
    sp_support_free(ws->support);
    free(ws->cone_entries);
    free(ws->g_cone_entries);
    free(ws->epoch);
    sp_changes_free(&ws->changes);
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
    sp_quad_scratch_free(&ws->quad);
    sp_combination_free(&ws->rows_plan);
    sp_combination_free(&ws->affine_plan);
    sp_combination_free(&ws->factor_plan);
    free(ws);
}

/* ---- Emission ----------------------------------------------------------- */

/* The live cones of one kind, direct or affine, in index order. */
static int32_t count_cones(const SpCones *c, bool affine)
{
    int32_t count = 0;
    for (int32_t k = 0; k < c->count; ++k)
        count += c->cone[k].live && c->cone[k].affine == affine;
    return count;
}

static SpCone cone_out(const SpConeInfo *cone)
{
    SpCone out = {cone->type, cone->dim, cone->order, cone->alpha, NULL};
    return out;
}

/* The live direct cones in index order, their columns renumbered. */
static SpStatus emit_direct(const SpWorkspace *ws, const int32_t *col_map,
                            SpModel *out)
{
    const SpCones *c = &ws->cones;
    out->n_cones = count_cones(c, false);
    if (!(out->cones = zalloc(out->n_cones, sizeof(SpCone)))) return SP_NO_MEMORY;
    int32_t at = 0;
    for (int32_t k = 0; k < c->count; ++k)
    {
        const SpConeInfo *cone = &c->cone[k];
        if (!cone->live || cone->affine) continue;
        SpCone *to = &out->cones[at++];
        *to = cone_out(cone);
        if (!(to->index = malloc((size_t) cone->dim * sizeof(int32_t))))
            return SP_NO_MEMORY;
        const int32_t *coords = sp_cone_coords(c, k);
        for (int32_t s = 0; s < cone->dim; ++s) to->index[s] = col_map[coords[s]];
    }
    return SP_OK;
}

/* The coordinates of the live affine cones in index order, each cone's in slot
 * order: their number, and into `coord` unless NULL the input coordinate of each,
 * from the cone's index map. */
static int64_t affine_coords(const SpWorkspace *ws, int32_t *coord)
{
    const SpCones *c = &ws->cones;
    int64_t count = 0;
    for (int32_t k = 0; k < c->count; ++k)
    {
        const SpConeInfo *cone = &c->cone[k];
        if (!cone->live || !cone->affine) continue;
        if (!coord)
        {
            count += cone->dim;
            continue;
        }
        const int32_t *index = sp_cone_index(c, k);
        if (cone->type != SPRUCE_PSD)
            for (int32_t s = 0; s < cone->dim; ++s)
                coord[count++] = cone->base_coord + index[s];
        else
            for (int32_t i = 0; i < cone->order; ++i)
            {
                /* row i of the triangle, X_ij at the base's (index[i], index[j]) */
                const int32_t row =
                    cone->base_coord + sp_geometry_psd_slot(index[i], 0);
                for (int32_t j = 0; j <= i; ++j) coord[count++] = row + index[j];
            }
    }
    return count;
}

SpStatus sp_ws_affine_map(const SpWorkspace *ws, int32_t **affine_of, int32_t *rows)
{
    *rows = (int32_t) affine_coords(ws, NULL);
    if (!(*affine_of = zalloc(*rows, sizeof(int32_t)))) return SP_NO_MEMORY;
    affine_coords(ws, *affine_of);
    return SP_OK;
}

/* The live affine cones in index order, with G and h in the public form: a row and
 * an offset per coordinate, each cone's in slot order, the entries of its rows of G
 * with their columns renumbered, every other coordinate 0. */
static SpStatus emit_affine(const SpWorkspace *ws, const int32_t *col_map,
                            SpModel *out)
{
    const SpCones *c = &ws->cones;
    memset(&out->G, 0, sizeof(out->G));
    out->G.cols = out->n;
    out->n_affine = count_cones(c, true);
    if (!(out->affine = zalloc(out->n_affine, sizeof(SpCone)))) return SP_NO_MEMORY;
    int32_t at = 0, coords = 0, rows = 0;
    for (int32_t k = 0; k < c->count; ++k)
        if (c->cone[k].live && c->cone[k].affine)
        {
            out->affine[at++] = cone_out(&c->cone[k]);
            coords += c->cone[k].dim;
            rows += c->cone[k].n_rows;
        }
    out->g_coords = coords;
    if (coords == 0) return SP_OK;
    /* the rows of G, each keyed by its reduced coordinate, and h there */
    int32_t *row_of = malloc((size_t) (rows > 0 ? rows : 1) * sizeof(int32_t)),
            *key = malloc((size_t) (rows > 0 ? rows : 1) * sizeof(int32_t));
    out->h = zalloc(coords, sizeof(double));
    SpStatus status = row_of && key && out->h ? SP_OK : SP_NO_MEMORY;
    for (int32_t k = 0, t = 0, first = 0; status == SP_OK && k < c->count; ++k)
    {
        if (!c->cone[k].live || !c->cone[k].affine) continue;
        const int32_t *in = sp_cone_rows(c, k), n_rows = c->cone[k].n_rows;
        for (int32_t q = 0; q < n_rows; ++q, ++t)
        {
            row_of[t] = in[q];
            key[t] = first + c->row_slot[in[q]];
            out->h[key[t]] = ws->h[in[q]];
        }
        first += c->cone[k].dim;
    }
    if (status == SP_OK)
        status = sp_matrix_to_csr_keyed(&ws->G, &ws->GT, row_of, key, rows, coords,
                                        col_map, out->n, &out->G, ws->pool);
    free(row_of);
    free(key);
    return status;
}

/* R with its columns renumbered, every row kept, and D; the offsets fold into the
 * objective, (Rx + h)'D(Rx + h) / 2 = (Rx)'D(Rx) / 2 + (R'D h)'x + h'D h / 2, so
 * that the reduced problem has the input's form. */
static SpStatus emit_factor(const SpWorkspace *ws, const int32_t *col_map,
                            SpModel *out)
{
    const int32_t rows = ws->R.rows;
    int32_t *row_of = malloc((size_t) rows * sizeof(int32_t));
    if (!row_of) return SP_NO_MEMORY;
    for (int32_t t = 0; t < rows; ++t) row_of[t] = t;
    SpStatus status = sp_matrix_to_csr(&ws->R, &ws->RT, row_of, rows, col_map,
                                       out->n, false, &out->R, ws->pool);
    free(row_of);
    if (status != SP_OK) return status;
    const double *D = ws->input->D;
    if (!(out->D = sp_pool_copy_doubles(ws->pool, D, rows))) return SP_NO_MEMORY;
    for (int32_t t = 0; t < rows; ++t)
    {
        const double h = ws->h_R[t];
        if (h == 0.0) continue;
        for (int64_t k = out->R.row_start[t]; k < out->R.row_start[t + 1]; ++k)
            out->c[out->R.col[k]] += out->R.val[k] * D[t] * h;
        out->c0 += 0.5 * D[t] * h * h;
    }
    return SP_OK;
}

/* R with D and the offsets folded, the direct cones, and the affine cones with G
 * and h. */
static SpStatus emit_terms(const SpWorkspace *ws, const int32_t *col_map,
                           SpModel *out)
{
    SpStatus status = SP_OK;
    out->R = (SpCsr) {0, out->n, 0, NULL, NULL, NULL};
    if (ws->R.rows > 0) status = emit_factor(ws, col_map, out);
    if (status == SP_OK) status = emit_direct(ws, col_map, out);
    if (status == SP_OK) status = emit_affine(ws, col_map, out);
    return status;
}

/* The live columns and rows, renumbered in order, with their data, compacted in
 * place in the vectors the workspace handed to `out`; col_map takes a removed
 * column to -1. */
static void renumber(const SpWorkspace *ws, SpModel *out, int32_t *col_map,
                     int32_t *cols, int32_t *rows)
{
    int32_t n = 0, m = 0;
    for (int32_t j = 0; j < ws->n; ++j)
    {
        col_map[j] = sp_ws_col_live(ws, j) ? n : -1;
        if (col_map[j] < 0) continue;
        cols[n] = j;
        out->col_lo[n] = out->col_lo[j];
        out->col_hi[n] = out->col_hi[j];
        out->c[n++] = out->c[j];
    }
    for (int32_t i = 0; i < ws->m; ++i)
    {
        if (!sp_ws_row_live(ws, i)) continue;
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
    const SpWorkspace *ws;
    SpModel *out;
    int32_t *col_map, *cols, *rows;
    int64_t live[SP_POOL_MOST_PARTS];  /* per part: its live lines, then its place */
    int64_t begin[SP_POOL_MOST_PARTS]; /* per part: the start of its range */
} Renumber;

static void count_live_cols(void *context, int64_t begin, int64_t end, int32_t part,
                            int32_t worker)
{
    (void) worker;
    Renumber *r = context;
    int64_t live = 0;
    for (int64_t j = begin; j < end; ++j) live += sp_ws_col_live(r->ws, (int32_t) j);
    r->live[part] = live;
    r->begin[part] = begin;
}

static void renumber_cols(void *context, int64_t begin, int64_t end, int32_t part,
                          int32_t worker)
{
    (void) worker;
    Renumber *r = context;
    const SpWorkspace *ws = r->ws;
    SpModel *out = r->out;
    int64_t n = r->live[part], at = begin;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t j = (int32_t) k;
        r->col_map[j] = sp_ws_col_live(ws, j) ? (int32_t) n : -1;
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
    for (int64_t i = begin; i < end; ++i) live += sp_ws_row_live(r->ws, (int32_t) i);
    r->live[part] = live;
    r->begin[part] = begin;
}

static void renumber_rows(void *context, int64_t begin, int64_t end, int32_t part,
                          int32_t worker)
{
    (void) worker;
    Renumber *r = context;
    const SpWorkspace *ws = r->ws;
    SpModel *out = r->out;
    int64_t m = r->live[part], at = begin;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t i = (int32_t) k;
        if (!sp_ws_row_live(ws, i)) continue;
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

static void renumber_on(const SpWorkspace *ws, SpModel *out, int32_t *col_map,
                        int32_t *cols, int32_t *rows)
{
    Renumber r = {ws, out, col_map, cols, rows, {0}, {0}};
    SpRanges ranges;
    sp_pool_ranges(ws->pool, &ranges, ws->n, NULL, NULL, 0);
    sp_pool_for(ws->pool, &ranges, count_live_cols, &r);
    out->n = (int32_t) sp_pool_offsets(r.live, ranges.parts);
    sp_pool_for(ws->pool, &ranges, renumber_cols, &r);
    double *const col_vectors[3] = {out->col_lo, out->col_hi, out->c};
    move_down(col_vectors, 3, &r, ranges.parts, out->n);
    sp_pool_ranges(ws->pool, &ranges, ws->m, NULL, NULL, 0);
    sp_pool_for(ws->pool, &ranges, count_live_rows, &r);
    out->m = (int32_t) sp_pool_offsets(r.live, ranges.parts);
    sp_pool_for(ws->pool, &ranges, renumber_rows, &r);
    double *const row_vectors[2] = {out->row_lo, out->row_hi};
    move_down(row_vectors, 2, &r, ranges.parts, out->m);
}

/* The emission, from the vectors in `out`, each a copy of the workspace's or the
 * workspace's own, which the renumbering compacts in place, and the column map,
 * which this frees. */
static SpStatus emit_into(const SpWorkspace *ws, SpModel *out, int32_t *col_map,
                          int32_t **col_of, int32_t **row_of)
{
    int32_t n = 0, m = 0;
    /* the renumbering writes them in full */
    SpPool *pool = ws->pool;
    int32_t *cols = *col_of =
        state_vector(pool, ws->live_cols, sizeof(int32_t), true);
    int32_t *rows = *row_of =
        state_vector(pool, ws->live_rows, sizeof(int32_t), true);
    SpStatus status = SP_NO_MEMORY;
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
    status = sp_matrix_to_csr(&ws->A, &ws->AT, rows, m, col_map, n, false, &out->A,
                              ws->pool);
    if (status == SP_OK && ws->Q.rows > 0)
        status = sp_matrix_to_csr(&ws->Q, &ws->Q, cols, n, col_map, n, true, &out->Q,
                                  ws->pool);
    if (status == SP_OK) status = emit_terms(ws, col_map, out);
done:
    free(col_map);
    if (status != SP_OK)
    {
        sp_model_free(out);
        free(*col_of);
        free(*row_of);
        *col_of = *row_of = NULL;
    }
    return status;
}

SpStatus sp_ws_emit(const SpWorkspace *ws, SpModel *out, int32_t **col_of,
                    int32_t **row_of)
{
    memset(out, 0, sizeof(*out));
    SpPool *pool = ws->pool;
    out->col_lo = sp_pool_copy_doubles(pool, ws->col_lo, ws->n);
    out->col_hi = sp_pool_copy_doubles(pool, ws->col_hi, ws->n);
    out->c = sp_pool_copy_doubles(pool, ws->c, ws->n);
    out->row_lo = sp_pool_copy_doubles(pool, ws->row_lo, ws->m);
    out->row_hi = sp_pool_copy_doubles(pool, ws->row_hi, ws->m);
    int32_t *col_map = state_vector(pool, ws->n, sizeof(int32_t), true);
    return emit_into(ws, out, col_map, col_of, row_of);
}

SpStatus sp_ws_emit_taking(SpWorkspace *ws, SpModel *out, int32_t **col_of,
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

/* The bound of the entries of row i of M in its activity holds, if known. */
static bool top_holds(const SpActivity *act, const SpMatrix *M, int32_t i)
{
    return act->top == 0.0f || act->top >= sp_matrix_largest(M, i);
}

static bool activity_matches(const SpWorkspace *ws, int32_t i)
{
    const SpActivity have = ws->act[i], exact = sp_activity_exact(ws, i);
    const double tol =
        ws->nm.activity_check * (1.0 + fabs(exact.min) + fabs(exact.max));
    return have.inf_min == exact.inf_min && have.inf_max == exact.inf_max &&
           fabs(have.min - exact.min) <= tol && fabs(have.max - exact.max) <= tol &&
           top_holds(&have, &ws->A, i);
}

/* The cone entries of row i of A, or of G, are its count. */
static bool cone_entries_match(const SpWorkspace *ws, bool affine, int32_t i)
{
    if (!ws->cone_entries) return true;
    const SpConeEntries have = (affine ? ws->g_cone_entries : ws->cone_entries)[i];
    const SpConeEntries exact = sp_cone_entries_exact(ws, affine, i);
    return have.entries == exact.entries && have.weighed == exact.weighed;
}

/* A, A', Q, R, R', G and G' hold valid storage, and every entry its twin. The
 * scratch map is clean. */
static bool storage_valid(const SpWorkspace *ws)
{
    if (!sp_matrix_check(&ws->A) || !sp_matrix_check(&ws->AT) ||
        !sp_matrix_check(&ws->Q) || !sp_matrix_twins(&ws->A, &ws->AT) ||
        !sp_matrix_twins(&ws->Q, &ws->Q) || !sp_matrix_check(&ws->R) ||
        !sp_matrix_check(&ws->RT) || !sp_matrix_twins(&ws->R, &ws->RT) ||
        !sp_matrix_check(&ws->G) || !sp_matrix_check(&ws->GT) ||
        !sp_matrix_twins(&ws->G, &ws->GT))
        return false;
    for (int32_t k = 0; k < ws->scatter_lines; ++k)
        if (ws->scatter[k] != -1) return false;
    return true;
}

static bool affine_activity_matches(const SpWorkspace *ws, int32_t r)
{
    const SpActivity have = ws->g_act[r], exact = sp_affine_activity_exact(ws, r);
    const double tol =
        ws->nm.activity_check * (1.0 + fabs(exact.min) + fabs(exact.max));
    return have.inf_min == exact.inf_min && have.inf_max == exact.inf_max &&
           fabs(have.min - exact.min) <= tol && fabs(have.max - exact.max) <= tol &&
           top_holds(&have, &ws->G, r);
}

/* A live row of G holds live columns only and its activity, a removed one nothing; a
 * column is tagged as in G exactly when it is live with entries there. */
static bool affine_valid(const SpWorkspace *ws)
{
    int32_t live = 0;
    for (int32_t r = 0; r < ws->G.rows; ++r)
    {
        if (!sp_ws_affine_live(ws, r))
        {
            if (sp_ws_affine_len(ws, r) > 0) return false;
            continue;
        }
        ++live;
        const int32_t *cols = sp_matrix_cols(&ws->G, r);
        for (int64_t p = 0; p < sp_ws_affine_len(ws, r); ++p)
            if (!sp_ws_col_live(ws, cols[p])) return false;
        if (!affine_activity_matches(ws, r)) return false;
    }
    for (int32_t j = 0; j < ws->n; ++j)
    {
        const bool entries = sp_ws_col_affine_len(ws, j) > 0;
        if (!sp_ws_col_live(ws, j)
                ? entries
                : entries != ((ws->col_tag[j] & SP_COL_IN_G) != 0))
            return false;
    }
    return live == ws->live_g_rows;
}

/* Whether column x of live direct cone k, at slot s, is placed there: a live column
 * tagged SP_COL_IN_CONE with infinite bounds, weighing as its slot does. */
static bool coordinate_valid(const SpWorkspace *ws, int32_t k, int32_t s, int32_t x)
{
    const SpCones *c = &ws->cones;
    const SpConeShape shape = {c->cone[k].type, c->cone[k].dim, c->cone[k].order,
                               c->cone[k].alpha};
    return x >= 0 && x < ws->n && sp_ws_col_live(ws, x) &&
           (ws->col_tag[x] & SP_COL_IN_CONE) && isinf(ws->col_lo[x]) &&
           ws->col_lo[x] < 0 && isinf(ws->col_hi[x]) && ws->col_hi[x] > 0 &&
           c->col_cone[x] == k && c->col_slot[x] == s &&
           sp_cone_weighs(c, x) == (sp_geometry_probe(&shape, s) != 0.0);
}

static bool direct_cone_valid(const SpWorkspace *ws, int32_t k)
{
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    for (int32_t s = 0; s < ws->cones.cone[k].dim; ++s)
        if (!coordinate_valid(ws, k, s, coords[s])) return false;
    return true;
}

/* An affine cone's index map: increasing entries of its base; and its rows of G:
 * live, in slot order, each at its slot with the coordinate the map gives it. */
static bool affine_cone_valid(const SpWorkspace *ws, int32_t k)
{
    const SpCones *c = &ws->cones;
    const SpConeInfo *cone = &c->cone[k];
    if (cone->base < 0 || cone->base >= ws->input->n_affine) return false;
    const SpCone *base = &ws->input->affine[cone->base];
    const int32_t *index = sp_cone_index(c, k);
    for (int32_t e = 0; e < sp_cone_indices(cone); ++e)
        if (index[e] < (e > 0 ? index[e - 1] + 1 : 0) ||
            index[e] >= (cone->type == SPRUCE_PSD ? base->order : base->dim))
            return false;
    const int32_t *rows = sp_cone_rows(c, k);
    for (int32_t t = 0; t < cone->n_rows; ++t)
    {
        const int32_t r = rows[t], s = c->row_slot[r];
        if (r < 0 || r >= ws->G.rows || !sp_ws_affine_live(ws, r) ||
            c->row_cone[r] != k || s < 0 || s >= cone->dim ||
            (t > 0 && s <= c->row_slot[rows[t - 1]]) ||
            ws->g_coord[r] != sp_affine_coord(c, k, s))
            return false;
    }
    return true;
}

/* Every live cone lists its coordinates at their slots, a PSD cone as many as its
 * order makes, and their count is the tables'; every column tagged SP_COL_IN_CONE,
 * and every live row of G, lies in a live cone. */
static bool cones_valid(const SpWorkspace *ws)
{
    const SpCones *c = &ws->cones;
    int32_t live = 0, listed = 0;
    int64_t slots = 0;
    for (int32_t k = 0; k < c->count; ++k)
    {
        const SpConeInfo *cone = &c->cone[k];
        if (!cone->live) continue;
        ++live;
        slots += cone->dim;
        listed += cone->affine ? cone->n_rows : 0;
        if (cone->dim < 1 ||
            (cone->type == SPRUCE_PSD &&
             (int64_t) cone->dim != (int64_t) cone->order * (cone->order + 1) / 2))
            return false;
        if (cone->affine ? !affine_cone_valid(ws, k) : !direct_cone_valid(ws, k))
            return false;
    }
    for (int32_t j = 0; j < ws->n; ++j)
    {
        const int32_t k = sp_cone_of_col(c, j);
        if (((ws->col_tag[j] & SP_COL_IN_CONE) && sp_ws_col_live(ws, j)) !=
            (k >= 0 && c->cone[k].live))
            return false;
    }
    for (int32_t r = 0; r < ws->G.rows; ++r)
    {
        const int32_t k = sp_cone_of_row(c, r);
        if (sp_ws_affine_live(ws, r) != (k >= 0 && c->cone[k].live)) return false;
    }
    return live == c->live && slots == c->coords && listed == ws->live_g_rows;
}

/* A removed column has left Q and R, and a live one is tagged as in Q or R when it
 * has entries there. */
static bool quad_tagged(const SpWorkspace *ws, int32_t j)
{
    const int64_t q = ws->Q.rows > 0 ? sp_matrix_len(&ws->Q, j) : 0;
    const int64_t r = ws->RT.rows > 0 ? sp_matrix_len(&ws->RT, j) : 0;
    if (!sp_ws_col_live(ws, j)) return q == 0 && r == 0;
    return (q > 0) == ((ws->col_tag[j] & SP_COL_IN_Q) != 0) &&
           (r > 0) == ((ws->col_tag[j] & SP_COL_IN_R) != 0);
}

bool sp_ws_check(const SpWorkspace *ws)
{
    if (!storage_valid(ws) || !affine_valid(ws) || !cones_valid(ws)) return false;
    SpLocks *locks = zalloc(ws->n, sizeof(SpLocks));
    if (!locks) return false;
    bool ok = true;
    for (int32_t i = 0; i < ws->m && ok; ++i)
    {
        const bool live = sp_ws_row_live(ws, i);
        ok = live || sp_matrix_len(&ws->A, i) == 0;
        for (int64_t p = ws->A.span[i].start; p < ws->A.span[i].end && ok; ++p)
        {
            const int32_t j = ws->A.col[p];
            ok = sp_ws_col_live(ws, j);
            sp_lock_update(&locks[j], ws->A.val[p], ws->row_tag[i], +1);
        }
        ok = ok && (!live || activity_matches(ws, i)) &&
             cone_entries_match(ws, false, i);
    }
    for (int32_t r = 0; r < ws->G.rows && ok; ++r)
        ok = cone_entries_match(ws, true, r);
    for (int32_t j = 0; j < ws->n && ok; ++j)
        ok = (sp_ws_col_live(ws, j) || sp_matrix_len(&ws->AT, j) == 0) &&
             (!sp_ws_col_live(ws, j) || (locks[j].up == ws->locks[j].up &&
                                         locks[j].down == ws->locks[j].down)) &&
             quad_tagged(ws, j);
    free(locks);
    return ok;
}
