/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The cone tables (cones.h) and the membership functions of the workspace: the only
 * code that changes which coordinates a cone holds. */

#include "cone_geometry.h"
#include "maintain.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

static int32_t *minus_ones(int64_t count)
{
    int32_t *v = malloc((size_t) (count > 0 ? count : 1) * sizeof(int32_t));
    if (v) memset(v, 0xff, (size_t) (count > 0 ? count : 1) * sizeof(int32_t));
    return v;
}

static SpConeInfo info_of(const SpCone *in, bool affine, int64_t first)
{
    SpConeInfo cone;
    memset(&cone, 0, sizeof(cone));
    cone.type = in->type;
    cone.dim = in->dim;
    cone.order = in->type == SPRUCE_PSD ? in->order : 0;
    cone.alpha = in->type == SPRUCE_POW ? in->alpha : 0.0;
    cone.first = first;
    cone.affine = affine;
    cone.live = true;
    cone.base = -1;
    return cone;
}

/* Whether slot s of cone `cone` weighs nonzero in its interior vector. */
static bool weighs(const SpConeInfo *cone, int32_t s)
{
    const SpConeShape shape = {cone->type, cone->dim, cone->order, cone->alpha};
    return sp_geometry_probe(&shape, s) != 0.0;
}

/* The direct cones: their columns, and per column its cone, slot and weight. */
static void create_direct(SpCones *c, const SpModel *model)
{
    for (int32_t k = 0; k < model->n_cones; ++k)
    {
        const SpCone *in = &model->cones[k];
        c->cone[k] = info_of(in, false, c->slots);
        for (int32_t s = 0; s < in->dim; ++s)
        {
            const int32_t j = in->index[s];
            c->slot[c->slots++] = j;
            c->col_cone[j] = k;
            c->col_slot[j] = s;
            c->col_weighs[j] = weighs(&c->cone[k], s);
        }
    }
}

/* The affine cones, each the identity section of itself: its index map 0, 1, ...,
 * and its rows of G, those whose coordinates it holds (the coordinates come cone by
 * cone, the rows of G in coordinate order). */
static void create_affine(SpCones *c, const SpModel *model)
{
    int32_t coord = 0, t = 0;
    for (int32_t a = 0; a < model->n_affine; ++a)
    {
        const int32_t k = model->n_cones + a;
        SpConeInfo *cone = &c->cone[k];
        *cone = info_of(&model->affine[a], true, c->slots);
        cone->base = a;
        cone->base_coord = coord;
        cone->rows = c->rows;
        for (int32_t e = 0; e < sp_cone_indices(cone); ++e) c->slot[c->slots++] = e;
        coord += cone->dim;
        for (; t < model->G.rows && model->g_coord[t] < coord; ++t)
        {
            c->row[c->rows++] = t;
            c->row_cone[t] = k;
            c->row_slot[t] = model->g_coord[t] - cone->base_coord;
        }
        cone->n_rows = (int32_t) (c->rows - cone->rows);
    }
}

SpStatus sp_cones_create(SpCones *c, const SpModel *model)
{
    memset(c, 0, sizeof(*c));
    const int32_t count = model->n_cones + model->n_affine;
    if (count == 0) return SP_OK;
    int64_t slots = 0, coords = 0;
    for (int32_t k = 0; k < model->n_cones; ++k)
    {
        slots += model->cones[k].dim;
        coords += model->cones[k].dim;
    }
    for (int32_t a = 0; a < model->n_affine; ++a)
    {
        const SpCone *in = &model->affine[a];
        slots += in->type == SPRUCE_PSD ? in->order : in->dim;
        coords += in->dim;
    }
    const int32_t rows = model->G.rows;
    c->cone = malloc((size_t) count * sizeof(SpConeInfo));
    c->slot = malloc((size_t) (slots > 0 ? slots : 1) * sizeof(int32_t));
    c->row = malloc((size_t) (rows > 0 ? rows : 1) * sizeof(int32_t));
    if (model->n_cones > 0)
    {
        c->col_cone = minus_ones(model->n);
        c->col_slot = minus_ones(model->n);
        c->col_weighs = calloc((size_t) (model->n > 0 ? model->n : 1), sizeof(bool));
    }
    if (model->n_affine > 0)
    {
        c->row_cone = minus_ones(rows);
        c->row_slot = minus_ones(rows);
    }
    if (!c->cone || !c->slot || !c->row ||
        (model->n_cones > 0 && (!c->col_cone || !c->col_slot || !c->col_weighs)) ||
        (model->n_affine > 0 && (!c->row_cone || !c->row_slot)))
        return SP_NO_MEMORY;
    c->capacity = c->count = c->live = count;
    c->slot_capacity = slots;
    c->row_capacity = rows;
    c->coords = coords;
    create_direct(c, model);
    create_affine(c, model);
    return SP_OK;
}

void sp_cones_free(SpCones *c)
{
    free(c->cone);
    free(c->slot);
    free(c->row);
    free(c->col_cone);
    free(c->col_slot);
    free(c->col_weighs);
    free(c->row_cone);
    free(c->row_slot);
    memset(c, 0, sizeof(*c));
}

int32_t sp_affine_coord(const SpCones *c, int32_t k, int32_t s)
{
    const SpConeInfo *cone = &c->cone[k];
    const int32_t *index = sp_cone_index(c, k);
    if (cone->type != SPRUCE_PSD) return cone->base_coord + index[s];
    int32_t i, j;
    sp_geometry_psd_pair(s, &i, &j);
    return cone->base_coord + sp_geometry_psd_slot(index[i], index[j]);
}

int32_t sp_cone_row_bound(const SpCones *c, int32_t k, int32_t from, int32_t s)
{
    const int32_t *rows = sp_cone_rows(c, k), n = c->cone[k].n_rows;
    /* gallop: the places before lo are below s, and hi is at s or after, or n */
    int32_t lo = from, hi = from;
    for (int64_t step = 1; hi < n && c->row_slot[rows[hi]] < s; step *= 2)
    {
        lo = hi + 1;
        hi = n - hi > step ? (int32_t) (hi + step) : n;
    }
    while (lo < hi)
    {
        const int32_t mid = lo + (hi - lo) / 2;
        if (c->row_slot[rows[mid]] < s)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

int32_t sp_cone_row_at(const SpCones *c, int32_t k, int32_t s, int32_t *from)
{
    const int32_t t = sp_cone_row_bound(c, k, from ? *from : 0, s);
    if (from) *from = t;
    return t < c->cone[k].n_rows && c->row_slot[sp_cone_rows(c, k)[t]] == s
               ? sp_cone_rows(c, k)[t]
               : -1;
}

/* ---- Cone entries ------------------------------------------------------- */

SpConeEntries sp_cone_entries_exact(const SpWorkspace *ws, bool affine, int32_t i)
{
    SpConeEntries count = {0, 0};
    if (!ws->cone_entries) return count;
    const SpMatrix *M = affine ? &ws->G : &ws->A;
    const int32_t *cols = sp_matrix_cols(M, i);
    for (int64_t p = 0; p < sp_matrix_len(M, i); ++p)
        if (ws->col_tag[cols[p]] & SP_COL_IN_CONE)
        {
            ++count.entries;
            count.weighed += sp_cone_weighs(&ws->cones, cols[p]);
        }
    return count;
}

void sp_cone_entries_col(SpWorkspace *ws, int32_t j, int32_t sign)
{
    const int32_t weighed = sign * sp_cone_weighs(&ws->cones, j);
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    for (int64_t p = 0; p < sp_ws_col_len(ws, j); ++p)
    {
        ws->cone_entries[rows[p]].entries += sign;
        ws->cone_entries[rows[p]].weighed += weighed;
    }
    for (int64_t p = 0; p < sp_ws_col_affine_len(ws, j); ++p)
    {
        SpConeEntries *count = &ws->g_cone_entries[sp_matrix_cols(&ws->GT, j)[p]];
        count->entries += sign;
        count->weighed += weighed;
    }
}

/* The coordinates of direct cone k, placed, weigh as their slots do and enter the
 * cone entries of their rows (slices_changed took them out). */
static void count_cone(SpWorkspace *ws, int32_t k)
{
    const SpConeInfo *cone = &ws->cones.cone[k];
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    for (int32_t s = 0; s < cone->dim; ++s)
    {
        ws->cones.col_weighs[coords[s]] = weighs(cone, s);
        sp_cone_entries_col(ws, coords[s], +1);
    }
}

/* ---- Membership --------------------------------------------------------- */

/* The rows whose slices the change of direct cone k alters, those of A and of G that
 * hold its coordinates: each is reported as a change of its coefficients, its epoch
 * advanced, and their entries in the coordinates leave its cone entries, to enter
 * again where the change places them (count_cone). The rows of an affine cone keep
 * their entries: the cone itself is reported, and its readers read its rows at cone
 * level. */
static void slices_changed(SpWorkspace *ws, int32_t k)
{
    const SpConeInfo *cone = &ws->cones.cone[k];
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    for (int32_t s = 0; s < cone->dim; ++s)
    {
        const int32_t x = coords[s];
        sp_cone_entries_col(ws, x, -1);
        const int32_t *rows = sp_matrix_cols(&ws->AT, x);
        for (int64_t p = 0; p < sp_ws_col_len(ws, x); ++p)
            sp_coefs_changed(ws, rows[p]);
        for (int64_t p = 0; p < sp_ws_col_affine_len(ws, x); ++p)
            sp_affine_coefs_changed(ws, sp_matrix_cols(&ws->GT, x)[p]);
    }
}

/* The columns of `old`, direct cone k's before the change, that no cone holds now
 * leave: a column loses SP_COL_IN_CONE and is reported as a change of its locks (a
 * cone coordinate is not linear, tags.h) and as released, for the schedule's first
 * runs (first_lines.h). */
static void release(SpWorkspace *ws, const int32_t *old, int32_t dim)
{
    SpCones *c = &ws->cones;
    for (int32_t s = 0; s < dim; ++s)
    {
        const int32_t x = old[s];
        if (c->col_slot[x] >= 0) continue;
        c->col_cone[x] = -1;
        ws->col_tag[x] &= (SpColTag) ~SP_COL_IN_CONE;
        sp_changes_emit(&ws->changes, SP_COL_LOCKS, x);
        sp_changes_emit(&ws->changes, SP_COL_RELEASED, x);
    }
}

/* A copy of the columns of direct cone k, each taken out of its slot; NULL when
 * memory runs out (ws->failed). */
static int32_t *unplace(SpWorkspace *ws, int32_t k)
{
    SpCones *c = &ws->cones;
    const SpConeInfo *cone = &c->cone[k];
    int32_t *old =
        malloc((size_t) (cone->dim > 0 ? cone->dim : 1) * sizeof(int32_t));
    if (!old)
    {
        ws->failed = SP_NO_MEMORY;
        return NULL;
    }
    memcpy(old, sp_cone_coords(c, k), (size_t) cone->dim * sizeof(int32_t));
    for (int32_t s = 0; s < cone->dim; ++s) c->col_slot[old[s]] = -1;
    return old;
}

/* Puts the columns old[slots[t]], t < count, in slots 0 .. count - 1 of direct cone
 * k. */
static void place(SpCones *c, int32_t k, const int32_t *old, int32_t count,
                  const int32_t *slots)
{
    int32_t *coords = c->slot + c->cone[k].first;
    for (int32_t t = 0; t < count; ++t)
    {
        const int32_t x = old[slots[t]];
        coords[t] = x;
        c->col_cone[x] = k;
        c->col_slot[x] = t;
    }
}

/* The slots of a cone of this type that hold the entries keep[0 .. count) of its
 * index map, in slot order: the entries themselves, or for PSD every pair of kept
 * indices; NULL when memory runs out. */
static int32_t *kept_slots(SpruceConeType type, int32_t count, const int32_t *keep,
                           int32_t *dim)
{
    *dim =
        type == SPRUCE_PSD ? (int32_t) ((int64_t) count * (count + 1) / 2) : count;
    int32_t *slots = malloc((size_t) (*dim > 0 ? *dim : 1) * sizeof(int32_t));
    if (!slots) return NULL;
    if (type == SPRUCE_PSD)
        for (int32_t a = 0, s = 0; a < count; ++a)
            for (int32_t b = 0; b <= a; ++b)
                slots[s++] = sp_geometry_psd_slot(keep[a], keep[b]);
    else if (count > 0)
        memcpy(slots, keep, (size_t) count * sizeof(int32_t));
    return slots;
}

static void remove_cone(SpWorkspace *ws, int32_t k)
{
    ws->cones.cone[k].live = false;
    ws->cones.cone[k].dim = ws->cones.cone[k].n_rows = 0;
    --ws->cones.live;
    sp_changes_emit(&ws->changes, SP_CONE_REMOVED, k);
}

/* Direct cone k keeps the columns of its entries keep[0 .. count). */
static void restrict_direct(SpWorkspace *ws, int32_t k, int32_t count,
                            const int32_t *keep)
{
    SpCones *c = &ws->cones;
    int32_t dim;
    int32_t *slots = kept_slots(c->cone[k].type, count, keep, &dim);
    if (!slots)
    {
        ws->failed = SP_NO_MEMORY;
        return;
    }
    slices_changed(ws, k);
    const int32_t before = c->cone[k].dim;
    int32_t *old = unplace(ws, k);
    if (old)
    {
        place(c, k, old, dim, slots);
        release(ws, old, before);
        c->coords += dim - before;
        c->cone[k].dim = dim;
        if (c->cone[k].type == SPRUCE_PSD) c->cone[k].order = count;
        count_cone(ws, k);
    }
    free(old);
    free(slots);
}

/* Affine cone k keeps the entries keep[0 .. count) of its index map, increasing,
 * and its rows of G move to their new slots; the rows that left (outside every
 * cone) leave its list. */
static void restrict_affine(SpWorkspace *ws, int32_t k, int32_t count,
                            const int32_t *keep)
{
    SpCones *c = &ws->cones;
    SpConeInfo *cone = &c->cone[k];
    const int32_t entries = sp_cone_indices(cone);
    int32_t *pos = minus_ones(entries);
    if (!pos)
    {
        ws->failed = SP_NO_MEMORY;
        return;
    }
    int32_t *index = c->slot + cone->first;
    for (int32_t t = 0; t < count; ++t)
    {
        pos[keep[t]] = t;
        index[t] = index[keep[t]];
    }
    /* the rows that stay, at the slots of their entries' positions (rows of G leave
     * first): a PSD cone's by rows of the triangle, slots from .. from + i holding
     * X_ij */
    int32_t *rows = c->row + cone->rows, kept = 0;
    int32_t *row_cone = c->row_cone, *row_slot = c->row_slot;
    const int32_t n_rows = cone->n_rows;
    if (cone->type != SPRUCE_PSD)
        for (int32_t t = 0; t < n_rows; ++t)
        {
            const int32_t r = rows[t];
            if (row_cone[r] != k) continue;
            assert(pos[row_slot[r]] >= 0);
            row_slot[r] = pos[row_slot[r]];
            rows[kept++] = r;
        }
    for (int32_t i = 0, t = 0; cone->type == SPRUCE_PSD && t < n_rows; ++i)
    {
        const int32_t from = sp_geometry_psd_slot(i, 0);
        const int32_t base = sp_geometry_psd_slot(pos[i], 0);
        for (; t < n_rows && row_slot[rows[t]] <= from + i; ++t)
        {
            const int32_t r = rows[t];
            if (row_cone[r] != k) continue;
            assert(pos[i] >= 0 && pos[row_slot[r] - from] >= 0);
            row_slot[r] = base + pos[row_slot[r] - from];
            rows[kept++] = r;
        }
    }
    free(pos);
    cone->n_rows = kept;
    const int32_t dim = cone->type == SPRUCE_PSD
                            ? (int32_t) ((int64_t) count * (count + 1) / 2)
                            : count;
    c->coords += dim - cone->dim;
    cone->dim = dim;
    if (cone->type == SPRUCE_PSD) cone->order = count;
}

void sp_ws_cone_restrict(SpWorkspace *ws, int32_t k, int32_t count,
                         const int32_t *keep)
{
    if (ws->cones.cone[k].affine)
        restrict_affine(ws, k, count, keep);
    else
        restrict_direct(ws, k, count, keep);
    if (ws->failed) return;
    if (count == 0)
        remove_cone(ws, k);
    else
        sp_changes_emit(&ws->changes, SP_CONE_COORDS, k);
}

/* Room for `cones` more cones, `slots` more columns or index entries and `rows`
 * more rows of G. */
static bool room(SpCones *c, int32_t cones, int64_t slots, int64_t rows)
{
    if (c->count + cones > c->capacity)
    {
        int64_t capacity = 2 * (int64_t) c->capacity;
        if (capacity < c->count + cones) capacity = c->count + cones;
        if (capacity > INT32_MAX) return false;
        SpConeInfo *grown = realloc(c->cone, (size_t) capacity * sizeof(SpConeInfo));
        if (!grown) return false;
        c->cone = grown;
        c->capacity = (int32_t) capacity;
    }
    if (c->slots + slots > c->slot_capacity)
    {
        int64_t capacity = 2 * c->slot_capacity;
        if (capacity < c->slots + slots) capacity = c->slots + slots;
        int32_t *grown = realloc(c->slot, (size_t) capacity * sizeof(int32_t));
        if (!grown) return false;
        c->slot = grown;
        c->slot_capacity = capacity;
    }
    if (c->rows + rows > c->row_capacity)
    {
        int64_t capacity = 2 * c->row_capacity;
        if (capacity < c->rows + rows) capacity = c->rows + rows;
        int32_t *grown = realloc(c->row, (size_t) (capacity > 0 ? capacity : 1) *
                                             sizeof(int32_t));
        if (!grown) return false;
        c->row = grown;
        c->row_capacity = capacity;
    }
    return true;
}

/* A block of PSD cone k appended after the cones, of order `order`, its columns or
 * index entries `slots` of them taken at the end of the array; returns its index. */
static int32_t append_block(SpCones *c, int32_t k, int32_t order, int32_t slots)
{
    const int32_t block = c->count++;
    c->cone[block] = c->cone[k];
    c->cone[block].order = order;
    c->cone[block].dim = (int32_t) ((int64_t) order * (order + 1) / 2);
    c->cone[block].first = c->slots;
    c->slots += slots;
    c->cone[block].rows = c->rows;
    c->cone[block].n_rows = 0;
    ++c->live;
    return block;
}

/* The blocks of direct cone k, each with the columns of its indices. */
static void split_direct(SpWorkspace *ws, int32_t k, int32_t blocks,
                         const int32_t *start, const int32_t *keep)
{
    SpCones *c = &ws->cones;
    slices_changed(ws, k);
    const int32_t dim = c->cone[k].dim;
    int32_t *old = unplace(ws, k);
    for (int32_t b = 0; old && b < blocks; ++b)
    {
        int32_t size;
        int32_t *slots =
            kept_slots(SPRUCE_PSD, start[b + 1] - start[b], keep + start[b], &size);
        if (!slots)
        {
            ws->failed = SP_NO_MEMORY;
            break;
        }
        const int32_t block = append_block(c, k, start[b + 1] - start[b], size);
        place(c, block, old, size, slots);
        free(slots);
        count_cone(ws, block);
        c->coords += size;
        sp_changes_emit(&ws->changes, SP_CONE_COORDS, block);
    }
    if (old) release(ws, old, dim);
    free(old);
    c->coords -= dim;
}

/* The blocks of affine cone k, each the section of the base on the entries of its
 * indices, its rows of G those of the cone whose indices it holds, in slot order. */
static void split_affine(SpWorkspace *ws, int32_t k, int32_t blocks,
                         const int32_t *start, const int32_t *keep)
{
    SpCones *c = &ws->cones;
    const int32_t order = c->cone[k].order, first = c->count;
    int32_t *block = minus_ones(order), *pos = minus_ones(order);
    if (!block || !pos)
    {
        free(block);
        free(pos);
        ws->failed = SP_NO_MEMORY;
        return;
    }
    for (int32_t b = 0; b < blocks; ++b)
    {
        const int32_t at = append_block(c, k, start[b + 1] - start[b], 0);
        c->cone[at].rows = 0; /* counts its rows of G, below */
        for (int32_t t = start[b]; t < start[b + 1]; ++t)
        {
            block[keep[t]] = b;
            pos[keep[t]] = t - start[b];
            c->slot[c->slots++] = c->slot[c->cone[k].first + keep[t]];
        }
        c->coords += c->cone[at].dim;
    }
    /* each block's rows of G, counted, then laid out in the cone's order, by rows of
     * the triangle: those of row i still in the cone go to the block of index i, at
     * the slots of their positions there (rows of G leave first: none when i is in
     * no block) */
    const int32_t *rows = sp_cone_rows(c, k), n_rows = c->cone[k].n_rows;
    int32_t *row_cone = c->row_cone, *row_slot = c->row_slot;
    for (int32_t i = 0, t = 0; t < n_rows; ++i)
    {
        const int32_t end = sp_geometry_psd_slot(i + 1, 0);
        int32_t count = 0;
        for (; t < n_rows && row_slot[rows[t]] < end; ++t)
            count += row_cone[rows[t]] == k;
        assert(count == 0 || block[i] >= 0);
        if (count > 0) c->cone[first + block[i]].rows += count;
    }
    for (int32_t b = 0; b < blocks; ++b)
    {
        SpConeInfo *cone = &c->cone[first + b];
        const int64_t count = cone->rows;
        cone->rows = c->rows;
        c->rows += count;
    }
    for (int32_t i = 0, t = 0; t < n_rows; ++i)
    {
        const int32_t from = sp_geometry_psd_slot(i, 0), to = first + block[i];
        const int32_t base = sp_geometry_psd_slot(pos[i], 0);
        int32_t *list = block[i] >= 0 ? c->row + c->cone[to].rows : NULL;
        int32_t n = block[i] >= 0 ? c->cone[to].n_rows : 0;
        for (; t < n_rows && row_slot[rows[t]] <= from + i; ++t)
        {
            const int32_t r = rows[t], s = row_slot[r];
            if (row_cone[r] != k) continue;
            assert(list && block[s - from] == block[i]);
            list[n++] = r;
            row_cone[r] = to;
            row_slot[r] = base + pos[s - from];
        }
        if (block[i] >= 0) c->cone[to].n_rows = n;
    }
    for (int32_t b = 0; b < blocks; ++b)
        sp_changes_emit(&ws->changes, SP_CONE_COORDS, first + b);
    free(block);
    free(pos);
    c->coords -= c->cone[k].dim;
}

int32_t sp_ws_cone_split(SpWorkspace *ws, int32_t k, int32_t blocks,
                         const int32_t *start, const int32_t *keep)
{
    SpCones *c = &ws->cones;
    const bool affine = c->cone[k].affine;
    int64_t slots = start[blocks];
    if (!affine)
    {
        slots = 0;
        for (int32_t b = 0; b < blocks; ++b)
            slots += (int64_t) (start[b + 1] - start[b]) *
                     (start[b + 1] - start[b] + 1) / 2;
    }
    if (!room(c, blocks, slots, affine ? c->cone[k].n_rows : 0))
    {
        ws->failed = SP_NO_MEMORY;
        return -1;
    }
    const int32_t first = c->count;
    if (affine)
        split_affine(ws, k, blocks, start, keep);
    else
        split_direct(ws, k, blocks, start, keep);
    if (ws->failed) return -1;
    remove_cone(ws, k);
    return first;
}
