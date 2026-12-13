/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The cone tables (cones.h) and the membership functions of the workspace (design
 * §6.5): the only code that changes which coordinates a cone holds. */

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

static PfConeInfo info_of(const PfCone *in, bool affine, int64_t first)
{
    PfConeInfo cone;
    cone.type = in->type;
    cone.dim = in->dim;
    cone.order = in->type == PREFOS_PSD ? in->order : 0;
    cone.alpha = in->type == PREFOS_POW ? in->alpha : 0.0;
    cone.first = first;
    cone.affine = affine;
    cone.live = true;
    return cone;
}

/* Whether slot s of cone `cone` weighs nonzero in its interior vector. */
static bool weighs(const PfConeInfo *cone, int32_t s)
{
    const PfConeShape shape = {cone->type, cone->dim, cone->order, cone->alpha};
    return pf_geometry_probe(&shape, s) != 0.0;
}

PfStatus pf_cones_create(PfCones *c, const PfModel *model)
{
    memset(c, 0, sizeof(*c));
    const int32_t count = model->n_cones + model->n_affine;
    if (count == 0) return PF_OK;
    int64_t slots = 0;
    for (int32_t k = 0; k < model->n_cones; ++k) slots += model->cones[k].dim;
    slots += model->G.rows;
    c->cone = malloc((size_t) count * sizeof(PfConeInfo));
    c->slot = malloc((size_t) (slots > 0 ? slots : 1) * sizeof(int32_t));
    if (model->n_cones > 0)
    {
        c->col_cone = minus_ones(model->n);
        c->col_slot = minus_ones(model->n);
        c->col_weighs = calloc((size_t) (model->n > 0 ? model->n : 1), sizeof(bool));
    }
    if (model->n_affine > 0)
    {
        c->row_cone = minus_ones(model->G.rows);
        c->row_slot = minus_ones(model->G.rows);
    }
    if (!c->cone || !c->slot ||
        (model->n_cones > 0 && (!c->col_cone || !c->col_slot || !c->col_weighs)) ||
        (model->n_affine > 0 && (!c->row_cone || !c->row_slot)))
        return PF_NO_MEMORY;
    c->capacity = c->count = c->live = count;
    c->slot_capacity = c->coords = slots;
    for (int32_t k = 0; k < model->n_cones; ++k)
    {
        const PfCone *in = &model->cones[k];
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
    int32_t r = 0; /* rows of G come cone by cone */
    for (int32_t a = 0; a < model->n_affine; ++a)
    {
        const int32_t k = model->n_cones + a;
        c->cone[k] = info_of(&model->affine[a], true, c->slots);
        for (int32_t s = 0; s < model->affine[a].dim; ++s, ++r)
        {
            c->slot[c->slots++] = r;
            c->row_cone[r] = k;
            c->row_slot[r] = s;
        }
    }
    return PF_OK;
}

void pf_cones_free(PfCones *c)
{
    free(c->cone);
    free(c->slot);
    free(c->col_cone);
    free(c->col_slot);
    free(c->col_weighs);
    free(c->row_cone);
    free(c->row_slot);
    memset(c, 0, sizeof(*c));
}

/* ---- Cone entries ------------------------------------------------------- */

PfConeEntries pf_cone_entries_exact(const PfWorkspace *ws, bool affine, int32_t i)
{
    PfConeEntries count = {0, 0};
    if (!ws->cone_entries) return count;
    const PfMatrix *M = affine ? &ws->G : &ws->A;
    const int32_t *cols = pf_matrix_cols(M, i);
    for (int64_t p = 0; p < pf_matrix_len(M, i); ++p)
        if (ws->col_tag[cols[p]] & PF_COL_IN_CONE)
        {
            ++count.entries;
            count.weighed += pf_cone_weighs(&ws->cones, cols[p]);
        }
    return count;
}

void pf_cone_entries_col(PfWorkspace *ws, int32_t j, int32_t sign)
{
    const int32_t weighed = sign * pf_cone_weighs(&ws->cones, j);
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
    {
        ws->cone_entries[rows[p]].entries += sign;
        ws->cone_entries[rows[p]].weighed += weighed;
    }
    for (int64_t p = 0; p < pf_ws_col_affine_len(ws, j); ++p)
    {
        PfConeEntries *count = &ws->g_cone_entries[pf_matrix_cols(&ws->GT, j)[p]];
        count->entries += sign;
        count->weighed += weighed;
    }
}

/* The coordinates of direct cone k, placed, weigh as their slots do and enter the
 * cone entries of their rows (slices_changed took them out). */
static void count_cone(PfWorkspace *ws, int32_t k)
{
    const PfConeInfo *cone = &ws->cones.cone[k];
    if (cone->affine) return;
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    for (int32_t s = 0; s < cone->dim; ++s)
    {
        ws->cones.col_weighs[coords[s]] = weighs(cone, s);
        pf_cone_entries_col(ws, coords[s], +1);
    }
}

/* ---- Membership --------------------------------------------------------- */

/* The rows whose slices the change of direct cone k alters, those of A and of G
 * that hold its coordinates: each is reported as a change of its coefficients, its
 * epoch advanced (design §6.5), and their entries in the coordinates leave its cone
 * entries, to enter again where the change places them (count_cone). The rows of
 * an affine cone keep their entries: the cone itself is reported, and its readers
 * read its rows at cone level. */
static void slices_changed(PfWorkspace *ws, int32_t k)
{
    const PfConeInfo *cone = &ws->cones.cone[k];
    if (cone->affine) return;
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    for (int32_t s = 0; s < cone->dim; ++s)
    {
        const int32_t x = coords[s];
        if (x < 0) continue;
        pf_cone_entries_col(ws, x, -1);
        const int32_t *rows = pf_matrix_cols(&ws->AT, x);
        for (int64_t p = 0; p < pf_ws_col_len(ws, x); ++p)
            pf_coefs_changed(ws, rows[p]);
        for (int64_t p = 0; p < pf_ws_col_affine_len(ws, x); ++p)
            pf_affine_coefs_changed(ws, pf_matrix_cols(&ws->GT, x)[p]);
    }
}

/* Where coordinate x of a direct (column) or affine (row of G) cone lies. */
static int32_t *cone_of(PfCones *c, bool affine, int32_t x)
{
    return affine ? &c->row_cone[x] : &c->col_cone[x];
}

static int32_t *slot_of(PfCones *c, bool affine, int32_t x)
{
    return affine ? &c->row_slot[x] : &c->col_slot[x];
}

/* The coordinates of `old`, cone k's before the change, that no cone holds now
 * leave: a column loses PF_COL_IN_CONE and is reported as a change of its terms (its
 * locks, design §6.3); a row of G must have left already. */
static void release(PfWorkspace *ws, bool affine, const int32_t *old, int32_t dim)
{
    PfCones *c = &ws->cones;
    for (int32_t s = 0; s < dim; ++s)
    {
        const int32_t x = old[s];
        if (x < 0 || *slot_of(c, affine, x) >= 0) continue;
        assert(!affine); /* rows of G leave through pf_ws_move_affine */
        if (affine) continue;
        *cone_of(c, false, x) = -1;
        ws->col_tag[x] &= (PfColTag) ~PF_COL_IN_CONE;
        pf_changes_emit(&ws->changes, PF_COL_LOCKS, x);
    }
}

/* A copy of the coordinates of cone k, each taken out of its slot; NULL when memory
 * runs out (ws->failed). */
static int32_t *unplace(PfWorkspace *ws, int32_t k)
{
    PfCones *c = &ws->cones;
    const PfConeInfo *cone = &c->cone[k];
    int32_t *old =
        malloc((size_t) (cone->dim > 0 ? cone->dim : 1) * sizeof(int32_t));
    if (!old)
    {
        ws->failed = PF_NO_MEMORY;
        return NULL;
    }
    memcpy(old, pf_cone_coords(c, k), (size_t) cone->dim * sizeof(int32_t));
    for (int32_t s = 0; s < cone->dim; ++s)
        if (old[s] >= 0) *slot_of(c, cone->affine, old[s]) = -1;
    return old;
}

/* Puts the coordinates of old[keep[t]], t < count, in slots 0 .. count - 1 of cone
 * k. */
static void place(PfCones *c, int32_t k, const int32_t *old, int32_t count,
                  const int32_t *keep)
{
    const bool affine = c->cone[k].affine;
    int32_t *coords = c->slot + c->cone[k].first;
    for (int32_t t = 0; t < count; ++t)
    {
        const int32_t x = old[keep[t]];
        coords[t] = x;
        *cone_of(c, affine, x) = k;
        *slot_of(c, affine, x) = t;
    }
}

static void remove_cone(PfWorkspace *ws, int32_t k)
{
    ws->cones.cone[k].live = false;
    ws->cones.cone[k].dim = 0;
    --ws->cones.live;
    pf_changes_emit(&ws->changes, PF_CONE_REMOVED, k);
}

void pf_ws_cone_restrict(PfWorkspace *ws, int32_t k, int32_t order, int32_t count,
                         const int32_t *keep)
{
    PfCones *c = &ws->cones;
    slices_changed(ws, k);
    const int32_t dim = c->cone[k].dim;
    int32_t *old = unplace(ws, k);
    if (!old) return;
    place(c, k, old, count, keep);
    release(ws, c->cone[k].affine, old, dim);
    free(old);
    c->coords += count - c->cone[k].dim;
    c->cone[k].dim = count;
    if (c->cone[k].type == PREFOS_PSD) c->cone[k].order = order;
    count_cone(ws, k);
    if (count == 0)
        remove_cone(ws, k);
    else
        pf_changes_emit(&ws->changes, PF_CONE_COORDS, k);
}

/* Room for `cones` more cones and `slots` more coordinates. */
static bool room(PfCones *c, int32_t cones, int64_t slots)
{
    if (c->count + cones > c->capacity)
    {
        int64_t capacity = 2 * (int64_t) c->capacity;
        if (capacity < c->count + cones) capacity = c->count + cones;
        if (capacity > INT32_MAX) return false;
        PfConeInfo *grown = realloc(c->cone, (size_t) capacity * sizeof(PfConeInfo));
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
    return true;
}

int32_t pf_ws_cone_split(PfWorkspace *ws, int32_t k, int32_t blocks,
                         const int32_t *order, const int32_t *start,
                         const int32_t *keep)
{
    PfCones *c = &ws->cones;
    if (!room(c, blocks, start[blocks]))
    {
        ws->failed = PF_NO_MEMORY;
        return -1;
    }
    slices_changed(ws, k);
    const int32_t dim = c->cone[k].dim, first = c->count;
    int32_t *old = unplace(ws, k);
    if (!old) return -1;
    for (int32_t b = 0; b < blocks; ++b)
    {
        const int32_t block = c->count++, size = start[b + 1] - start[b];
        c->cone[block] = c->cone[k];
        c->cone[block].dim = size;
        c->cone[block].order = order[b];
        c->cone[block].first = c->slots;
        c->slots += size;
        place(c, block, old, size, keep + start[b]);
        count_cone(ws, block);
        ++c->live;
        pf_changes_emit(&ws->changes, PF_CONE_COORDS, block);
    }
    release(ws, c->cone[k].affine, old, dim);
    free(old);
    c->coords += start[blocks] - dim;
    remove_cone(ws, k);
    return first;
}
