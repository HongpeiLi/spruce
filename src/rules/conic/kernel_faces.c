/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Kernel faces (FAST). A side s of a candidate row that forces as cone_faces asks
 * (sp_forcing_side, sp_forcing_box), whose slices are each supported toward s (the
 * support cache) but for slices σ = w uu' on direct PSD cones, |u_j| equal on S =
 * supp u and |S| >= 2 (sp_geometry_kernel), which lie on the boundary of K* where
 * the cache certifies nothing, restricts each such cone to the face Xu = 0
 * (restrict_kernel): <ee', X> = 0 forces Xe = 0, and the cone loses an order.
 *
 * The pivot p is the index of S whose substitution writes least, by an estimate:
 * an entry of slot (i, p), i != p, spreads over |S| - 1 slots, one of slot (p, p)
 * over |S| (|S| - 1) / 2; the proof row's entries do not count, nor c_pp when a row
 * of one entry fixes X_pp (the primitive moves it into the constant). The least
 * index on ties. The primitive counts the fill exactly and refuses more than
 * kernel_face_fill times the entries of the proof row's slice.
 *
 * Candidates: the rows whose sides, coefficients (cone membership included) or
 * activity changed. */

#include "primitives/coordinates.h"
#include "schedule/rule.h"

#include <stdlib.h>

/* A kernel face's standard multipliers come from a repair that may fail: none with
 * proper_faces 0, as cone_faces takes no proper face then. */
static bool enabled(const SpOptions *o)
{
    return o->rule_kernel_faces != 0.0 && o->proper_faces != 0.0;
}

typedef struct
{
    SpRuleState base;
    SpRowSlices slices;
    int32_t *index, *map; /* S, and per matrix index its place in S or -1 */
    double *sign;         /* the signs of u on S */
    int64_t *estimate;    /* per place in S */
    int64_t capacity;     /* of each of the four, in entries */
    SpIntVec kernels;     /* the row's slices that are kernel patterns */
} State;

static void release(SpRuleState *state)
{
    State *s = (State *) state;
    sp_row_slices_free(&s->slices);
    free(s->index);
    free(s->map);
    free(s->sign);
    free(s->estimate);
    sp_int_free(&s->kernels);
    free(s);
}

static State *state_of(const SpContext *ctx)
{
    if (!*ctx->state)
    {
        State *s = calloc(1, sizeof(State));
        if (!s) return NULL;
        s->base.release = release;
        *ctx->state = &s->base;
    }
    return (State *) *ctx->state;
}

/* Room for a cone of this order; false when memory runs out. */
static bool room(State *s, int32_t order)
{
    const int64_t need = (int64_t) order + 1;
    if (need <= s->capacity) return true;
    int32_t *index = realloc(s->index, (size_t) need * sizeof(int32_t));
    if (index) s->index = index;
    int32_t *map = realloc(s->map, (size_t) need * sizeof(int32_t));
    if (map) s->map = map;
    double *sign = realloc(s->sign, (size_t) need * sizeof(double));
    if (sign) s->sign = sign;
    int64_t *estimate = realloc(s->estimate, (size_t) need * sizeof(int64_t));
    if (estimate) s->estimate = estimate;
    if (!index || !map || !sign || !estimate) return false;
    s->capacity = need;
    return true;
}

/* Whether slice t of the row, on cone k, is a kernel pattern toward the side: S,
 * its signs and the map into s. */
static bool kernel_of(const SpWorkspace *ws, State *s, int32_t t, double sign,
                      int32_t *m, bool *failed)
{
    const int32_t k = s->slices.cone[t];
    const SpConeInfo *cone = &ws->cones.cone[k];
    if (cone->affine || cone->type != SPRUCE_PSD) return false;
    if (!room(s, cone->order))
    {
        *failed = true;
        return false;
    }
    const SpConeShape shape = sp_cone_shape(ws, k);
    double d = 0.0;
    return sp_geometry_kernel(&shape, sp_row_slice(&s->slices, t), sign, s->index,
                              s->sign, m, &d, s->map);
}

/* The pivot column of the kernel face of cone k whose S (m indices) the state
 * holds, for the proof row `row`: the least estimate of fill. */
static int32_t pivot_of(const SpWorkspace *ws, State *s, int32_t k, int32_t row,
                        int32_t m)
{
    const SpConeInfo *cone = &ws->cones.cone[k];
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    const int64_t off = m - 1, pairs = (int64_t) m * (m - 1) / 2;
    for (int32_t a = 0; a < m; ++a) s->estimate[a] = 0;
    for (int32_t slot = 0; slot < cone->dim; ++slot)
    {
        int32_t i, j;
        sp_geometry_psd_pair(slot, &i, &j);
        const int32_t a = s->map[i], b = s->map[j];
        if (a < 0 && b < 0) continue;
        const int32_t x = coords[slot];
        /* the entries the slot spreads: its rows but the proof's, and its cost */
        int64_t count =
            sp_ws_col_len(ws, x) - (a >= 0 && b >= 0) + (ws->c[x] != 0.0);
        if (i == j)
        {
            if (ws->c[x] != 0.0 && sp_fixing_singleton(ws, x, row) >= 0) --count;
            s->estimate[a] += count * pairs;
            continue;
        }
        if (a >= 0) s->estimate[a] += count * off;
        if (b >= 0) s->estimate[b] += count * off;
    }
    int32_t best = 0;
    for (int32_t a = 1; a < m; ++a)
        if (s->estimate[a] < s->estimate[best]) best = a;
    return coords[sp_geometry_psd_slot(s->index[best], s->index[best])];
}

/* Side `side` of row i, forcing as far as its box columns go: when every slice is
 * supported toward it but kernel patterns, and one at least is, a plan per pattern;
 * false otherwise. */
static bool expose(const SpContext *ctx, State *s, int32_t i, SpSide side)
{
    const SpWorkspace *ws = ctx->ws;
    const SpSliceInfo *info;
    const int32_t count = sp_support_slices(ws, false, i, false, &info);
    if (count == 0) return false;
    if (sp_row_slices(ws, i, &s->slices) != SP_OK)
    {
        ctx->plans->failed = true;
        return false;
    }
    /* both group the row's entries by cone in the order of their first entry */
    if (s->slices.count != count) return false;
    const unsigned toward = side == SP_UPPER ? SP_SUPPORT_BELOW : SP_SUPPORT_ABOVE;
    const double sign = side == SP_UPPER ? 1.0 : -1.0;
    bool failed = false;
    s->kernels.count = 0;
    for (int32_t t = 0; t < count && !failed; ++t)
    {
        if (info[t].cone != s->slices.cone[t]) return false;
        if (info[t].flags & toward) continue;
        int32_t m = 0;
        if (!kernel_of(ws, s, t, sign, &m, &failed) ||
            sp_int_push(&s->kernels, t) != SP_OK)
        {
            ctx->plans->failed = ctx->plans->failed || failed;
            return false;
        }
    }
    for (int64_t q = 0; q < s->kernels.count && !failed; ++q)
    {
        const int32_t t = s->kernels.data[q], k = s->slices.cone[t];
        int32_t m = 0;
        if (!kernel_of(ws, s, t, sign, &m, &failed)) continue;
        const int32_t pivot = pivot_of(ws, s, k, i, m);
        const double limit = ctx->options->kernel_face_fill *
                             (double) (s->slices.start[t + 1] - s->slices.start[t]);
        sp_plan_restrict_kernel(ctx->plans, k, i, side, pivot, (int64_t) limit);
    }
    ctx->plans->failed = ctx->plans->failed || failed;
    return s->kernels.count > 0;
}

static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    State *s = state_of(ctx);
    if (!s)
    {
        ctx->plans->failed = true;
        return;
    }
    for (int64_t q = 0; q < ctx->n_rows && !ctx->plans->failed; ++q)
    {
        const int32_t i = ctx->rows[q];
        /* a kernel pattern holds three entries at least */
        if (!sp_ws_row_live(ws, i) || sp_support_entries(ws, false, i) < 3) continue;
        const bool upper = sp_forcing_side(ws, i, SP_UPPER);
        const bool lower = sp_forcing_side(ws, i, SP_LOWER);
        if (upper && sp_forcing_box(ws, i, SP_UPPER) && expose(ctx, s, i, SP_UPPER))
            continue;
        if (lower && sp_forcing_box(ws, i, SP_LOWER)) expose(ctx, s, i, SP_LOWER);
    }
}

const SpRule sp_rule_kernel_faces = {
    "kernel_faces", SP_FAST,
    SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_COEFS) | SP_CHANGE(SP_ROW_ACTIVITY),
    enabled, find};
