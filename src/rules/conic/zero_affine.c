/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Zero affine coordinates (design §8, TRIVIAL). A row r of G without entries and
 * with h_r exactly 0 is a coordinate that is identically zero: when e_r lies in K*
 * of its cone (SOC t, RSOC u and v, a PSD diagonal, EXP y and z, POW x and y) it
 * exposes a face, and the rows of one cone that do so expose together the face of
 * σ = Σ e_r: restrict_cone (STRUCTURAL); an SOC or RSOC tail coordinate or POW z
 * gives a SECTION; a PSD off-diagonal is the split rule's. With h_r < 0 beyond the
 * tolerance and e_r in K*, the coordinate is a constant outside the cone, and the
 * problem is infeasible (pf_prove_infeasible_affine). One plan per cone: the
 * STRUCTURAL rows, or else its SECTION rows; the face moves the cone's other rows
 * that it makes zero or orthant to A, where every rule of A takes them (v1 reduces
 * such faces only when every coupled row is zero).
 *
 * Candidates: the rows of G whose entries or h changed, and the affine cones whose
 * coordinates changed (a restriction or a split moves rows of G between cones
 * without changing them), each read whole. A PSD cone is read through its diagonal
 * rows, once per run, whatever number of its rows changed: only diagonals expose
 * faces. With proper_faces 0, only collapses are taken. */

#include "primitives/coordinates.h"
#include "schedule/rule.h"

#include <stdlib.h>

static bool enabled(const PfOptions *o)
{
    return o->rule_zero_affine != 0.0;
}

typedef struct
{
    int32_t cone, section, row; /* section: 0 STRUCTURAL, 1 SECTION */
} Zero;

static int compare(const void *a, const void *b)
{
    const Zero *x = a, *y = b;
    if (x->cone != y->cone) return x->cone < y->cone ? -1 : 1;
    if (x->section != y->section) return x->section < y->section ? -1 : 1;
    return (x->row > y->row) - (x->row < y->row);
}

/* Whether the face of the STRUCTURAL rows zero[0 .. count) may be taken: always a
 * collapse, a proper face with proper_faces. */
static bool allowed(const PfContext *ctx, int32_t k, const int32_t *rows,
                    int32_t count)
{
    if (ctx->options->proper_faces != 0.0) return true;
    const PfWorkspace *ws = ctx->ws;
    const PfConeShape shape = pf_cone_shape(ws, k);
    int32_t *slot = malloc((size_t) count * sizeof(int32_t));
    double *one = malloc((size_t) count * sizeof(double));
    int32_t *index = malloc((size_t) (shape.order + 1) * sizeof(int32_t));
    PfRowSlices scratch = {0};
    const PfGeometryWork work = pf_row_slices_work(&scratch, &shape, count);
    bool collapse = false;
    if (slot && one && index && work.ints)
    {
        for (int32_t t = 0; t < count; ++t)
        {
            slot[t] = ws->cones.row_slot[rows[t]];
            one[t] = 1.0;
        }
        const PfSlice sigma = {count, slot, one};
        collapse = pf_geometry_face(&shape, sigma, 1.0, index, work).kind ==
                   PF_FACE_COLLAPSE;
    }
    free(slot);
    free(one);
    free(index);
    pf_row_slices_free(&scratch);
    return collapse;
}

/* The plan of one form over the rows zero[0 .. count), all of cone k; false when
 * proper_faces forbids its face. */
static bool propose(const PfContext *ctx, const Zero *zero, int64_t count,
                    PfIntVec *rows)
{
    const int32_t k = zero[0].cone, section = zero[0].section;
    rows->count = 0;
    for (int64_t t = 0; t < count; ++t)
        if (pf_int_push(rows, zero[t].row) != PF_OK)
        {
            ctx->plans->failed = true;
            return true;
        }
    if (!section && !allowed(ctx, k, rows->data, (int32_t) rows->count))
        return false;
    const PfConeProof proof = {section ? PF_RESTRICT_SECTION
                                       : PF_RESTRICT_STRUCTURAL,
                               -1, PF_LOWER, (int32_t) rows->count, rows->data};
    pf_plan_restrict_cone(ctx->plans, k, &proof);
    return true;
}

typedef struct
{
    PfRuleState base;
    PfConeSet psd;   /* PSD cones read through their diagonals */
    PfConeSet whole; /* other cones read row by row */
    Zero *zero;      /* this run's zero rows */
    int64_t count, capacity;
} State;

static void release(PfRuleState *state)
{
    State *s = (State *) state;
    pf_cone_set_free(&s->psd);
    pf_cone_set_free(&s->whole);
    free(s->zero);
    free(s);
}

static State *state_of(const PfContext *ctx)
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

/* Row r of G, empty, of cone k: a zero to restrict, or a constant that proves
 * infeasibility. */
static void classify(const PfContext *ctx, State *s, int32_t k, int32_t r, bool dual,
                     bool section)
{
    const PfWorkspace *ws = ctx->ws;
    if (!pf_exact_zero(ws->h[r]))
    {
        if (dual && pf_lt(ws->h[r], 0.0, &ws->nm))
            pf_plan_infeasible_affine(ctx->plans, r);
    }
    else if (dual || section)
    {
        if (pf_grow((void **) &s->zero, &s->capacity, s->count + 1, sizeof(Zero)) !=
            PF_OK)
        {
            ctx->plans->failed = true;
            return;
        }
        s->zero[s->count++] = (Zero){k, dual ? 0 : 1, r};
    }
}

/* Row r of G, of cone k, unless it has entries. */
static void consider(const PfContext *ctx, State *s, int32_t k, int32_t r)
{
    if (pf_ws_affine_len(ctx->ws, r) > 0) return;
    const PfConeShape shape = pf_cone_shape(ctx->ws, k);
    const int32_t slot = ctx->ws->cones.row_slot[r];
    classify(ctx, s, k, r, pf_unit_dual(&shape, slot),
             pf_section_slot(&shape, slot));
}

/* Adds cone k to the cones read whole, a PSD one to those read through their
 * diagonals. */
static void read_whole(const PfContext *ctx, State *s, int32_t k)
{
    const PfWorkspace *ws = ctx->ws;
    PfConeSet *set = ws->cones.cone[k].type == PREFOS_PSD ? &s->psd : &s->whole;
    if (!pf_cone_set_has(set, k) && !pf_cone_set_add(set, ws->cones.count, k))
        ctx->plans->failed = true;
}

/* The candidate rows of G that are empty: those of the candidate rows, and of the
 * candidate cones every row; a PSD cone's are its diagonal rows, read once per cone
 * (its off-diagonal zero rows are the split rule's). */
static void gather(const PfContext *ctx, State *s)
{
    const PfWorkspace *ws = ctx->ws;
    s->count = 0;
    for (int64_t t = 0; t < ctx->n_cones; ++t)
    {
        const int32_t k = ctx->cones[t];
        if (ws->cones.cone[k].live && ws->cones.cone[k].affine)
            read_whole(ctx, s, k);
    }
    for (int64_t t = 0; t < ctx->n_affine_rows; ++t)
    {
        const int32_t r = ctx->affine_rows[t];
        const int32_t k = pf_cone_of_row(&ws->cones, r);
        if (k < 0 || pf_cone_set_has(&s->psd, k) || pf_cone_set_has(&s->whole, k) ||
            !pf_ws_affine_live(ws, r) || pf_ws_affine_len(ws, r) > 0)
            continue;
        if (ws->cones.cone[k].type == PREFOS_PSD)
            read_whole(ctx, s, k);
        else
            consider(ctx, s, k, r);
    }
    for (int64_t t = 0; t < s->whole.list.count; ++t)
    {
        const int32_t k = s->whole.list.data[t];
        const int32_t *coords = pf_cone_coords(&ws->cones, k);
        for (int32_t slot = 0; slot < ws->cones.cone[k].dim; ++slot)
            if (coords[slot] >= 0) consider(ctx, s, k, coords[slot]);
    }
    pf_cone_set_clear(&s->whole);
    for (int64_t t = 0; t < s->psd.list.count; ++t)
    {
        const int32_t k = s->psd.list.data[t];
        const int32_t *coords = pf_cone_coords(&ws->cones, k);
        for (int32_t i = 0; i < ws->cones.cone[k].order; ++i)
        {
            const int32_t r = coords[pf_geometry_psd_slot(i, i)];
            if (pf_ws_affine_len(ws, r) == 0) classify(ctx, s, k, r, true, false);
        }
    }
    pf_cone_set_clear(&s->psd);
}

static void find(const PfContext *ctx)
{
    State *s = state_of(ctx);
    if (!s)
    {
        ctx->plans->failed = true;
        return;
    }
    gather(ctx, s);
    Zero *zero = s->zero;
    const int64_t n = s->count;
    if (n > 1) qsort(zero, (size_t) n, sizeof(Zero), compare);
    PfIntVec rows = {0};
    for (int64_t t = 0; t < n;)
    {
        int64_t mid = t, end = t;
        while (mid < n && zero[mid].cone == zero[t].cone && !zero[mid].section)
            ++mid;
        end = mid;
        while (end < n && zero[end].cone == zero[t].cone) ++end;
        /* the face, which takes the sections with it; or else the sections */
        if ((mid == t || !propose(ctx, zero + t, mid - t, &rows)) && end > mid)
            propose(ctx, zero + mid, end - mid, &rows);
        t = end;
    }
    pf_int_free(&rows);
}

const PfRule pf_rule_zero_affine = {
    "zero_affine", PF_TRIVIAL,
    PF_CHANGE(PF_AFFINE_COEFS) | PF_CHANGE(PF_CONE_COORDS), enabled, find};
