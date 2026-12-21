/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Zero affine coordinates (design §8, TRIVIAL). A coordinate without a row of G,
 * or whose row r has no entry and h_r exactly 0, is identically zero: when e_r lies
 * in K* of its cone (SOC t, RSOC u and v, a PSD diagonal, EXP y and z, POW x and y)
 * it exposes a face, and the coordinates of one cone that do so expose together the
 * face of σ = Σ e_r: restrict_cone (STRUCTURAL); an SOC or RSOC tail coordinate or
 * POW z gives a SECTION; a PSD off-diagonal is the split rule's. With h_r < 0 beyond
 * the tolerance and e_r in K*, the coordinate is a constant outside the cone, and
 * the problem is infeasible (sp_prove_infeasible_affine). One plan per cone: the
 * STRUCTURAL coordinates, or else its SECTION ones, named by their slots; the face
 * moves the cone's other coordinates that it makes zero or orthant to A, where every
 * rule of A takes them (v1 reduces such faces only when every coupled row is zero).
 *
 * Candidates: the rows of G whose entries or h changed, and the affine cones whose
 * coordinates changed (a restriction or a split moves rows of G between cones
 * without changing them), each read whole. A PSD cone is read through its
 * diagonals, once per run, whatever number of its rows changed: only diagonals
 * expose faces, found with their rows of G in one pass of the cone's rows (design
 * §6.7). */

#include "primitives/coordinates.h"
#include "schedule/rule.h"

#include <stdlib.h>

static bool enabled(const SpOptions *o)
{
    return o->rule_zero_affine != 0.0;
}

typedef struct
{
    int32_t cone, section, slot; /* section: 0 STRUCTURAL, 1 SECTION */
} Zero;

static int compare(const void *a, const void *b)
{
    const Zero *x = a, *y = b;
    if (x->cone != y->cone) return x->cone < y->cone ? -1 : 1;
    if (x->section != y->section) return x->section < y->section ? -1 : 1;
    return (x->slot > y->slot) - (x->slot < y->slot);
}

/* Whether the face of the STRUCTURAL slots[0 .. count) may be taken: always a
 * collapse, a proper face with proper_faces. */
static bool allowed(const SpContext *ctx, int32_t k, const int32_t *slots,
                    int32_t count)
{
    if (ctx->options->proper_faces != 0.0) return true;
    const SpWorkspace *ws = ctx->ws;
    const SpConeShape shape = sp_cone_shape(ws, k);
    double *one = malloc((size_t) count * sizeof(double));
    int32_t *index = malloc((size_t) (shape.order + 1) * sizeof(int32_t));
    SpRowSlices scratch = {0};
    const SpGeometryWork work = sp_row_slices_work(&scratch, &shape, count);
    bool collapse = false;
    if (one && index && work.ints)
    {
        for (int32_t t = 0; t < count; ++t) one[t] = 1.0;
        const SpSlice sigma = {count, slots, one};
        collapse = sp_geometry_face(&shape, sigma, 1.0, index, work).kind ==
                   SP_FACE_COLLAPSE;
    }
    free(one);
    free(index);
    sp_row_slices_free(&scratch);
    return collapse;
}

/* The plan of one form over the slots zero[0 .. count), all of cone k; false when
 * proper_faces forbids its face. */
static bool propose(const SpContext *ctx, const Zero *zero, int64_t count,
                    SpIntVec *slots)
{
    const int32_t k = zero[0].cone, section = zero[0].section;
    slots->count = 0;
    for (int64_t t = 0; t < count; ++t)
        if (sp_int_push(slots, zero[t].slot) != SP_OK)
        {
            ctx->plans->failed = true;
            return true;
        }
    if (!section && !allowed(ctx, k, slots->data, (int32_t) slots->count))
        return false;
    const SpConeProof proof = {section ? SP_RESTRICT_SECTION
                                       : SP_RESTRICT_STRUCTURAL,
                               -1, SP_LOWER, (int32_t) slots->count, slots->data};
    sp_plan_restrict_cone(ctx->plans, k, &proof);
    return true;
}

typedef struct
{
    SpRuleState base;
    SpConeSet psd;   /* PSD cones read through their diagonals */
    SpConeSet whole; /* other cones read row by row */
    Zero *zero;      /* this run's zero coordinates */
    int64_t count, capacity;
} State;

static void release(SpRuleState *state)
{
    State *s = (State *) state;
    sp_cone_set_free(&s->psd);
    sp_cone_set_free(&s->whole);
    free(s->zero);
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

/* Slot `slot` of cone k, with its row of G r (-1: none), empty: a zero to
 * restrict, or a constant that proves infeasibility. */
static void classify(const SpContext *ctx, State *s, int32_t k, int32_t slot,
                     int32_t r, bool dual, bool section)
{
    const SpWorkspace *ws = ctx->ws;
    if (r >= 0 && !sp_exact_zero(ws->h[r]))
    {
        if (dual && sp_lt(ws->h[r], 0.0, &ws->nm))
            sp_plan_infeasible_affine(ctx->plans, r);
    }
    else if (dual || section)
    {
        if (sp_grow((void **) &s->zero, &s->capacity, s->count + 1, sizeof(Zero)) !=
            SP_OK)
        {
            ctx->plans->failed = true;
            return;
        }
        s->zero[s->count++] = (Zero) {k, dual ? 0 : 1, slot};
    }
}

/* Slot `slot` of cone k, with its row of G r (-1: none), unless the row has
 * entries. */
static void consider(const SpContext *ctx, State *s, int32_t k, int32_t slot,
                     int32_t r)
{
    if (r >= 0 && sp_ws_affine_len(ctx->ws, r) > 0) return;
    const SpConeShape shape = sp_cone_shape(ctx->ws, k);
    classify(ctx, s, k, slot, r, sp_geometry_unit_dual(&shape, slot),
             sp_section_slot(&shape, slot));
}

/* Adds cone k to the cones read whole, a PSD one to those read through their
 * diagonals. */
static void read_whole(const SpContext *ctx, State *s, int32_t k)
{
    const SpWorkspace *ws = ctx->ws;
    SpConeSet *set = ws->cones.cone[k].type == SPRUCE_PSD ? &s->psd : &s->whole;
    if (!sp_cone_set_has(set, k) && !sp_cone_set_add(set, ws->cones.count, k))
        ctx->plans->failed = true;
}

/* The candidate coordinates that are empty: those of the candidate rows, and of the
 * candidate cones every one; a PSD cone's are its diagonals, read once per cone (its
 * off-diagonal zero coordinates are the split rule's). */
static void gather(const SpContext *ctx, State *s)
{
    const SpWorkspace *ws = ctx->ws;
    const SpCones *c = &ws->cones;
    s->count = 0;
    for (int64_t t = 0; t < ctx->n_cones; ++t)
    {
        const int32_t k = ctx->cones[t];
        if (c->cone[k].live && c->cone[k].affine) read_whole(ctx, s, k);
    }
    for (int64_t t = 0; t < ctx->n_affine_rows; ++t)
    {
        const int32_t r = ctx->affine_rows[t];
        const int32_t k = sp_cone_of_row(c, r);
        if (k < 0 || sp_cone_set_has(&s->psd, k) || sp_cone_set_has(&s->whole, k) ||
            !sp_ws_affine_live(ws, r) || sp_ws_affine_len(ws, r) > 0)
            continue;
        if (c->cone[k].type == SPRUCE_PSD)
            read_whole(ctx, s, k);
        else
            consider(ctx, s, k, c->row_slot[r], r);
    }
    for (int64_t t = 0; t < s->whole.list.count; ++t)
    {
        /* every slot, with its row of G if it has one */
        const int32_t k = s->whole.list.data[t];
        const int32_t *rows = sp_cone_rows(c, k), n_rows = c->cone[k].n_rows;
        for (int32_t slot = 0, u = 0; slot < c->cone[k].dim; ++slot)
            consider(ctx, s, k, slot,
                     u < n_rows && c->row_slot[rows[u]] == slot ? rows[u++] : -1);
    }
    sp_cone_set_clear(&s->whole);
    for (int64_t t = 0; t < s->psd.list.count; ++t)
    {
        const int32_t k = s->psd.list.data[t];
        for (int32_t i = 0, from = 0; i < c->cone[k].order; ++i)
        {
            const int32_t slot = sp_geometry_psd_slot(i, i);
            const int32_t r = sp_cone_row_at(c, k, slot, &from);
            if (r < 0 || sp_ws_affine_len(ws, r) == 0)
                classify(ctx, s, k, slot, r, true, false);
        }
    }
    sp_cone_set_clear(&s->psd);
}

static void find(const SpContext *ctx)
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
    SpIntVec slots = {0};
    for (int64_t t = 0; t < n;)
    {
        int64_t mid = t, end = t;
        while (mid < n && zero[mid].cone == zero[t].cone && !zero[mid].section)
            ++mid;
        end = mid;
        while (end < n && zero[end].cone == zero[t].cone) ++end;
        /* the face, which takes the sections with it; or else the sections */
        if ((mid == t || !propose(ctx, zero + t, mid - t, &slots)) && end > mid)
            propose(ctx, zero + mid, end - mid, &slots);
        t = end;
    }
    sp_int_free(&slots);
}

const SpRule sp_rule_zero_affine = {
    "zero_affine", SP_TRIVIAL,
    SP_CHANGE(SP_AFFINE_COEFS) | SP_CHANGE(SP_CONE_COORDS), enabled, find};
