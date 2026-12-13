/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Cone faces and sections (design §8, FAST). For each side s of a candidate row i
 * that is exactly 0: one pass over the row checks that every box column takes a
 * bound exactly 0 at the row's extreme toward s (pf_forcing_box), stopping at the
 * first that does not; then the slices of the row, that each is supported toward s.
 * Each slice that exposes a coordinate face is an exposure of its cone; the
 * exposures of one cone in a run give one plan restrict_cone(k, EXPOSED) over their
 * rows, whose face is the intersection of theirs (σ the sum of their slices): the
 * diagonal rows X_ii <= 0 of a PSD cone collapse it at once, and the collapse
 * repairs exactly where faces taken one by one may not. When the rows do not prove
 * the intersection together (pf_exposed_face), each row is planned alone. Each plan
 * checks its rows again when it commits, so a later one sees what an earlier left.
 * A row of one entry with sides exactly [0, 0] on an SOC or RSOC tail coordinate or
 * POW z gives a SECTION, one plan per cone for the rows of a run.
 *
 * Any forcing row restricts every cone it exposes, v1's singleton faces included
 * (Σ_k X^(k)_αα = 0 over several Gram matrices, u_1 + u_2 <= 0 over two RSOC axes).
 * The work is constant per candidate unless a side is exactly 0; then a pass over
 * the row that stops at its first free column, and its slices only when every box
 * column passes. With proper_faces 0 only collapses are taken.
 *
 * Candidates: the rows whose sides, coefficients (cone membership included) or
 * activity (the bounds of their columns) changed. */

#include "primitives/coordinates.h"
#include "schedule/rule.h"

#include <stdlib.h>

static bool enabled(const PfOptions *o)
{
    return o->rule_cone_faces != 0.0;
}

/* A slice that exposes a face: its cone, its row and side (pf_exposed_entry), and
 * whether the face is a collapse. */
typedef struct
{
    int32_t cone, entry, order;
    bool collapse;
} Exposure;

typedef struct
{
    PfRuleState base;
    PfRowSlices slices;
    int32_t *index; /* a PSD face's I */
    int64_t index_capacity;
    Exposure *exposure; /* this run's */
    int64_t count, capacity;
} State;

static void release(PfRuleState *state)
{
    State *s = (State *) state;
    pf_row_slices_free(&s->slices);
    free(s->index);
    free(s->exposure);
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

/* ---- Supports: the adapter ---------------------------------------------- */

/* The slices of row i, grouped by cone in s->slices, and whether each is supported
 * toward `side`: below (σ in K*) for an upper side, above for a lower one. The
 * supports are conic-support's pf_support_slices, its cache at the row's epoch
 * (design §6.8); until that branch merges, this adapter groups the row's entries
 * and certifies each slice with the cone geometry. This is the one call site to
 * switch. Returns false when a slice is not supported that way, or on a failed
 * allocation (*failed). */
static bool supported_toward(const PfWorkspace *ws, int32_t i, PfSide side, State *s,
                             bool *failed)
{
    if (pf_row_slices(ws, i, &s->slices) != PF_OK)
    {
        *failed = true;
        return false;
    }
    const double sign = side == PF_UPPER ? 1.0 : -1.0;
    for (int32_t t = 0; t < s->slices.count; ++t)
    {
        const PfConeShape shape = pf_cone_shape(ws, s->slices.cone[t]);
        const PfSlice slice = pf_row_slice(&s->slices, t);
        const PfGeometryWork work = pf_row_slices_work(&s->slices, &shape, slice.n);
        if (!work.ints)
        {
            *failed = true;
            return false;
        }
        if (pf_geometry_dual(&shape, slice, sign, work) == PF_DUAL_UNCERTIFIED)
            return false;
    }
    return true;
}

/* ---- Faces -------------------------------------------------------------- */

/* The face slice t of the row exposes toward `side`. */
static PfFaceKind face_of(const PfWorkspace *ws, State *s, int32_t t, PfSide side,
                          bool *failed)
{
    const PfConeShape shape = pf_cone_shape(ws, s->slices.cone[t]);
    const PfSlice slice = pf_row_slice(&s->slices, t);
    if (pf_grow((void **) &s->index, &s->index_capacity, shape.order + 1,
                sizeof(int32_t)) != PF_OK)
    {
        *failed = true;
        return PF_FACE_NONE;
    }
    const PfGeometryWork work = pf_row_slices_work(&s->slices, &shape, slice.n);
    if (!work.ints)
    {
        *failed = true;
        return PF_FACE_NONE;
    }
    const double sign = side == PF_UPPER ? 1.0 : -1.0;
    return pf_geometry_face(&shape, slice, sign, s->index, work).kind;
}

/* The faces row i exposes on its side `side`, an exposure per cone; false when the
 * side forces nothing. */
static bool expose(const PfContext *ctx, State *s, int32_t i, PfSide side)
{
    const PfWorkspace *ws = ctx->ws;
    bool failed = false;
    if (!pf_forcing_box(ws, i, side) || !supported_toward(ws, i, side, s, &failed))
    {
        ctx->plans->failed = ctx->plans->failed || failed;
        return false;
    }
    for (int32_t t = 0; t < s->slices.count && !failed; ++t)
    {
        const PfFaceKind face = face_of(ws, s, t, side, &failed);
        if (face == PF_FACE_NONE) continue;
        if (pf_grow((void **) &s->exposure, &s->capacity, s->count + 1,
                    sizeof(Exposure)) != PF_OK)
        {
            failed = true;
            break;
        }
        s->exposure[s->count] =
            (Exposure){s->slices.cone[t], pf_exposed_entry(i, side),
                       (int32_t) s->count, face == PF_FACE_COLLAPSE};
        ++s->count;
    }
    ctx->plans->failed = ctx->plans->failed || failed;
    return true;
}

static int by_cone(const void *a, const void *b)
{
    const Exposure *x = a, *y = b;
    if (x->cone != y->cone) return x->cone < y->cone ? -1 : 1;
    return (x->order > y->order) - (x->order < y->order);
}

/* One exposure alone: a collapse always, a proper face with proper_faces. */
static void plan_one(const PfContext *ctx, const Exposure *e)
{
    if (ctx->options->proper_faces == 0.0 && !e->collapse) return;
    const int32_t i = e->entry >= 0 ? e->entry : -1 - e->entry;
    const PfConeProof proof = {PF_RESTRICT_EXPOSED, i,
                               e->entry >= 0 ? PF_UPPER : PF_LOWER, 0, NULL};
    pf_plan_restrict_cone(ctx->plans, e->cone, &proof);
}

/* The exposures of each cone together, or one by one when together they prove
 * nothing (or, without proper_faces, no collapse). */
static void plan_exposures(const PfContext *ctx, State *s)
{
    Exposure *e = s->exposure;
    const int64_t n = s->count;
    if (n > 1) qsort(e, (size_t) n, sizeof(Exposure), by_cone);
    PfIntVec entries = {0};
    for (int64_t t = 0; t < n && !ctx->plans->failed;)
    {
        int64_t end = t + 1;
        while (end < n && e[end].cone == e[t].cone) ++end;
        bool together = false;
        if (end - t > 1)
        {
            entries.count = 0;
            for (int64_t u = t; u < end; ++u)
                if (pf_int_push(&entries, e[u].entry) != PF_OK)
                    ctx->plans->failed = true;
            const PfConeProof proof = {PF_RESTRICT_EXPOSED, -1, PF_UPPER,
                                       (int32_t) entries.count, entries.data};
            const PfFaceKind face =
                ctx->plans->failed ? PF_FACE_NONE
                                   : pf_exposed_face(ctx->ws, e[t].cone, &proof);
            together = face != PF_FACE_NONE && (ctx->options->proper_faces != 0.0 ||
                                                face == PF_FACE_COLLAPSE);
            if (together) pf_plan_restrict_cone(ctx->plans, e[t].cone, &proof);
        }
        for (int64_t u = t; !together && u < end; ++u) plan_one(ctx, &e[u]);
        t = end;
    }
    pf_int_free(&entries);
}

/* ---- Sections ----------------------------------------------------------- */

typedef struct
{
    int32_t cone, row;
} Section;

static int compare(const void *a, const void *b)
{
    const Section *x = a, *y = b;
    if (x->cone != y->cone) return x->cone < y->cone ? -1 : 1;
    return (x->row > y->row) - (x->row < y->row);
}

/* The rows of one entry with sides exactly [0, 0] on section coordinates, one plan
 * per cone. */
static void sections(const PfContext *ctx, Section *found, int64_t n)
{
    if (n > 1) qsort(found, (size_t) n, sizeof(Section), compare);
    PfIntVec rows = {0};
    for (int64_t t = 0; t < n;)
    {
        rows.count = 0;
        int64_t end = t;
        for (; end < n && found[end].cone == found[t].cone; ++end)
            if (pf_int_push(&rows, found[end].row) != PF_OK)
            {
                ctx->plans->failed = true;
                pf_int_free(&rows);
                return;
            }
        const PfConeProof proof = {PF_RESTRICT_SECTION, -1, PF_LOWER,
                                   (int32_t) rows.count, rows.data};
        pf_plan_restrict_cone(ctx->plans, found[t].cone, &proof);
        t = end;
    }
    pf_int_free(&rows);
}

/* The section coordinate row i holds at zero, as (cone, row); cone -1 when none. */
static Section section_of(const PfWorkspace *ws, int32_t i)
{
    Section none = {-1, i};
    if (!pf_zero_singleton_row(ws, i)) return none;
    const int32_t j = pf_matrix_cols(&ws->A, i)[0];
    const int32_t k = pf_cone_of_col(&ws->cones, j);
    if (k < 0) return none;
    const PfConeShape shape = pf_cone_shape(ws, k);
    if (!pf_section_slot(&shape, ws->cones.col_slot[j])) return none;
    return (Section){k, i};
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    State *s = state_of(ctx);
    Section *found = malloc((size_t) (ctx->n_rows + 1) * sizeof(Section));
    if (!s || !found)
    {
        free(found);
        ctx->plans->failed = true;
        return;
    }
    int64_t n = 0;
    s->count = 0;
    for (int64_t t = 0; t < ctx->n_rows && !ctx->plans->failed; ++t)
    {
        const int32_t i = ctx->rows[t];
        if (!pf_ws_row_live(ws, i)) continue;
        const bool upper = pf_exact_zero(ws->row_hi[i]);
        const bool lower = pf_exact_zero(ws->row_lo[i]);
        if (!upper && !lower) continue;
        const Section section =
            upper && lower ? section_of(ws, i) : (Section){-1, i};
        if (section.cone >= 0)
            found[n++] = section;
        else if (!(upper && expose(ctx, s, i, PF_UPPER)) && lower)
            expose(ctx, s, i, PF_LOWER);
    }
    plan_exposures(ctx, s);
    sections(ctx, found, n);
    free(found);
}

const PfRule pf_rule_cone_faces = {
    "cone_faces", PF_FAST,
    PF_CHANGE(PF_ROW_SIDES) | PF_CHANGE(PF_ROW_COEFS) | PF_CHANGE(PF_ROW_ACTIVITY),
    enabled, find};
