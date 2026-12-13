/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* split_cone(k, P): replaces PSD cone k by its blocks P (design §7).
 *
 * P is the set of components of the graph on the cone's matrix indices whose edges
 * are its off-diagonal coordinates that are not structurally zero
 * (pf_psd_blocks): a row of G identically zero, or a column held at 0 by a row of
 * one entry with sides exactly 0. The primitive computes P itself, so no other
 * partition can be proposed, and rejects one block. A matrix whose cross entries
 * are zero is PSD exactly when each diagonal block is.
 *
 * Forward. Each block of order two or more becomes a PSD cone appended after the
 * others, its slots in the svec order of its indices (pf_ws_cone_split); a block of
 * order one is an orthant coordinate: a box column with the lower bound 0, or a row
 * g_r'x >= -h_r of A; the cross coordinates leave, a row of G removed, a column at
 * value 0 with the row of one entry that held it; cone k goes.
 *
 * Record:
 *
 *   (k, alpha) (order, blocks of order two or more) (dim, affine)
 *   (x, b)...        the coordinates in slot order; b their block, -1 for a cross
 *                    coordinate, -2 for the block of order one
 *   (M, 0) (m, 0)    the rows of G of the blocks of order one, moved to A as rows
 *   (r, 0)...        m, m + 1, ...
 *   (R, 0) (r, 0)... the cross rows of G, removed
 *   (Z, 0) Z columns the direct cross coordinates, each with its row of one entry
 *                    (pf_record_zero_column)
 *
 * Inverses, all exact. PRIMAL and RAY: cross coordinates 0. DUAL: ẑ = 0 on the
 * cross rows of G and ẑ_r = y of its row for a moved one; a direct cross
 * coordinate's row of one entry takes its gradient, y_s = -(∇f_c + Σ_{r≠s} a_rc y_r
 * + g_c'ẑ) / a_sc, so that its cone multiplier is 0 and -z_K is block diagonal with
 * the blocks' multipliers, in K* exactly when each is. FARKAS the same without the
 * gradient. */

#include "coordinates.h"

#include <stdlib.h>
#include <string.h>

#define SPLIT_HEADER 3

enum
{
    CROSS = -1, /* between two blocks */
    SCALAR = -2 /* the diagonal of a block of order one */
};

typedef struct
{
    int32_t order, dim, blocks, big; /* blocks of order >= 2 */
    int32_t *block;                  /* per index */
    int32_t *size;                   /* per block: its order */
    int32_t *number;                 /* per block: its cone among the big ones */
    int32_t *of_slot;                /* per slot: block number, CROSS or SCALAR */
} Split;

static void release(Split *p)
{
    free(p->block);
    free(p->size);
    free(p->number);
    free(p->of_slot);
}

/* The blocks of cone k and the fate of every slot; PF_REJECTED for one block. */
static PfStatus partition(const PfWorkspace *ws, int32_t k, Split *p)
{
    memset(p, 0, sizeof(*p));
    const PfConeInfo *cone = &ws->cones.cone[k];
    if (cone->type != PREFOS_PSD || cone->order < 2) return PF_REJECTED;
    p->order = cone->order;
    p->dim = cone->dim;
    const size_t order = (size_t) p->order;
    p->block = malloc(order * sizeof(int32_t));
    p->size = calloc(order, sizeof(int32_t));
    p->number = malloc(order * sizeof(int32_t));
    p->of_slot = malloc((size_t) p->dim * sizeof(int32_t));
    if (!p->block || !p->size || !p->number || !p->of_slot) return PF_NO_MEMORY;
    p->blocks = pf_psd_blocks(ws, k, p->block);
    if (p->blocks < 2) return PF_REJECTED;
    for (int32_t i = 0; i < p->order; ++i) ++p->size[p->block[i]];
    for (int32_t b = 0; b < p->blocks; ++b)
        p->number[b] = p->size[b] >= 2 ? p->big++ : -1;
    for (int32_t s = 0; s < p->dim; ++s)
    {
        int32_t i, j;
        pf_geometry_psd_pair(s, &i, &j);
        const int32_t b = p->block[i];
        p->of_slot[s] = b != p->block[j] ? CROSS : p->size[b] == 1 ? SCALAR : b;
    }
    return PF_OK;
}

static void record(PfWorkspace *ws, int32_t k, const Split *p)
{
    PfTape *tape = ws->tape;
    const PfConeInfo *cone = &ws->cones.cone[k];
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    const bool affine = cone->affine;
    pf_tape_begin(tape, PF_REC_SPLIT_CONE);
    pf_tape_push(tape, k, cone->alpha);
    pf_tape_push(tape, p->order, (double) p->big);
    pf_tape_push(tape, p->dim, affine ? 1.0 : 0.0);
    int32_t scalars = 0, cross = 0;
    for (int32_t s = 0; s < p->dim; ++s)
    {
        pf_tape_push(tape, coords[s], (double) p->of_slot[s]);
        scalars += p->of_slot[s] == SCALAR;
        cross += p->of_slot[s] == CROSS;
    }
    pf_tape_push(tape, affine ? scalars : 0, 0.0);
    pf_tape_push(tape, ws->m, 0.0);
    for (int32_t s = 0; affine && s < p->dim; ++s)
        if (p->of_slot[s] == SCALAR) pf_tape_push(tape, coords[s], 0.0);
    pf_tape_push(tape, affine ? cross : 0, 0.0);
    for (int32_t s = 0; affine && s < p->dim; ++s)
        if (p->of_slot[s] == CROSS) pf_tape_push(tape, coords[s], 0.0);
    pf_tape_push(tape, affine ? 0 : cross, 0.0);
    for (int32_t s = 0; !affine && s < p->dim; ++s)
        if (p->of_slot[s] == CROSS)
            pf_record_zero_column(tape, ws, coords[s],
                                  pf_zero_singleton(ws, coords[s]));
    pf_tape_end(tape);
}

/* The blocks of order two or more as pf_ws_cone_split takes them: their orders,
 * and their slots, which in slot order are the svec order of each block's indices
 * (the row-major lower triangle, indices increasing). */
static PfStatus split(PfWorkspace *ws, int32_t k, const Split *p)
{
    const size_t big = (size_t) p->big + 1;
    int32_t *order = malloc(big * sizeof(int32_t));
    int32_t *start = calloc(big, sizeof(int32_t));
    int32_t *fill = malloc(big * sizeof(int32_t));
    int32_t *keep = malloc((size_t) p->dim * sizeof(int32_t));
    PfStatus status = order && start && fill && keep ? PF_OK : PF_NO_MEMORY;
    if (status == PF_OK)
    {
        for (int32_t b = 0; b < p->blocks; ++b)
            if (p->number[b] >= 0)
            {
                order[p->number[b]] = p->size[b];
                start[p->number[b] + 1] = p->size[b] * (p->size[b] + 1) / 2;
            }
        for (int32_t c = 0; c < p->big; ++c) start[c + 1] += start[c];
        memcpy(fill, start, big * sizeof(int32_t));
        for (int32_t s = 0; s < p->dim; ++s)
            if (p->of_slot[s] >= 0) keep[fill[p->number[p->of_slot[s]]]++] = s;
        if (p->big > 0)
            pf_ws_cone_split(ws, k, p->big, order, start, keep);
        else
            pf_ws_cone_restrict(ws, k, 0, 0, NULL);
        status = ws->failed ? PF_NO_MEMORY : PF_OK;
    }
    free(order);
    free(start);
    free(fill);
    free(keep);
    return status;
}

PfStatus pf_split_cone(PfWorkspace *ws, int32_t k)
{
    if (k < 0 || k >= ws->cones.count || !ws->cones.cone[k].live) return PF_REJECTED;
    if (ws->tape->failed) return PF_NO_MEMORY;
    Split p;
    PfStatus status = partition(ws, k, &p);
    if (status != PF_OK)
    {
        release(&p);
        return status;
    }
    const bool affine = ws->cones.cone[k].affine;
    int32_t *old = malloc((size_t) p.dim * sizeof(int32_t));
    int32_t *single = malloc((size_t) p.dim * sizeof(int32_t));
    if (!old || !single)
    {
        free(old);
        free(single);
        release(&p);
        return PF_NO_MEMORY;
    }
    memcpy(old, pf_cone_coords(&ws->cones, k), (size_t) p.dim * sizeof(int32_t));
    for (int32_t s = 0; s < p.dim; ++s)
        single[s] =
            !affine && p.of_slot[s] == CROSS ? pf_zero_singleton(ws, old[s]) : -1;
    record(ws, k, &p);
    status = ws->tape->failed ? PF_NO_MEMORY : PF_OK;
    for (int32_t s = 0; status == PF_OK && affine && s < p.dim; ++s)
        if (p.of_slot[s] == SCALAR)
            pf_ws_move_affine(ws, old[s], PF_AFFINE_AT_LEAST);
        else if (p.of_slot[s] == CROSS)
            pf_ws_remove_affine(ws, old[s]);
    if (status == PF_OK && !ws->failed) status = split(ws, k, &p);
    for (int32_t s = 0; status == PF_OK && !affine && s < p.dim; ++s)
        if (p.of_slot[s] == SCALAR)
            pf_ws_set_bound(ws, old[s], PF_LOWER, 0.0);
        else if (p.of_slot[s] == CROSS)
        {
            pf_ws_remove_col(ws, old[s], PF_COL_FIXED);
            pf_ws_remove_row(ws, single[s]);
        }
    free(old);
    free(single);
    release(&p);
    return status == PF_OK && ws->failed ? PF_NO_MEMORY : status;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    int32_t dim, moved, first_row, removed, zero;
    const int32_t *moved_row, *removed_row;
    int64_t columns;
} SplitRecord;

static SplitRecord decode(const PfRecord *r)
{
    SplitRecord d;
    d.dim = r->idx[2];
    int64_t at = SPLIT_HEADER + d.dim;
    d.moved = r->idx[at];
    d.first_row = r->idx[at + 1];
    d.moved_row = r->idx + at + 2;
    at += 2 + d.moved;
    d.removed = r->idx[at];
    d.removed_row = r->idx + at + 1;
    at += 1 + d.removed;
    d.zero = r->idx[at];
    d.columns = at + 1;
    return d;
}

static void undo_primal(const PfRecord *record, PfRecoverState *s)
{
    const SplitRecord d = decode(record);
    int64_t at = d.columns;
    for (int32_t t = 0; t < d.zero; ++t)
    {
        PfZeroColumn c;
        at = pf_decode_zero_column(record, at, &c);
        s->x[c.j] = 0.0;
    }
}

static void multipliers(const PfRecord *record, PfRecoverState *s, bool gradient)
{
    const SplitRecord d = decode(record);
    for (int32_t t = 0; s->affine_z && t < d.moved; ++t)
        s->affine_z[d.moved_row[t]] = s->y[d.first_row + t];
    for (int32_t t = 0; s->affine_z && t < d.removed; ++t)
        s->affine_z[d.removed_row[t]] = 0.0;
    int64_t at = d.columns;
    for (int32_t t = 0; t < d.zero; ++t)
    {
        PfZeroColumn c;
        at = pf_decode_zero_column(record, at, &c);
        pf_zero_column_dual(&c, s, gradient);
    }
}

static void undo_dual(const PfRecord *record, PfRecoverState *s)
{
    multipliers(record, s, true);
}

static void undo_farkas(const PfRecord *record, PfRecoverState *s)
{
    multipliers(record, s, false);
}

const PfRecordOps pf_split_cone_ops = {
    "split_cone", PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY,
    undo_primal,  undo_dual,
    undo_farkas,  undo_primal};
