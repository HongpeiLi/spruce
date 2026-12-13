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
 *   (k, alpha) (order, blocks of order two or more) (dim, affine) (m, out)
 *   (x, b)...        the coordinates that leave, in slot order: b = -1 for a cross
 *                    coordinate, -2 for a block of order one; of an affine cone,
 *                    the latter rows of G became the rows m, m + 1, ... of A, in
 *                    slot order, and the cross rows were removed. The coordinates
 *                    that stay keep their columns and rows of G, and need nothing.
 *   (Z, 0) Z columns the direct cross coordinates, each with its row of one entry
 *                    (pf_record_zero_column)
 *
 * The work is one pass over the slots, which pf_ws_cone_split needs anyway, and
 * the rest in the coordinates that leave.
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

#define SPLIT_HEADER 4

enum
{
    CROSS = -1, /* between two blocks */
    SCALAR = -2 /* the diagonal of a block of order one */
};

/* A coordinate that leaves: its slot's coordinate, its fate, and for a direct
 * cross one the row of one entry that holds it. */
typedef struct
{
    int32_t x, fate, single;
} Out;

typedef struct
{
    int32_t order, dim, blocks, big; /* blocks of order >= 2 */
    int32_t *block;                  /* per index */
    int32_t *size;                   /* per block: its order */
    int32_t *number;                 /* per block: its cone among the big ones */
    int32_t *cone_order, *start;     /* per big block: order, first place in keep */
    int32_t *keep;                   /* the slots kept, block by block */
    Out *out;                        /* the coordinates that leave, in slot order */
    int64_t n_out;
} Split;

static void release(Split *p)
{
    free(p->block);
    free(p->size);
    free(p->number);
    free(p->cone_order);
    free(p->start);
    free(p->keep);
    free(p->out);
}

/* The blocks of cone k, the slots each big one keeps (in slot order, which is the
 * svec order of its indices) and the coordinates that leave; PF_REJECTED for one
 * block. */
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
    if (!p->block || !p->size || !p->number) return PF_NO_MEMORY;
    p->blocks = pf_psd_blocks(ws, k, p->block);
    if (p->blocks < 2) return PF_REJECTED;
    for (int32_t i = 0; i < p->order; ++i) ++p->size[p->block[i]];
    for (int32_t b = 0; b < p->blocks; ++b)
        p->number[b] = p->size[b] >= 2 ? p->big++ : -1;
    /* the kept slots, as pf_ws_cone_split takes them */
    const size_t big = (size_t) p->big + 1;
    p->cone_order = malloc(big * sizeof(int32_t));
    p->start = calloc(big, sizeof(int32_t));
    int32_t *fill = malloc(big * sizeof(int32_t));
    int64_t kept = 0;
    for (int32_t b = 0; b < p->blocks; ++b)
        if (p->number[b] >= 0) kept += (int64_t) p->size[b] * (p->size[b] + 1) / 2;
    p->keep = malloc((size_t) (kept > 0 ? kept : 1) * sizeof(int32_t));
    p->out = malloc((size_t) (p->dim - kept > 0 ? p->dim - kept : 1) * sizeof(Out));
    if (!p->cone_order || !p->start || !fill || !p->keep || !p->out)
    {
        free(fill);
        return PF_NO_MEMORY;
    }
    for (int32_t b = 0; b < p->blocks; ++b)
        if (p->number[b] >= 0)
        {
            p->cone_order[p->number[b]] = p->size[b];
            p->start[p->number[b] + 1] = p->size[b] * (p->size[b] + 1) / 2;
        }
    for (int32_t c = 0; c < p->big; ++c) p->start[c + 1] += p->start[c];
    memcpy(fill, p->start, big * sizeof(int32_t));
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    for (int32_t i = 0, s = 0; i < p->order; ++i)
    {
        const int32_t b = p->block[i], n = p->number[b];
        for (int32_t j = 0; j <= i; ++j, ++s)
            if (b != p->block[j])
                p->out[p->n_out++] = (Out){coords[s], CROSS, -1};
            else if (n < 0)
                p->out[p->n_out++] = (Out){coords[s], SCALAR, -1};
            else
                p->keep[fill[n]++] = s;
    }
    free(fill);
    for (int64_t t = 0; !cone->affine && t < p->n_out; ++t)
        if (p->out[t].fate == CROSS)
            p->out[t].single = pf_zero_singleton(ws, p->out[t].x);
    return PF_OK;
}

static void record(PfWorkspace *ws, int32_t k, const Split *p)
{
    PfTape *tape = ws->tape;
    const PfConeInfo *cone = &ws->cones.cone[k];
    const bool affine = cone->affine;
    pf_tape_begin(tape, PF_REC_SPLIT_CONE);
    pf_tape_push(tape, k, cone->alpha);
    pf_tape_push(tape, p->order, (double) p->big);
    pf_tape_push(tape, p->dim, affine ? 1.0 : 0.0);
    pf_tape_push(tape, ws->m, (double) p->n_out);
    int32_t cross = 0;
    for (int64_t t = 0; t < p->n_out; ++t)
    {
        pf_tape_push(tape, p->out[t].x, (double) p->out[t].fate);
        cross += p->out[t].fate == CROSS;
    }
    pf_tape_push(tape, affine ? 0 : cross, 0.0);
    for (int64_t t = 0; !affine && t < p->n_out; ++t)
        if (p->out[t].fate == CROSS)
            pf_record_zero_column(tape, ws, p->out[t].x, p->out[t].single);
    pf_tape_end(tape);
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
    record(ws, k, &p);
    status = ws->tape->failed ? PF_NO_MEMORY : PF_OK;
    for (int64_t t = 0; status == PF_OK && affine && t < p.n_out; ++t)
        if (p.out[t].fate == SCALAR)
            pf_ws_move_affine(ws, p.out[t].x, PF_AFFINE_AT_LEAST);
        else
            pf_ws_remove_affine(ws, p.out[t].x);
    if (status == PF_OK && !ws->failed)
    {
        /* the blocks of order two or more; none, and the cone goes */
        if (p.big > 0)
            pf_ws_cone_split(ws, k, p.big, p.cone_order, p.start, p.keep);
        else
            pf_ws_cone_restrict(ws, k, 0, 0, NULL);
    }
    for (int64_t t = 0; status == PF_OK && !ws->failed && !affine && t < p.n_out;
         ++t)
        if (p.out[t].fate == SCALAR)
            pf_ws_set_bound(ws, p.out[t].x, PF_LOWER, 0.0);
        else
        {
            pf_ws_remove_col(ws, p.out[t].x, PF_COL_FIXED);
            pf_ws_remove_row(ws, p.out[t].single);
        }
    release(&p);
    return status == PF_OK && ws->failed ? PF_NO_MEMORY : status;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    int32_t first_row, zero;
    int64_t out;
    bool affine;
    const int32_t *coord;
    const double *fate;
    int64_t columns;
} SplitRecord;

static SplitRecord decode(const PfRecord *r)
{
    SplitRecord d;
    d.affine = r->val[2] != 0.0;
    d.first_row = r->idx[3];
    d.out = (int64_t) r->val[3];
    d.coord = r->idx + SPLIT_HEADER;
    d.fate = r->val + SPLIT_HEADER;
    const int64_t at = SPLIT_HEADER + d.out;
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
    /* a moved row of G takes the multiplier of its row of A, a cross row 0 */
    for (int64_t t = 0, moved = 0; d.affine && s->affine_z && t < d.out; ++t)
        s->affine_z[d.coord[t]] =
            d.fate[t] == SCALAR ? s->y[d.first_row + moved++] : 0.0;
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
