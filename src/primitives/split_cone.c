/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* split_cone(k, P): replaces PSD cone k by its blocks P (design §7).
 *
 * P is the set of components of the graph on the cone's matrix indices whose edges
 * are its off-diagonal coordinates that are not structurally zero
 * (sp_psd_blocks): a coordinate of G without a row of G or with one identically
 * zero, or a column held at 0 by a row of one entry with sides exactly 0. The
 * primitive computes P itself, so no other partition can be proposed, and rejects
 * one block. A matrix whose cross entries are zero is PSD exactly when each diagonal
 * block is.
 *
 * Forward. Each block of order two or more becomes a PSD cone appended after the
 * others, on its indices in increasing order (sp_ws_cone_split); a block of order
 * one is an orthant coordinate: a box column with the lower bound 0, or a row
 * g_r'x >= -h_r of A (0 >= 0 without a row of G); the cross coordinates leave, a
 * row of G removed, a column at value 0 with the row of one entry that held it;
 * cone k goes.
 *
 * Record:
 *
 *   (k, alpha) (order, blocks of order two or more) (dim, affine) (m, out)
 *   (x, b)...        the coordinates that leave, in slot order: b = -1 for a cross
 *                    coordinate, -2 for a block of order one; x a column, or an
 *                    input coordinate of G. Of an affine cone, the latter became
 *                    the rows m, m + 1, ... of A, in slot order, and the cross ones
 *                    with a row of G had it removed; a cross one without a row of G
 *                    is not listed (its ẑ is 0). The coordinates that stay keep
 *                    their columns and rows of G, and need nothing.
 *   (Z, 0) Z columns the direct cross coordinates, each with its row of one entry
 *                    (sp_record_zero_column)
 *
 * The work is one pass over the slots of a direct cone, which sp_ws_cone_split
 * needs anyway, or over the rows of G and indices of an affine one (design §6.7),
 * and the rest in the coordinates that leave.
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

/* A coordinate that leaves: its slot, its fate, its column or row of G (-1: an
 * affine coordinate without one), and for a direct cross one the row of one entry
 * that holds it. */
typedef struct
{
    int32_t slot, fate, x, single;
} Out;

typedef struct
{
    int32_t order, dim, blocks, big; /* blocks of order >= 2 */
    int32_t *block;                  /* per index */
    int32_t *size;                   /* per block: its order */
    int32_t *number;                 /* per block: its cone among the big ones */
    int32_t *start;                  /* per big block: its first place in keep */
    int32_t *keep;                   /* the indices kept, block by block */
    Out *out;                        /* the coordinates that leave, in slot order */
    int64_t n_out;
} Split;

static void release(Split *p)
{
    free(p->block);
    free(p->size);
    free(p->number);
    free(p->start);
    free(p->keep);
    free(p->out);
}

/* The coordinates of a direct cone that leave: a pass over its slots. */
static void direct_out(const SpWorkspace *ws, int32_t k, Split *p)
{
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    for (int32_t i = 0, s = 0; i < p->order; ++i)
    {
        const int32_t b = p->block[i];
        for (int32_t j = 0; j <= i; ++j, ++s)
            if (b != p->block[j])
                p->out[p->n_out++] =
                    (Out) {s, CROSS, coords[s], sp_zero_singleton(ws, coords[s])};
            else if (p->number[b] < 0)
                p->out[p->n_out++] = (Out) {s, SCALAR, coords[s], -1};
    }
}

/* The coordinates of an affine cone that leave, by rows of the triangle as for a
 * direct cone: the rows of G of row i that do, then its diagonal if it leaves
 * without a row. */
static void affine_out(const SpWorkspace *ws, int32_t k, Split *p)
{
    const SpCones *c = &ws->cones;
    const int32_t *rows = sp_cone_rows(c, k), n_rows = c->cone[k].n_rows;
    for (int32_t i = 0, t = 0; i < p->order; ++i)
    {
        const int32_t from = sp_geometry_psd_slot(i, 0), b = p->block[i];
        bool held = false; /* the diagonal has a row of G */
        for (; t < n_rows && c->row_slot[rows[t]] <= from + i; ++t)
        {
            const int32_t s = c->row_slot[rows[t]];
            held = s == from + i;
            if (b != p->block[s - from])
                p->out[p->n_out++] = (Out) {s, CROSS, rows[t], -1};
            else if (p->number[b] < 0)
                p->out[p->n_out++] = (Out) {s, SCALAR, rows[t], -1};
        }
        if (!held && p->number[b] < 0)
            p->out[p->n_out++] = (Out) {from + i, SCALAR, -1, -1};
    }
}

/* The blocks of cone k, the indices each big one keeps (increasing) and the
 * coordinates that leave; SP_REJECTED for one block. */
static SpStatus partition(const SpWorkspace *ws, int32_t k, Split *p)
{
    memset(p, 0, sizeof(*p));
    const SpConeInfo *cone = &ws->cones.cone[k];
    if (cone->type != SPRUCE_PSD || cone->order < 2) return SP_REJECTED;
    p->order = cone->order;
    p->dim = cone->dim;
    const size_t order = (size_t) p->order;
    p->block = malloc(order * sizeof(int32_t));
    p->size = calloc(order, sizeof(int32_t));
    p->number = malloc(order * sizeof(int32_t));
    if (!p->block || !p->size || !p->number) return SP_NO_MEMORY;
    p->blocks = sp_psd_blocks(ws, k, p->block);
    if (p->blocks < 2) return SP_REJECTED;
    for (int32_t i = 0; i < p->order; ++i) ++p->size[p->block[i]];
    int32_t scalars = 0;
    for (int32_t b = 0; b < p->blocks; ++b)
    {
        p->number[b] = p->size[b] >= 2 ? p->big++ : -1;
        scalars += p->size[b] < 2;
    }
    /* the coordinates that leave: of a direct cone those of no big block, of an
     * affine one its rows of G at most and the scalar diagonals */
    int64_t kept = 0;
    for (int32_t b = 0; b < p->blocks; ++b)
        if (p->number[b] >= 0) kept += (int64_t) p->size[b] * (p->size[b] + 1) / 2;
    const int64_t most =
        cone->affine ? (int64_t) cone->n_rows + scalars : p->dim - kept;
    const size_t big = (size_t) p->big + 1;
    p->start = calloc(big, sizeof(int32_t));
    p->keep = malloc(order * sizeof(int32_t));
    p->out = malloc((size_t) (most > 0 ? most : 1) * sizeof(Out));
    if (!p->start || !p->keep || !p->out) return SP_NO_MEMORY;
    /* the kept indices, as sp_ws_cone_split takes them */
    for (int32_t b = 0; b < p->blocks; ++b)
        if (p->number[b] >= 0) p->start[p->number[b] + 1] = p->size[b];
    for (int32_t c = 0; c < p->big; ++c) p->start[c + 1] += p->start[c];
    for (int32_t i = 0; i < p->order; ++i)
    {
        const int32_t n = p->number[p->block[i]];
        if (n >= 0) p->keep[p->start[n]++] = i;
    }
    for (int32_t c = p->big; c > 0; --c) p->start[c] = p->start[c - 1];
    p->start[0] = 0;
    if (cone->affine)
        affine_out(ws, k, p);
    else
        direct_out(ws, k, p);
    return SP_OK;
}

static void record(SpWorkspace *ws, int32_t k, const Split *p)
{
    SpTape *tape = ws->tape;
    const SpConeInfo *cone = &ws->cones.cone[k];
    const bool affine = cone->affine;
    sp_tape_begin(tape, SP_REC_SPLIT_CONE);
    sp_tape_push(tape, k, cone->alpha);
    sp_tape_push(tape, p->order, (double) p->big);
    sp_tape_push(tape, p->dim, affine ? 1.0 : 0.0);
    sp_tape_push(tape, ws->m, (double) p->n_out);
    int32_t cross = 0;
    for (int64_t t = 0; t < p->n_out; ++t)
    {
        const int32_t x =
            affine ? sp_affine_coord(&ws->cones, k, p->out[t].slot) : p->out[t].x;
        sp_tape_push(tape, x, (double) p->out[t].fate);
        cross += p->out[t].fate == CROSS;
    }
    sp_tape_push(tape, affine ? 0 : cross, 0.0);
    for (int64_t t = 0; !affine && t < p->n_out; ++t)
        if (p->out[t].fate == CROSS)
            sp_record_zero_column(tape, ws, p->out[t].x, p->out[t].single);
    sp_tape_end(tape);
}

SpStatus sp_split_cone(SpWorkspace *ws, int32_t k)
{
    if (k < 0 || k >= ws->cones.count || !ws->cones.cone[k].live) return SP_REJECTED;
    if (ws->tape->failed) return SP_NO_MEMORY;
    Split p;
    SpStatus status = partition(ws, k, &p);
    if (status != SP_OK)
    {
        release(&p);
        return status;
    }
    const bool affine = ws->cones.cone[k].affine;
    record(ws, k, &p);
    status = ws->tape->failed ? SP_NO_MEMORY : SP_OK;
    for (int64_t t = 0; status == SP_OK && affine && t < p.n_out; ++t)
        if (p.out[t].fate == SCALAR)
            sp_ws_move_affine(ws, p.out[t].x, SP_AFFINE_AT_LEAST);
        else
            sp_ws_remove_affine(ws, p.out[t].x);
    if (status == SP_OK && !ws->failed)
    {
        /* the blocks of order two or more; none, and the cone goes */
        if (p.big > 0)
            sp_ws_cone_split(ws, k, p.big, p.start, p.keep);
        else
            sp_ws_cone_restrict(ws, k, 0, NULL);
    }
    for (int64_t t = 0; status == SP_OK && !ws->failed && !affine && t < p.n_out;
         ++t)
        if (p.out[t].fate == SCALAR)
            sp_ws_set_bound(ws, p.out[t].x, SP_LOWER, 0.0);
        else
        {
            sp_ws_remove_col(ws, p.out[t].x, SP_COL_FIXED);
            sp_ws_remove_row(ws, p.out[t].single);
        }
    release(&p);
    return status == SP_OK && ws->failed ? SP_NO_MEMORY : status;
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

static SplitRecord decode(const SpRecord *r)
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

static void undo_primal(const SpRecord *record, SpRecoverState *s)
{
    const SplitRecord d = decode(record);
    int64_t at = d.columns;
    for (int32_t t = 0; t < d.zero; ++t)
    {
        SpZeroColumn c;
        at = sp_decode_zero_column(record, at, &c);
        s->x[c.j] = 0.0;
    }
}

static void multipliers(const SpRecord *record, SpRecoverState *s, bool gradient)
{
    const SplitRecord d = decode(record);
    /* a moved row of G takes the multiplier of its row of A, a cross row 0 */
    for (int64_t t = 0, moved = 0; d.affine && s->affine_z && t < d.out; ++t)
        s->affine_z[d.coord[t]] =
            d.fate[t] == SCALAR ? s->y[d.first_row + moved++] : 0.0;
    int64_t at = d.columns;
    for (int32_t t = 0; t < d.zero; ++t)
    {
        SpZeroColumn c;
        at = sp_decode_zero_column(record, at, &c);
        sp_zero_column_dual(&c, s, gradient);
    }
}

static void undo_dual(const SpRecord *record, SpRecoverState *s)
{
    multipliers(record, s, true);
}

static void undo_farkas(const SpRecord *record, SpRecoverState *s)
{
    multipliers(record, s, false);
}

const SpRecordOps sp_split_cone_ops = {
    "split_cone", SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    undo_primal,  undo_dual,
    undo_farkas,  undo_primal};
