/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* restrict_cone(k, F, proof): reduces cone k to the face or section F that the proof
 * establishes exactly on the stored data (design §7). Its zero coordinates leave the
 * problem, its orthant coordinates leave the cone (box columns, or rows of A for
 * affine ones), and the rest is the reduced cone, which keeps the index k.
 *
 * The form built so far is ORTHANT: affine cone k is an orthant (pf_cone_orthant),
 * so that each of its coordinates is a row g_r'x + h_r >= 0 on its own. Each row of
 * G becomes the row g_r'x >= -h_r of A (pf_ws_move_affine) and the cone goes. The
 * build applies it to every affine orthant cone (pf_restrict_orthants), and faces
 * and splits that leave orthant coordinates move them the same way.
 *
 * Record, the cone as it was, then what each form adds:
 *
 *   (k, alpha) (form, 0) (type, 0) (order, 0) (dim, 0)
 *   (x, 0)...      the dim coordinates in slot order: columns, or rows of G
 *   (M, 0) (m, 0)  the rows of G that moved to A, which became rows m, m + 1, ...
 *   (r, 0)...      each, in the order of their rows of A
 *
 * Inverses. PRIMAL and RAY: the rows of G keep x as it is, nothing to do. DUAL and
 * FARKAS: each moved row takes the multiplier of its row of A, affine_z_r = y_i.
 * The two forms are the same constraint, and their dual conditions coincide:
 * -affine_z_r >= 0 is y_i <= 0 at the lower side, the one the row has. */

#include "primitives.h"

#define RESTRICT_HEADER 5

typedef struct
{
    int32_t k, dim, moved, first_row;
    PfRestrictForm form;
    const int32_t *coord, *moved_row;
} RestrictRecord;

static RestrictRecord decode(const PfRecord *r)
{
    RestrictRecord d;
    d.k = r->idx[0];
    d.form = (PfRestrictForm) r->idx[1];
    d.dim = r->idx[4];
    d.coord = r->idx + RESTRICT_HEADER;
    const int64_t at = RESTRICT_HEADER + d.dim;
    d.moved = r->idx[at];
    d.first_row = r->idx[at + 1];
    d.moved_row = r->idx + at + 2;
    return d;
}

/* The cone before the change; the form's own entries follow. */
static void record_cone(PfTape *tape, const PfConeInfo *cone, const int32_t *coords,
                        int32_t k, PfRestrictForm form)
{
    pf_tape_begin(tape, PF_REC_RESTRICT_CONE);
    pf_tape_push(tape, k, cone->alpha);
    pf_tape_push(tape, (int32_t) form, 0.0);
    pf_tape_push(tape, (int32_t) cone->type, 0.0);
    pf_tape_push(tape, cone->order, 0.0);
    pf_tape_push(tape, cone->dim, 0.0);
    for (int32_t s = 0; s < cone->dim; ++s) pf_tape_push(tape, coords[s], 0.0);
}

/* ORTHANT: every row of affine cone k moves to A as g_r'x >= -h_r, in slot order;
 * the rows of A are the next ones, ws->m on. */
static PfStatus orthant(PfWorkspace *ws, int32_t k)
{
    const PfConeInfo *cone = &ws->cones.cone[k];
    if (!cone->affine || !pf_cone_is_orthant(&ws->cones, k)) return PF_REJECTED;
    if (ws->tape->failed) return PF_NO_MEMORY;
    const int32_t dim = cone->dim, first = ws->m;
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    record_cone(ws->tape, cone, coords, k, PF_RESTRICT_ORTHANT);
    pf_tape_push(ws->tape, dim, 0.0);
    pf_tape_push(ws->tape, first, 0.0);
    for (int32_t s = 0; s < dim; ++s) pf_tape_push(ws->tape, coords[s], 0.0);
    pf_tape_end(ws->tape);
    if (ws->tape->failed) return PF_NO_MEMORY;
    const PfRecord last = pf_tape_record(ws->tape, ws->tape->count - 1);
    const RestrictRecord d = decode(&last);
    for (int32_t t = 0; t < d.moved; ++t)
        if (pf_ws_move_affine(ws, d.moved_row[t], PF_AFFINE_AT_LEAST) !=
            d.first_row + t)
            return PF_NO_MEMORY;
    pf_ws_cone_restrict(ws, k, 0, 0, NULL);
    return ws->failed ? PF_NO_MEMORY : PF_OK;
}

PfStatus pf_restrict_cone(PfWorkspace *ws, int32_t k, const PfConeProof *proof)
{
    if (k < 0 || k >= ws->cones.count || !ws->cones.cone[k].live || !proof)
        return PF_REJECTED;
    switch (proof->form)
    {
        case PF_RESTRICT_ORTHANT:
            return orthant(ws, k);
        case PF_RESTRICT_EXPOSED:
        case PF_RESTRICT_STRUCTURAL:
        case PF_RESTRICT_SECTION:
        case PF_RESTRICT_EMPTY:
        case PF_RESTRICT_REDUNDANT:
            return PF_REJECTED; /* not built yet (design §17, conic-faces) */
    }
    return PF_REJECTED;
}

PfStatus pf_restrict_orthants(PfWorkspace *ws)
{
    const PfConeProof proof = {PF_RESTRICT_ORTHANT, -1, PF_LOWER};
    for (int32_t k = 0; k < ws->cones.count; ++k)
    {
        const PfConeInfo *cone = &ws->cones.cone[k];
        if (!cone->live || !cone->affine || !pf_cone_is_orthant(&ws->cones, k))
            continue;
        const PfStatus status = pf_restrict_cone(ws, k, &proof);
        if (status != PF_OK) return status;
    }
    return PF_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

/* affine_z_r = y_i for every row of G moved to row i of A. */
static void undo_moves(const PfRecord *record, PfRecoverState *s)
{
    if (!s->affine_z) return;
    const RestrictRecord d = decode(record);
    for (int32_t t = 0; t < d.moved; ++t)
        s->affine_z[d.moved_row[t]] = s->y[d.first_row + t];
}

unsigned pf_restrict_cone_capabilities(const PfRecord *record)
{
    switch (decode(record).form)
    {
        case PF_RESTRICT_ORTHANT:
            return PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY;
        default:
            return 0;
    }
}

/* The capabilities of the kind are those of its most capable form; each record
 * declares its own (pf_restrict_cone_capabilities). */
const PfRecordOps pf_restrict_cone_ops = {"restrict_cone",
                                          PF_CAN_PRIMAL | PF_CAN_DUAL |
                                              PF_CAN_FARKAS | PF_CAN_RAY,
                                          NULL,
                                          undo_moves,
                                          undo_moves,
                                          NULL};
