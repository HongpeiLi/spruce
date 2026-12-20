/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* side(i, side, v, proof, ratio): sets a side of row i.
 *
 * Without a proof row the side is relaxed to infinity, which requires that the
 * extent of the row implies it: its activity over the bounds and the supports of
 * its slices (design §6.8), which, being facts about the cones, stay. With a proof
 * row p, row i is `ratio` times row p and the new side is implied by the matching
 * side of p. Record: (i, v) (side, previous side) (proof, ratio). The normal of a
 * side taken from row p belongs to p; the inverse moves it there. */

#include "primitives.h"

static bool rows_proportional(const SpWorkspace *ws, int32_t i, int32_t p,
                              double ratio)
{
    return sp_matrix_multiple(&ws->A, i, p, ratio, ws->scatter, &ws->nm);
}

/* The side of row i implied by row p when row i = ratio * row p. */
static double implied_side(const SpWorkspace *ws, int32_t p, double ratio,
                           SpSide side)
{
    const bool from_hi = (side == SP_UPPER) == (ratio > 0.0);
    return ratio * (from_hi ? ws->row_hi[p] : ws->row_lo[p]);
}

static SpStatus check_relax(const SpWorkspace *ws, int32_t i, SpSide side,
                            double value)
{
    const double current = side == SP_LOWER ? ws->row_lo[i] : ws->row_hi[i];
    if (side == SP_UPPER)
        return value == SP_INF && sp_le(sp_extent_max(ws, i), current, &ws->nm)
                   ? SP_OK
                   : SP_REJECTED;
    return value == -SP_INF && sp_ge(sp_extent_min(ws, i), current, &ws->nm)
               ? SP_OK
               : SP_REJECTED;
}

static SpStatus check_tighten(const SpWorkspace *ws, int32_t i, SpSide side,
                              double *value, int32_t p, double ratio)
{
    if (p < 0 || p >= ws->m || p == i || !sp_ws_row_live(ws, p) ||
        !rows_proportional(ws, i, p, ratio))
        return SP_REJECTED;
    const double current = side == SP_LOWER ? ws->row_lo[i] : ws->row_hi[i];
    const double other = side == SP_LOWER ? ws->row_hi[i] : ws->row_lo[i];
    const double implied = implied_side(ws, p, ratio, side);
    const bool tighter = side == SP_UPPER ? *value < current : *value > current;
    const bool valid = side == SP_UPPER ? sp_le(implied, *value, &ws->nm)
                                        : sp_ge(implied, *value, &ws->nm);
    if (!tighter || !valid || !sp_finite(implied)) return SP_REJECTED;
    if (side == SP_UPPER ? sp_lt(*value, other, &ws->nm)
                         : sp_gt(*value, other, &ws->nm))
        return SP_INFEASIBLE;
    /* The row becomes an equality when the sides cross, within tolerance (row p
     * relaxed by the excess), or coincide up to rounding; sides that agree only
     * within tolerance stay apart, as closing them would cut the problem (design
     * §11). */
    if (side == SP_UPPER ? sp_closed(other, *value, &ws->nm)
                         : sp_closed(*value, other, &ws->nm))
        *value = other;
    return SP_OK;
}

SpStatus sp_side(SpWorkspace *ws, int32_t i, SpSide side, double value,
                 int32_t proof, double ratio)
{
    if (i < 0 || i >= ws->m || !sp_ws_row_live(ws, i)) return SP_REJECTED;
    const SpStatus status = proof < 0
                                ? check_relax(ws, i, side, value)
                                : check_tighten(ws, i, side, &value, proof, ratio);
    if (status != SP_OK) return status;
    const double current = side == SP_LOWER ? ws->row_lo[i] : ws->row_hi[i];
    sp_tape_begin(ws->tape, SP_REC_SIDE);
    sp_tape_push(ws->tape, i, value);
    sp_tape_push(ws->tape, (int32_t) side, current);
    sp_tape_push(ws->tape, proof, ratio);
    sp_tape_end(ws->tape);
    sp_ws_set_side(ws, i, side, value);
    return SP_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

/* Row i is ratio * row p, so ratio * y_i on row p carries the same normal. */
static void transfer(const SpRecord *r, SpRecoverState *s)
{
    const int32_t i = r->idx[0], side = r->idx[1], proof = r->idx[2];
    const double value = r->val[0], previous = r->val[1], ratio = r->val[2];
    const double yi = s->y[i];
    const bool active = side == SP_UPPER ? yi > 0.0 : yi < 0.0;
    if (proof < 0 || !active) return;
    if (sp_finite(previous) &&
        fabs(previous - value) <= s->tolerance * (1.0 + fabs(previous)))
        return;
    s->y[proof] += ratio * yi;
    s->y[i] = 0.0;
}

const SpRecordOps sp_side_ops = {
    "side",   SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    NULL,     transfer,
    transfer, NULL};
