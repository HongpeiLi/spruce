/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* side(i, side, v, proof, ratio): sets a side of row i.
 *
 * Without a proof row the side is relaxed to infinity, which requires that the
 * activity of the row implies it. With a proof row p, row i is `ratio` times row p
 * and the new side is implied by the matching side of p. Record: (i, v) (side,
 * previous side) (proof, ratio). The normal of a side taken from row p belongs to p;
 * the inverse moves it there. */

#include "primitives.h"

static bool rows_proportional(const PfWorkspace *ws, int32_t i, int32_t p,
                              double ratio)
{
    const int64_t len = pf_ws_row_len(ws, i);
    if (len != pf_ws_row_len(ws, p) || ratio == 0.0 || !pf_finite(ratio))
        return false;
    const int32_t *ci = pf_matrix_cols(&ws->A, i), *cp = pf_matrix_cols(&ws->A, p);
    const double *vi = pf_matrix_vals(&ws->A, i), *vp = pf_matrix_vals(&ws->A, p);
    for (int64_t k = 0; k < len; ++k)
        if (ci[k] != cp[k] || !pf_proportional(vi[k], ratio, vp[k], &ws->nm))
            return false;
    return true;
}

/* The side of row i implied by row p when row i = ratio * row p. */
static double implied_side(const PfWorkspace *ws, int32_t p, double ratio,
                           PfSide side)
{
    const bool from_hi = (side == PF_UPPER) == (ratio > 0.0);
    return ratio * (from_hi ? ws->row_hi[p] : ws->row_lo[p]);
}

static PfStatus check_relax(const PfWorkspace *ws, int32_t i, PfSide side,
                            double value)
{
    const double current = side == PF_LOWER ? ws->row_lo[i] : ws->row_hi[i];
    if (side == PF_UPPER)
        return value == PF_INF && pf_le(pf_ws_max_activity(ws, i), current, &ws->nm)
                   ? PF_OK
                   : PF_REJECTED;
    return value == -PF_INF && pf_ge(pf_ws_min_activity(ws, i), current, &ws->nm)
               ? PF_OK
               : PF_REJECTED;
}

static PfStatus check_tighten(const PfWorkspace *ws, int32_t i, PfSide side,
                              double *value, int32_t p, double ratio)
{
    if (p < 0 || p >= ws->m || p == i || !pf_ws_row_live(ws, p) ||
        !rows_proportional(ws, i, p, ratio))
        return PF_REJECTED;
    const double current = side == PF_LOWER ? ws->row_lo[i] : ws->row_hi[i];
    const double other = side == PF_LOWER ? ws->row_hi[i] : ws->row_lo[i];
    const double implied = implied_side(ws, p, ratio, side);
    const bool tighter = side == PF_UPPER ? *value < current : *value > current;
    const bool valid = side == PF_UPPER ? pf_le(implied, *value, &ws->nm)
                                        : pf_ge(implied, *value, &ws->nm);
    if (!tighter || !valid || !pf_finite(implied)) return PF_REJECTED;
    if (side == PF_UPPER ? pf_lt(*value, other, &ws->nm)
                         : pf_gt(*value, other, &ws->nm))
        return PF_INFEASIBLE;
    if (pf_eq(*value, other, &ws->nm))
        *value = other; /* the row becomes an equality */
    return PF_OK;
}

PfStatus pf_side(PfWorkspace *ws, int32_t i, PfSide side, double value,
                 int32_t proof, double ratio)
{
    if (i < 0 || i >= ws->m || !pf_ws_row_live(ws, i)) return PF_REJECTED;
    const PfStatus status = proof < 0
                                ? check_relax(ws, i, side, value)
                                : check_tighten(ws, i, side, &value, proof, ratio);
    if (status != PF_OK) return status;
    const double current = side == PF_LOWER ? ws->row_lo[i] : ws->row_hi[i];
    pf_tape_begin(ws->tape, PF_REC_SIDE);
    pf_tape_push(ws->tape, i, value);
    pf_tape_push(ws->tape, (int32_t) side, current);
    pf_tape_push(ws->tape, proof, ratio);
    pf_tape_end(ws->tape);
    pf_ws_set_side(ws, i, side, value);
    return PF_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

/* Row i is ratio * row p, so ratio * y_i on row p carries the same normal. */
static void transfer(const PfRecord *r, PfRecoverState *s)
{
    const int32_t i = r->idx[0], side = r->idx[1], proof = r->idx[2];
    const double value = r->val[0], previous = r->val[1], ratio = r->val[2];
    const double yi = s->y[i];
    const bool active = side == PF_UPPER ? yi > 0.0 : yi < 0.0;
    if (proof < 0 || !active) return;
    if (pf_finite(previous) &&
        fabs(previous - value) <= s->tolerance * (1.0 + fabs(previous)))
        return;
    s->y[proof] += ratio * yi;
    s->y[i] = 0.0;
}

const PfRecordOps pf_side_ops = {
    "side",   PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY,
    NULL,     transfer,
    transfer, NULL};
