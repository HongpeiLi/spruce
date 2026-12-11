/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* bound(j, side, v, proof): sets a bound of column j.
 *
 * A tighter bound is implied by row `proof` and the current bounds of its other
 * columns. A looser bound replaces one that row `proof` implies. Record: (j, v)
 * (side, previous bound) (proof, a_pj) [(snapshot of the proof row, 0) when
 * tightening]. In a solution of the reduced problem, the normal of a tightened bound
 * belongs to the proof row; the inverse moves it there, and the other columns of the
 * row, read from the snapshot, absorb the move. Propagation proves many bounds from
 * one row, and their records share its snapshot until the row changes.
 *
 * A tighter bound past the other bound of x_j is judged by the proof row at its own
 * scale: the problem is infeasible if the row cannot be met with x_j at that other
 * bound. Otherwise the row meets its side within tolerance there, and the excess is
 * that tolerance divided by a small coefficient, so the column closes at the other
 * bound, as it does for a bound within tolerance of it. */

#include "primitives.h"

/* The bound on x_j that row i implies, given the current bounds of its other
 * columns. */
static double implied_bound(const PfWorkspace *ws, int32_t i, int32_t j, double a,
                            PfSide side)
{
    const bool upper_from_hi = (side == PF_UPPER) == (a > 0.0);
    const double row_side = upper_from_hi ? ws->row_hi[i] : ws->row_lo[i];
    const double rest = upper_from_hi ? pf_ws_min_activity_without(ws, i, j, a)
                                      : pf_ws_max_activity_without(ws, i, j, a);
    const double none = side == PF_UPPER ? PF_INF : -PF_INF;
    if (!pf_finite(row_side) || !pf_finite(rest)) return none;
    return (row_side - rest) / a;
}

static bool implies(double implied, double bound, PfSide side, const PfNumerics *nm)
{
    return side == PF_UPPER ? pf_le(implied, bound, nm) : pf_ge(implied, bound, nm);
}

/* Whether row i meets the side that bounds x_j on `side`, at the row's scale, with
 * x_j at `at` and its other columns at the extreme activity the bound comes from. */
static bool meets_side(const PfWorkspace *ws, int32_t i, int32_t j, double a,
                       PfSide side, double at)
{
    if ((side == PF_UPPER) == (a > 0.0))
        return pf_le(a * at + pf_ws_min_activity_without(ws, i, j, a), ws->row_hi[i],
                     &ws->nm);
    return pf_ge(a * at + pf_ws_max_activity_without(ws, i, j, a), ws->row_lo[i],
                 &ws->nm);
}

PfStatus pf_bound(PfWorkspace *ws, int32_t j, PfSide side, double value,
                  int32_t proof)
{
    if (!pf_ws_col_live(ws, j) || (ws->col_tag[j] & PF_COL_IN_CONE) || proof < 0 ||
        proof >= ws->m || !pf_ws_row_live(ws, proof))
        return PF_REJECTED;
    const double a = pf_matrix_get(&ws->A, proof, j);
    if (a == 0.0) return PF_REJECTED;
    const double current = side == PF_LOWER ? ws->col_lo[j] : ws->col_hi[j];
    const double other = side == PF_LOWER ? ws->col_hi[j] : ws->col_lo[j];
    const bool tighter = side == PF_UPPER ? value < current : value > current;
    const double implied = implied_bound(ws, proof, j, a, side);
    if (!implies(implied, tighter ? value : current, side, &ws->nm) ||
        value == current)
        return PF_REJECTED;
    if (tighter)
    {
        const bool crosses = side == PF_UPPER ? pf_lt(value, other, &ws->nm)
                                              : pf_gt(value, other, &ws->nm);
        if (crosses && !meets_side(ws, proof, j, a, side, other))
            return PF_INFEASIBLE;
        if (crosses || pf_eq(value, other, &ws->nm)) value = other;
    }
    PfTape *tape = ws->tape;
    const int32_t snapshot = tighter ? pf_snapshot_row(ws, proof) : -1;
    pf_tape_begin(tape, PF_REC_BOUND);
    pf_tape_push(tape, j, value);
    pf_tape_push(tape, (int32_t) side, current);
    pf_tape_push(tape, proof, a);
    if (tighter) pf_tape_push(tape, snapshot, 0.0);
    pf_tape_end(tape);
    pf_ws_set_bound(ws, j, side, value);
    return PF_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

/* Moves the normal of a tightened bound to its proof row: a_pj * delta = z_j, and
 * the other columns of the row absorb -a_pk * delta, so stationarity is unchanged.
 * The snapshot holds x_j as well, whose normal then goes to zero exactly. */
static void transfer(const PfRecord *r, PfRecoverState *s)
{
    const int32_t j = r->idx[0], side = r->idx[1], proof = r->idx[2];
    const double value = r->val[0], previous = r->val[1], a = r->val[2];
    const bool tighter = side == PF_UPPER ? value < previous : value > previous;
    const double zj = s->z[j];
    const bool active = side == PF_UPPER ? zj > 0.0 : zj < 0.0;
    if (!tighter || !active) return;
    if (pf_finite(previous) &&
        fabs(previous - value) <= s->tolerance * (1.0 + fabs(previous)))
        return; /* the previous bound holds the normal as well */
    const double delta = zj / a;
    s->y[proof] += delta;
    const PfLine row = pf_record_line(r, r->idx[3]);
    for (int64_t k = 0; k < row.len; ++k) s->z[row.idx[k]] -= row.val[k] * delta;
    s->z[j] = 0.0;
}

const PfRecordOps pf_bound_ops = {
    "bound",  PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY,
    NULL,     transfer,
    transfer, NULL};
