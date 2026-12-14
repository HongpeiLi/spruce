/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* bound(j, side, v, proof): sets a bound of column j.
 *
 * A tighter bound is implied by the proof and the current bounds of its other
 * columns. A looser bound replaces one that the proof implies. The proof is a row
 * of A, or a row r of G whose coordinate has e_r in K_k* (pf_support_unit), the row
 * g_r'x >= -h_r: the proof (k, e_r) of design §7, v1's affine singleton bounds, for
 * rows of any length. Either is read on its extent (design §6.8): the bounds of its
 * box columns and the supports of its slices on direct cones.
 *
 * Record: (j, v) (side, previous bound) (proof, its coefficient of x_j) [(snapshot
 * of the proof row, 0) when tightening], the proof a row of A, or pf_affine_proof of
 * the input coordinate of its row of G (design §6.1), and the snapshot one of a row
 * of A or of G. In a solution
 * of the reduced problem, the normal of a tightened bound belongs to the proof: the
 * inverse moves it there, y_i += delta for a row of A and affine_z_r += delta for a
 * row of G, and the other columns of the row, read from the snapshot, absorb the
 * move. Propagation proves many bounds from one row, and their records share its
 * snapshot until the row changes.
 *
 * The cones stay dual feasible. Of a slice sigma of the proof row, the extent used
 * sigma where the bound came from the row's least activity (an upper side), which
 * needs sigma in K*, and -sigma otherwise; delta has the sign of the row's normal at
 * that side, so the move adds |delta| times that vector to -z_K. A row of G is used
 * at its lower side -h_r, where delta <= 0, and the move adds |delta| e_r, in K_k*,
 * to -affine_z_k. Where the bound is active the proof is tight and every slice of it
 * zero, so complementarity holds.
 *
 * A tighter bound at or past the other bound of x_j is judged by the proof row at
 * its own scale: the problem is infeasible if the row cannot be met with x_j at that
 * other bound. Otherwise the row meets its side within its tolerance there, and the
 * data contradict each other by no more than that: a bound past the other one by no
 * more than x_j's tolerance closes the column at the other bound (the row relaxed by
 * what it misses, design §11); one further past is the row's tolerance divided by a
 * small coefficient, which says nothing on x_j's scale, and is refused. A bound
 * short of the other one is set as it is, however close: closing the column there
 * would cut the problem by the gap, and a rule that finds the two equal up to
 * rounding proposes the other bound itself. */

#include "primitives.h"

/* The proof of a bound: row `row` of A, or of G when `affine`, in which x_j has the
 * coefficient a. */
typedef struct
{
    bool affine;
    int32_t row;
    double a;
} Proof;

/* Reads the proof code of pf_bound: a live row of A, or a live row of G with e_r in
 * K_k*. */
static bool read_proof(const PfWorkspace *ws, int32_t code, int32_t j, Proof *p)
{
    if (code >= 0)
    {
        if (code >= ws->m || !pf_ws_row_live(ws, code)) return false;
        *p = (Proof){false, code, pf_ws_coef(ws, code, j)};
        return true;
    }
    const int32_t r = -2 - code;
    if (code > -2 || r >= ws->G.rows || !pf_ws_affine_live(ws, r) ||
        !pf_support_unit(ws, r))
        return false;
    const int64_t q = pf_matrix_find(&ws->G, &ws->GT, r, j);
    *p = (Proof){true, r, q < 0 ? 0.0 : ws->G.val[q]};
    return true;
}

static bool implies(double implied, double bound, PfSide side, const PfNumerics *nm)
{
    return side == PF_UPPER ? pf_le(implied, bound, nm) : pf_ge(implied, bound, nm);
}

/* Whether the proof row meets the side that bounds x_j on `side`, at the row's
 * scale, with x_j at `at` and its other columns at the extreme extent the bound
 * comes from. A row of G has only its lower side, -h_r: its upper side, infinite,
 * is always met. */
static bool meets_side(const PfWorkspace *ws, const Proof *p, int32_t j, PfSide side,
                       double at)
{
    const double a = p->a;
    if ((side == PF_UPPER) == (a > 0.0))
        return p->affine || pf_le(a * at + pf_extent_min_without(ws, p->row, j, a),
                                  ws->row_hi[p->row], &ws->nm);
    const double lo = p->affine ? pf_affine_side(ws, p->row) : ws->row_lo[p->row];
    return pf_ge(a * at + pf_line_extent_max_without(ws, p->affine, p->row, j, a),
                 lo, &ws->nm);
}

PfStatus pf_bound(PfWorkspace *ws, int32_t j, PfSide side, double value,
                  int32_t proof)
{
    Proof p;
    if (!pf_ws_col_live(ws, j) || (ws->col_tag[j] & PF_COL_IN_CONE) ||
        !read_proof(ws, proof, j, &p) || p.a == 0.0)
        return PF_REJECTED;
    const double current = side == PF_LOWER ? ws->col_lo[j] : ws->col_hi[j];
    const double other = side == PF_LOWER ? ws->col_hi[j] : ws->col_lo[j];
    const bool tighter = side == PF_UPPER ? value < current : value > current;
    const double implied = pf_line_implied_bound(ws, p.affine, p.row, j, p.a, side);
    if (!implies(implied, tighter ? value : current, side, &ws->nm) ||
        value == current)
        return PF_REJECTED;
    if (tighter && (side == PF_UPPER ? value <= other : value >= other))
    {
        if (!meets_side(ws, &p, j, side, other)) return PF_INFEASIBLE;
        if (!pf_eq(value, other, &ws->nm)) return PF_REJECTED;
        value = other;
    }
    PfTape *tape = ws->tape;
    const int32_t snapshot = !tighter   ? -1
                             : p.affine ? pf_snapshot_affine_row(ws, p.row)
                                        : pf_snapshot_row(ws, p.row);
    pf_tape_begin(tape, PF_REC_BOUND);
    pf_tape_push(tape, j, value);
    pf_tape_push(tape, (int32_t) side, current);
    pf_tape_push(tape, p.affine ? pf_affine_proof(ws->g_coord[p.row]) : proof, p.a);
    if (tighter) pf_tape_push(tape, snapshot, 0.0);
    pf_tape_end(tape);
    pf_ws_set_bound(ws, j, side, value);
    return PF_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

/* Moves the normal of a tightened bound to its proof: a_pj * delta = z_j, the
 * proof's multiplier (y of a row of A, affine_z of a row of G) takes delta, and the
 * other columns of the row absorb -a_pk * delta, so stationarity is unchanged. The
 * snapshot holds x_j as well, whose normal then goes to zero exactly. */
static void transfer(const PfRecord *r, PfRecoverState *s)
{
    const int32_t j = r->idx[0], side = r->idx[1], proof = r->idx[2];
    const double value = r->val[0], previous = r->val[1], a = r->val[2];
    const bool tighter = side == PF_UPPER ? value < previous : value > previous;
    const double zj = s->z[j];
    const bool active = side == PF_UPPER ? zj > 0.0 : zj < 0.0;
    if (!tighter || !active || (proof < 0 && !s->affine_z)) return;
    if (pf_finite(previous) &&
        fabs(previous - value) <= s->tolerance * (1.0 + fabs(previous)))
        return; /* the previous bound holds the normal as well */
    const double delta = zj / a;
    if (proof >= 0)
        s->y[proof] += delta;
    else
        s->affine_z[-2 - proof] += delta;
    const PfLine row = pf_record_line(r, r->idx[3]);
    for (int64_t k = 0; k < row.len; ++k) s->z[row.idx[k]] -= row.val[k] * delta;
    s->z[j] = 0.0;
}

const PfRecordOps pf_bound_ops = {
    "bound",  PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY,
    NULL,     transfer,
    transfer, NULL};
