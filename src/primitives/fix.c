/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* fix(j, v): x_j := v.
 *
 * Record: (j, v) (rows of column j, c_j) (i, a_ij)... (quadratic partners, Q_jj) (k,
 * Q_jk)... (t, R_tj)... to the end. The column and its objective terms are kept as
 * they were at the time of fixing, so the inverse can evaluate the stationarity of
 * column j. They are copied, not shared through a snapshot (tape.h): the column
 * leaves the problem here, so no later record could need it as it is.
 *
 * Forward, in one pass: a_ij v leaves the sides of each row i, v enters the costs of
 * the quadratic partners and c0, v r the offsets h_R (design §7), and the column
 * leaves the problem. Its bounds are not set to v first: the removal takes out of
 * the activities whatever the current bounds contribute.
 *
 * Inverse. z_j from the stationarity of column j, with the gradient c_j + Q_jj v +
 * q'x + r'w, w = D(Rx + h_R) (recover.h). */

#include "primitives.h"

static PfStatus check_bounds(const PfWorkspace *ws, int32_t j, double *value)
{
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    if (!pf_finite(lo) || !pf_finite(hi) || !pf_eq(lo, hi, &ws->nm))
        return PF_REJECTED;
    if (!pf_le(lo, *value, &ws->nm) || !pf_le(*value, hi, &ws->nm))
        return PF_REJECTED;
    *value = pf_min(pf_max(*value, lo), hi);
    return PF_OK;
}

/* Moving x_j to the bound its cost prefers must not be blocked by any row. Either
 * bound may qualify when they coincide; a huge bound is refused, since fixing there
 * would carry a huge value into the sides. */
static PfStatus check_dual(const PfWorkspace *ws, int32_t j, double value)
{
    if (!pf_col_linear(ws->col_tag[j]) || !pf_finite(value) ||
        pf_huge(value, &ws->nm))
        return PF_REJECTED;
    const double c = ws->c[j];
    const bool down = value == ws->col_lo[j] && c >= 0.0 && ws->locks[j].down == 0;
    const bool up = value == ws->col_hi[j] && c <= 0.0 && ws->locks[j].up == 0;
    return down || up ? PF_OK : PF_REJECTED;
}

/* An empty column minimizes q_jj x^2 / 2 + c_j x over its bounds: with q_jj > 0 at
 * -c_j / q_jj, clipped to them; without Q at the bound its cost prefers, and if that
 * bound is infinite, the objective decreases without limit wherever the rest of the
 * problem is feasible. A negative q_jj, a concave term, is left alone. */
static PfStatus check_empty(const PfWorkspace *ws, int32_t j, double *value)
{
    if (!pf_empty_column(ws, j)) return PF_REJECTED;
    const double c = ws->c[j], lo = ws->col_lo[j], hi = ws->col_hi[j];
    if (!pf_col_linear(ws->col_tag[j]))
    {
        const double q = pf_matrix_vals(&ws->Q, j)[0];
        if (!(q > 0.0)) return PF_REJECTED;
        *value = pf_min(pf_max(-c / q, lo), hi);
        return pf_finite(*value) ? PF_OK : PF_REJECTED;
    }
    if (c > 0.0)
        *value = lo;
    else if (c < 0.0)
        *value = hi;
    else
        *value = pf_finite(lo) ? lo : pf_finite(hi) ? hi : 0.0;
    return pf_finite(*value) ? PF_OK : PF_UNBOUNDED;
}

static void record(PfWorkspace *ws, int32_t j, double value)
{
    PfTape *tape = ws->tape;
    const int64_t len = pf_ws_col_len(ws, j);
    pf_tape_begin(tape, PF_REC_FIX);
    pf_tape_push(tape, j, value);
    pf_tape_push(tape, (int32_t) len, ws->c[j]);
    for (int64_t k = 0; k < len; ++k)
        pf_tape_push(tape, pf_matrix_cols(&ws->AT, j)[k],
                     pf_matrix_vals(&ws->AT, j)[k]);
    const bool quadratic = ws->Q.rows > 0;
    const double qjj = quadratic ? pf_ws_quad(ws, j, j) : 0.0;
    const int64_t partners = quadratic ? pf_matrix_len(&ws->Q, j) - (qjj != 0.0) : 0;
    pf_tape_push(tape, (int32_t) partners, qjj);
    for (int64_t k = 0; quadratic && k < pf_matrix_len(&ws->Q, j); ++k)
        if (pf_matrix_cols(&ws->Q, j)[k] != j)
            pf_tape_push(tape, pf_matrix_cols(&ws->Q, j)[k],
                         pf_matrix_vals(&ws->Q, j)[k]);
    for (int64_t k = 0; ws->R.rows > 0 && k < pf_matrix_len(&ws->RT, j); ++k)
        pf_tape_push(tape, pf_matrix_cols(&ws->RT, j)[k],
                     pf_matrix_vals(&ws->RT, j)[k]);
    pf_tape_end(tape);
}

PfStatus pf_fix(PfWorkspace *ws, int32_t j, double value, PfFixReason why)
{
    /* Columns of cones and of G keep their place until those are presolved. */
    if (!pf_ws_col_live(ws, j) || (ws->col_tag[j] & (PF_COL_IN_CONE | PF_COL_IN_G)))
        return PF_REJECTED;
    PfStatus status = why == PF_FIX_BOUNDS ? check_bounds(ws, j, &value)
                      : why == PF_FIX_DUAL ? check_dual(ws, j, value)
                                           : check_empty(ws, j, &value);
    if (status != PF_OK) return status;
    record(ws, j, value);
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *vals = pf_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < pf_ws_col_len(ws, j); ++k)
        pf_ws_shift_sides(ws, rows[k], -vals[k] * value);
    double qjj = 0.0;
    for (int64_t k = 0; ws->Q.rows > 0 && k < pf_matrix_len(&ws->Q, j); ++k)
    {
        const int32_t partner = pf_matrix_cols(&ws->Q, j)[k];
        const double q = pf_matrix_vals(&ws->Q, j)[k];
        if (partner == j)
            qjj = q;
        else
            pf_ws_add_cost(ws, partner, q * value);
    }
    ws->c0 += ws->c[j] * value + 0.5 * qjj * value * value;
    pf_ws_fold_factor(ws, j, value);
    pf_ws_remove_col(ws, j, PF_COL_FIXED);
    return PF_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    int32_t j;
    double value, cost, qjj;
    int64_t rows, partners, factor_rows;
    const int32_t *row, *partner, *factor_row;
    const double *a, *q, *r;
} FixRecord;

static FixRecord decode(const PfRecord *r)
{
    FixRecord f;
    f.j = r->idx[0];
    f.value = r->val[0];
    f.rows = r->idx[1];
    f.cost = r->val[1];
    f.row = r->idx + 2;
    f.a = r->val + 2;
    const int64_t at = 2 + f.rows;
    f.partners = r->idx[at];
    f.qjj = r->val[at];
    f.partner = r->idx + at + 1;
    f.q = r->val + at + 1;
    f.factor_rows = r->len - (at + 1 + f.partners);
    f.factor_row = f.partner + f.partners;
    f.r = f.q + f.partners;
    return f;
}

static void undo_primal(const PfRecord *record, PfRecoverState *s)
{
    const FixRecord f = decode(record);
    s->x[f.j] = f.value;
}

static double row_term(const FixRecord *f, const double *y)
{
    double sum = 0.0;
    for (int64_t k = 0; k < f->rows; ++k) sum += f->a[k] * y[f->row[k]];
    return sum;
}

/* z_j from the stationarity of column j: c_j + (Qx)_j + r'w + a_j'y + z_j = 0. */
static void undo_dual(const PfRecord *record, PfRecoverState *s)
{
    const FixRecord f = decode(record);
    double gradient = f.cost + f.qjj * f.value;
    for (int64_t k = 0; k < f.partners; ++k) gradient += f.q[k] * s->x[f.partner[k]];
    gradient += pf_factor_gradient(s, f.factor_rows, f.factor_row, f.r);
    s->z[f.j] = -(gradient + row_term(&f, s->y));
}

static void undo_farkas(const PfRecord *record, PfRecoverState *s)
{
    const FixRecord f = decode(record);
    s->z[f.j] = -row_term(&f, s->y);
}

static void undo_ray(const PfRecord *record, PfRecoverState *s)
{
    s->x[decode(record).j] = 0.0;
}

const PfRecordOps pf_fix_ops = {
    "fix",       PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY,
    undo_primal, undo_dual,
    undo_farkas, undo_ray};
