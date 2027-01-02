/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* fix(j, v): x_j := v.
 *
 * Record: (j, v) (rows of column j, c_j) (i, a_ij)... (quadratic partners, Q_jj)
 * (k, Q_jk)... (t, R_tj)... (-1 - t, G_tj)... to the end: the rows of R and then
 * the input coordinates of G whose rows hold x_j, numbered from -1 down, which
 * tells them from the rows of R without a count, so that a column outside G records
 * nothing for G. The column and its objective terms are kept as they were at the
 * time of fixing, so the inverse can evaluate the stationarity of column j. They
 * are copied, not shared through a snapshot (tape.h): the column leaves the problem
 * here, so no later record could need it as it is.
 *
 * Forward, in one pass: a_ij v leaves the sides of each row i, v enters the costs of
 * the quadratic partners and c0, v r the offsets h_R and v g the offsets h of G,
 * and the column leaves the problem. Its bounds are not set to v first: the removal
 * takes out of the activities whatever the current bounds contribute. A coordinate
 * of a direct cone is never fixed: the reduced cone needs it as a free column.
 *
 * Inverse. z_j from the stationarity of column j, with the gradient c_j + Q_jj v +
 * q'x + r'w, w = D(Rx + h_R) (recover.h), and the term g'ẑ of G; a Farkas
 * certificate drops the gradient and keeps g'ẑ. */

#include "items.h"
#include "primitives.h"

#include <stdlib.h>

/* Bounds closed to a point up to rounding (sp_closed): bounds that agree only
 * within tolerance are not fixed, which would cut the problem. */
static SpStatus check_bounds(const SpWorkspace *ws, int32_t j, double *value)
{
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    if (!sp_closed(lo, hi, &ws->nm)) return SP_REJECTED;
    if (!sp_le(lo, *value, &ws->nm) || !sp_le(*value, hi, &ws->nm))
        return SP_REJECTED;
    *value = sp_min(sp_max(*value, lo), hi);
    return SP_OK;
}

/* Moving x_j to the bound its cost prefers must not be blocked by any row. Either
 * bound may qualify when they coincide; a huge bound is refused, since fixing there
 * would carry a huge value into the sides. */
static SpStatus check_dual(const SpWorkspace *ws, int32_t j, double value)
{
    if (!sp_col_linear(ws->col_tag[j]) || !sp_finite(value) ||
        sp_huge(value, &ws->nm))
        return SP_REJECTED;
    const bool down = value == ws->col_lo[j] && ws->locks[j].down == 0 &&
                      sp_cost_allows(ws->c[j], SP_LOWER);
    const bool up = value == ws->col_hi[j] && ws->locks[j].up == 0 &&
                    sp_cost_allows(ws->c[j], SP_UPPER);
    return down || up ? SP_OK : SP_REJECTED;
}

/* An empty column minimizes q_jj x^2 / 2 + c_j x over its bounds: with q_jj > 0 at
 * -c_j / q_jj, clipped to them; without Q at the bound its cost prefers, and if that
 * bound is infinite, the objective decreases without limit wherever the rest of the
 * problem is feasible. A negative q_jj, a concave term, is left alone. */
static SpStatus check_empty(const SpWorkspace *ws, int32_t j, double *value)
{
    if (!sp_empty_column(ws, j)) return SP_REJECTED;
    const double c = ws->c[j], lo = ws->col_lo[j], hi = ws->col_hi[j];
    if (!sp_col_linear(ws->col_tag[j]))
    {
        const double q = sp_matrix_vals(&ws->Q, j)[0];
        if (!(q > 0.0)) return SP_REJECTED;
        *value = sp_min(sp_max(-c / q, lo), hi);
        return sp_finite(*value) ? SP_OK : SP_REJECTED;
    }
    *value = sp_empty_value(c, lo, hi);
    return sp_finite(*value) ? SP_OK : SP_UNBOUNDED;
}

static void record(SpWorkspace *ws, int32_t j, double value)
{
    SpTape *tape = ws->tape;
    const int64_t len = sp_ws_col_len(ws, j);
    sp_tape_begin(tape, SP_REC_FIX);
    sp_tape_push(tape, j, value);
    sp_tape_push(tape, (int32_t) len, ws->c[j]);
    for (int64_t k = 0; k < len; ++k)
        sp_tape_push(tape, sp_matrix_cols(&ws->AT, j)[k],
                     sp_matrix_vals(&ws->AT, j)[k]);
    const bool quadratic = ws->Q.rows > 0;
    const double qjj = quadratic ? sp_ws_quad(ws, j, j) : 0.0;
    const int64_t partners = quadratic ? sp_matrix_len(&ws->Q, j) - (qjj != 0.0) : 0;
    sp_tape_push(tape, (int32_t) partners, qjj);
    for (int64_t k = 0; quadratic && k < sp_matrix_len(&ws->Q, j); ++k)
        if (sp_matrix_cols(&ws->Q, j)[k] != j)
            sp_tape_push(tape, sp_matrix_cols(&ws->Q, j)[k],
                         sp_matrix_vals(&ws->Q, j)[k]);
    for (int64_t k = 0; ws->R.rows > 0 && k < sp_matrix_len(&ws->RT, j); ++k)
        sp_tape_push(tape, sp_matrix_cols(&ws->RT, j)[k],
                     sp_matrix_vals(&ws->RT, j)[k]);
    for (int64_t k = 0; k < sp_ws_col_affine_len(ws, j); ++k)
        sp_tape_push(tape, -1 - ws->g_coord[sp_matrix_cols(&ws->GT, j)[k]],
                     sp_matrix_vals(&ws->GT, j)[k]);
    sp_tape_end(tape);
}

SpStatus sp_fix(SpWorkspace *ws, int32_t j, double value, SpFixReason why)
{
    if (!sp_ws_col_live(ws, j) || (ws->col_tag[j] & SP_COL_IN_CONE))
        return SP_REJECTED;
    SpStatus status = why == SP_FIX_BOUNDS ? check_bounds(ws, j, &value)
                      : why == SP_FIX_DUAL ? check_dual(ws, j, value)
                                           : check_empty(ws, j, &value);
    if (status != SP_OK) return status;
    record(ws, j, value);
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *vals = sp_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < sp_ws_col_len(ws, j); ++k)
        sp_ws_shift_sides(ws, rows[k], -vals[k] * value);
    double qjj = 0.0;
    for (int64_t k = 0; ws->Q.rows > 0 && k < sp_matrix_len(&ws->Q, j); ++k)
    {
        const int32_t partner = sp_matrix_cols(&ws->Q, j)[k];
        const double q = sp_matrix_vals(&ws->Q, j)[k];
        if (partner == j)
            qjj = q;
        else
            sp_ws_add_cost(ws, partner, q * value);
    }
    ws->c0 += ws->c[j] * value + 0.5 * qjj * value * value;
    sp_ws_fold_factor(ws, j, value);
    sp_ws_fold_affine(ws, j, value);
    sp_ws_remove_col(ws, j, SP_COL_FIXED);
    return SP_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    int32_t j;
    double value, cost, qjj;
    int64_t rows, partners, affine_rows, factor_rows;
    const int32_t *row, *partner, *affine_row, *factor_row;
    const double *a, *q, *g, *r;
} FixRecord;

static FixRecord decode(const SpRecord *r)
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
    const int64_t tail = at + 1 + f.partners;
    f.factor_row = r->idx + tail;
    f.r = r->val + tail;
    f.factor_rows = 0;
    while (tail + f.factor_rows < r->len && f.factor_row[f.factor_rows] >= 0)
        ++f.factor_rows;
    f.affine_row = f.factor_row + f.factor_rows; /* -1 - t */
    f.g = f.r + f.factor_rows;
    f.affine_rows = r->len - tail - f.factor_rows;
    return f;
}

static void undo_primal(const SpRecord *record, SpRecoverState *s)
{
    const FixRecord f = decode(record);
    s->x[f.j] = f.value;
}

/* a_j'y + g_j'ẑ: what the rows of A and G give the stationarity of column j. */
static double row_term(const FixRecord *f, const SpRecoverState *s)
{
    double sum = 0.0;
    for (int64_t k = 0; k < f->rows; ++k) sum += f->a[k] * s->y[f->row[k]];
    for (int64_t k = 0; s->affine_z && k < f->affine_rows; ++k)
        sum += f->g[k] * s->affine_z[-1 - f->affine_row[k]];
    return sum;
}

/* z_j from the stationarity of column j: c_j + (Qx)_j + r'w + a_j'y + g_j'ẑ + z_j =
 * 0. */
static void undo_dual(const SpRecord *record, SpRecoverState *s)
{
    const FixRecord f = decode(record);
    double gradient = f.cost + f.qjj * f.value;
    for (int64_t k = 0; k < f.partners; ++k) gradient += f.q[k] * s->x[f.partner[k]];
    gradient += sp_factor_gradient(s, f.factor_rows, f.factor_row, f.r);
    s->z[f.j] = -(gradient + row_term(&f, s));
}

static void undo_farkas(const SpRecord *record, SpRecoverState *s)
{
    const FixRecord f = decode(record);
    s->z[f.j] = -row_term(&f, s);
}

static void undo_ray(const SpRecord *record, SpRecoverState *s)
{
    s->x[decode(record).j] = 0.0;
}

const SpRecordOps sp_fix_ops = {
    "fix",       SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    undo_primal, undo_dual,
    undo_farkas, undo_ray};

/* ---- Many at once ------------------------------------------------------- */

/* Columns fixed together (items.h). Their entries are those of the input, and z of
 * most is settled on the input once the point is back (recover.h): only a column of
 * which an earlier record tightened a bound needs it before. Those are derived
 * together, -(c_j + a_j'y), in one pass over the rows of the input; a row that went
 * before the step still has no multiplier. */

static void undo_many_primal(const SpRecord *r, SpRecoverState *s)
{
    for (int64_t at = 0; at < r->len; at += SP_FIX_ITEM)
        s->x[r->idx[at]] = r->val[at];
}

static void undo_many_ray(const SpRecord *r, SpRecoverState *s)
{
    for (int64_t at = 0; at < r->len; at += SP_FIX_ITEM) s->x[r->idx[at]] = 0.0;
}

static void derive_many(const SpRecord *r, SpRecoverState *s, bool costs)
{
    bool any = false;
    for (int64_t at = 0; at < r->len; at += SP_FIX_ITEM)
    {
        const bool asked = r->idx[at + 1] != 0;
        s->z[r->idx[at]] = asked && costs ? -r->val[at + 1] : 0.0;
        any = any || asked;
    }
    if (!any) return;
    /* the items are in the order of their columns */
    const int32_t last = r->idx[r->len - SP_FIX_ITEM];
    uint8_t *asked = calloc((size_t) last + 1, 1);
    if (!asked)
    {
        s->failed = true;
        return;
    }
    for (int64_t at = 0; at < r->len; at += SP_FIX_ITEM)
        asked[r->idx[at]] = r->idx[at + 1] != 0;
    for (int32_t i = 0; i < r->snapshots->count; ++i)
    {
        if (s->y[i] == 0.0) continue;
        const SpLine row = sp_record_line(r, i);
        for (int64_t k = 0; k < row.len; ++k)
            if (row.idx[k] <= last && asked[row.idx[k]])
                s->z[row.idx[k]] -= row.val[k] * s->y[i];
    }
    free(asked);
}

static void undo_many_dual(const SpRecord *r, SpRecoverState *s)
{
    derive_many(r, s, true);
}

static void undo_many_farkas(const SpRecord *r, SpRecoverState *s)
{
    derive_many(r, s, false);
}

const SpRecordOps sp_fix_many_ops = {
    "fix_many",       SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    undo_many_primal, undo_many_dual,
    undo_many_farkas, undo_many_ray};
