/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* substitute(j, row): eliminates column j through the equality row `row`,
 *
 *     x_j = (b - sum_{k != j} a_k x_k) / a_j.
 *
 * Every other row i of column j becomes row_i - (a_ij / a_j) row, its sides shifted
 * by -(a_ij / a_j) b, and the cost of x_j moves to the other columns of the row and
 * to c0. What is left of the row, s = sum_{k != j} a_k x_k = b - a_j x_j, carries
 * the bounds of x_j:
 *
 *   SUB_DROPPED  x_j has no finite bound: the row says nothing more and goes;
 *   SUB_MOVED    the row has one other column x_k (not a cone member): the bounds
 *                become bounds of x_k, intersected with its own, and the row goes;
 *   SUB_KEPT     otherwise the row stays without x_j, with the sides b - a_j u_j and
 *                b - a_j l_j (in the order the sign of a_j gives).
 *
 * Record, everything as it was before the change:
 *
 *   (j, a_j) (row, b) (mode, c_j)
 *   (lower moved, previous lower bound of x_k) (upper moved, previous upper bound)
 *   (R, 0) (k, a_k)...      the R other entries of the row; x_k is the first one
 *   (i, a_ij)...            the other rows of column j, to the end of the record
 *
 * The two bound entries are (0, 0) unless the mode is SUB_MOVED; "moved" says that
 * the bound of x_k in the reduced problem came from x_j.
 *
 * Inverse. x_j follows from the row. For the multipliers, let y' be the multiplier
 * of what became of the row in the reduced problem: the row's own multiplier
 * (SUB_KEPT), zero (SUB_DROPPED), or z_k / a_k (SUB_MOVED) when the normal z_k of
 * x_k lies on a bound that came from x_j, which leaves zero on x_k's own bounds.
 * With c'_k = c_k - c_j a_k / a_j and a'_ik = a_ik - (a_ij / a_j) a_k, the
 * stationarity of every x_k, k != j, in the reduced problem is that of the original
 * problem for
 *
 *     y_row = y' - (c_j + sum_{i != row} a_ij y_i) / a_j,   z_j = -a_j y',
 *
 * and the stationarity of x_j holds by construction. z_j is a normal to the bounds
 * of x_j at x_j because y' is one to the sides (or the bounds of x_k) that came from
 * them: y' > 0 puts s at b - a_j l_j when a_j > 0, that is x_j at l_j, where z_j <
 * 0. A Farkas certificate maps the same way without c_j, and its support value is
 * unchanged; a ray takes x_j = -sum_{k != j} a_k x_k / a_j. */

#include "primitives.h"

enum
{
    SUB_DROPPED = 0,
    SUB_KEPT = 1,
    SUB_MOVED = 2
};

/* Entries of a record before the other entries of the row. */
#define SUB_HEADER 6

typedef struct
{
    int32_t j, row, mode;
    double pivot, rhs, cost;
    bool lower_moved, upper_moved;
    double previous_lower, previous_upper;
    int64_t n_cols, n_rows; /* other entries of the row; other rows of column j */
    const int32_t *col, *in_row;
    const double *a, *a_in_row;
} SubRecord;

static SubRecord decode(const PfRecord *r)
{
    SubRecord s;
    s.j = r->idx[0];
    s.pivot = r->val[0];
    s.row = r->idx[1];
    s.rhs = r->val[1];
    s.mode = r->idx[2];
    s.cost = r->val[2];
    s.lower_moved = r->idx[3] != 0;
    s.previous_lower = r->val[3];
    s.upper_moved = r->idx[4] != 0;
    s.previous_upper = r->val[4];
    s.n_cols = r->idx[5];
    s.col = r->idx + SUB_HEADER;
    s.a = r->val + SUB_HEADER;
    s.in_row = s.col + s.n_cols;
    s.a_in_row = s.a + s.n_cols;
    s.n_rows = r->len - SUB_HEADER - s.n_cols;
    return s;
}

/* ---- Precondition ------------------------------------------------------- */

/* The row must be a finite equality with x_j and another column; the pivot must be
 * a sizable part of the row, and when other rows receive the row, the substitution
 * coefficients a_k / a_j, which scale their entries, must not grow them too much. */
static PfStatus check(const PfWorkspace *ws, int32_t j, int32_t row, double *pivot)
{
    if (j < 0 || j >= ws->n || row < 0 || row >= ws->m || !pf_ws_col_live(ws, j) ||
        !pf_col_linear(ws->col_tag[j]) || !pf_ws_row_live(ws, row) ||
        !(ws->row_tag[row] & PF_ROW_EQ) || !pf_finite(ws->row_lo[row]) ||
        pf_ws_row_len(ws, row) < 2)
        return PF_REJECTED;
    const double a = pf_matrix_get(&ws->A, row, j);
    if (a == 0.0) return PF_REJECTED;
    const double *vals = pf_matrix_vals(&ws->A, row);
    double largest = 0.0, sum = 0.0;
    for (int64_t k = 0; k < pf_ws_row_len(ws, row); ++k)
    {
        largest = fmax(largest, fabs(vals[k]));
        sum += fabs(vals[k]);
    }
    if (fabs(a) < ws->nm.pivot * largest) return PF_REJECTED;
    if (pf_ws_col_len(ws, j) > 1 && sum - fabs(a) > ws->nm.growth * fabs(a))
        return PF_REJECTED;
    *pivot = a;
    return PF_OK;
}

/* The interval of s = b - a_j x_j over the bounds of x_j. */
static void remaining_sides(double pivot, double rhs, double l, double u, double *lo,
                            double *hi)
{
    const double at_lower =
        pf_finite(l) ? rhs - pivot * l : (pivot > 0.0 ? PF_INF : -PF_INF);
    const double at_upper =
        pf_finite(u) ? rhs - pivot * u : (pivot > 0.0 ? -PF_INF : PF_INF);
    *lo = pivot > 0.0 ? at_upper : at_lower;
    *hi = pivot > 0.0 ? at_lower : at_upper;
}

static int32_t other_column(const PfWorkspace *ws, int32_t j, int32_t row)
{
    const int32_t *cols = pf_matrix_cols(&ws->A, row);
    return cols[0] == j ? cols[1] : cols[0];
}

static int32_t mode_of(const PfWorkspace *ws, int32_t j, int32_t row)
{
    if (!pf_finite(ws->col_lo[j]) && !pf_finite(ws->col_hi[j])) return SUB_DROPPED;
    /* Members of cones keep free bounds; their row stays. */
    if (pf_ws_row_len(ws, row) == 2 &&
        !(ws->col_tag[other_column(ws, j, row)] & PF_COL_IN_CONE))
        return SUB_MOVED;
    return SUB_KEPT;
}

/* The bounds of x_k once a_k x_k = s takes the interval [lo, hi] of s. A bound that
 * crosses the other one proves infeasibility; within tolerance it closes x_k. */
static PfStatus moved_bounds(const PfWorkspace *ws, int32_t k, double ak, double lo,
                             double hi, double *lower, double *upper)
{
    const double from_lo = ak > 0.0 ? lo / ak : hi / ak;
    const double from_hi = ak > 0.0 ? hi / ak : lo / ak;
    double l = ws->col_lo[k], u = ws->col_hi[k];
    const bool raised = from_lo > l, lowered = from_hi < u;
    if (raised) l = from_lo;
    if (lowered) u = from_hi;
    if (l > u)
    {
        if (pf_gt(l, u, &ws->nm)) return PF_INFEASIBLE;
        if (raised && !lowered)
            l = u;
        else
            u = l;
    }
    *lower = l;
    *upper = u;
    return PF_OK;
}

/* ---- Record, then apply ------------------------------------------------- */

static void record(PfWorkspace *ws, int32_t j, int32_t row, double pivot,
                   int32_t mode, double lower, double upper)
{
    PfTape *tape = ws->tape;
    const int64_t len = pf_ws_row_len(ws, row);
    const int32_t *cols = pf_matrix_cols(&ws->A, row);
    const double *vals = pf_matrix_vals(&ws->A, row);
    const int32_t k = mode == SUB_MOVED ? other_column(ws, j, row) : -1;
    const double l = k >= 0 ? ws->col_lo[k] : 0.0, u = k >= 0 ? ws->col_hi[k] : 0.0;
    pf_tape_begin(tape, PF_REC_SUBSTITUTE);
    pf_tape_push(tape, j, pivot);
    pf_tape_push(tape, row, ws->row_lo[row]);
    pf_tape_push(tape, mode, ws->c[j]);
    pf_tape_push(tape, k >= 0 && lower != l, l);
    pf_tape_push(tape, k >= 0 && upper != u, u);
    pf_tape_push(tape, (int32_t) (len - 1), 0.0);
    for (int64_t p = 0; p < len; ++p)
        if (cols[p] != j) pf_tape_push(tape, cols[p], vals[p]);
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
        if (rows[p] != row) pf_tape_push(tape, rows[p], a[p]);
    pf_tape_end(tape);
}

/* Works from the record, whose arrays stay put while the matrices move. */
static void apply(PfWorkspace *ws, const SubRecord *s, double lower, double upper)
{
    if (s->cost != 0.0)
    {
        const double ratio = s->cost / s->pivot;
        for (int64_t p = 0; p < s->n_cols; ++p)
            pf_ws_add_cost(ws, s->col[p], -ratio * s->a[p]);
        ws->c0 += ratio * s->rhs;
    }
    for (int64_t p = 0; p < s->n_rows; ++p)
    {
        const int32_t i = s->in_row[p];
        const double scale = -s->a_in_row[p] / s->pivot;
        pf_ws_combine_rows(ws, i, scale, s->row, s->j);
        if (s->rhs == 0.0) continue;
        if (pf_finite(ws->row_lo[i]))
            pf_ws_set_side(ws, i, PF_LOWER, ws->row_lo[i] + scale * s->rhs);
        if (pf_finite(ws->row_hi[i]))
            pf_ws_set_side(ws, i, PF_UPPER, ws->row_hi[i] + scale * s->rhs);
    }
    double lo, hi;
    remaining_sides(s->pivot, s->rhs, ws->col_lo[s->j], ws->col_hi[s->j], &lo, &hi);
    pf_ws_remove_cols(ws, &s->j, 1, PF_COL_SUBSTITUTED);
    if (s->mode == SUB_KEPT)
    {
        pf_ws_set_side(ws, s->row, PF_LOWER, lo);
        pf_ws_set_side(ws, s->row, PF_UPPER, hi);
        return;
    }
    if (s->mode == SUB_MOVED)
    {
        const int32_t k = s->col[0];
        if (s->lower_moved) pf_ws_set_bound(ws, k, PF_LOWER, lower);
        if (s->upper_moved) pf_ws_set_bound(ws, k, PF_UPPER, upper);
    }
    pf_ws_remove_rows(ws, &s->row, 1);
}

PfStatus pf_substitute(PfWorkspace *ws, int32_t j, int32_t row)
{
    double pivot = 0.0, lower = 0.0, upper = 0.0;
    PfStatus status = check(ws, j, row, &pivot);
    if (status != PF_OK) return status;
    const int32_t mode = mode_of(ws, j, row);
    if (mode == SUB_MOVED)
    {
        const int32_t k = other_column(ws, j, row);
        double lo, hi;
        remaining_sides(pivot, ws->row_lo[row], ws->col_lo[j], ws->col_hi[j], &lo,
                        &hi);
        status = moved_bounds(ws, k, pf_matrix_get(&ws->A, row, k), lo, hi, &lower,
                              &upper);
        if (status != PF_OK) return status;
    }
    if (ws->tape->failed) return PF_NO_MEMORY;
    record(ws, j, row, pivot, mode, lower, upper);
    if (ws->tape->failed) return PF_NO_MEMORY;
    const PfRecord last = pf_tape_record(ws->tape, ws->tape->count - 1);
    const SubRecord s = decode(&last);
    apply(ws, &s, lower, upper);
    return PF_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

/* sum_{k != j} a_k x_k */
static double rest_of_row(const SubRecord *s, const double *x)
{
    double sum = 0.0;
    for (int64_t p = 0; p < s->n_cols; ++p) sum += s->a[p] * x[s->col[p]];
    return sum;
}

static void undo_primal(const PfRecord *record, PfRecoverState *state)
{
    const SubRecord s = decode(record);
    state->x[s.j] = (s.rhs - rest_of_row(&s, state->x)) / s.pivot;
}

static void undo_ray(const PfRecord *record, PfRecoverState *state)
{
    const SubRecord s = decode(record);
    state->x[s.j] = -rest_of_row(&s, state->x) / s.pivot;
}

/* y' of the header: the multiplier of what became of the row. A normal of x_k on a
 * bound that came from x_j belongs to the row, as a_k y'. */
static double reduced_multiplier(const SubRecord *s, PfRecoverState *state)
{
    if (s->mode == SUB_KEPT) return state->y[s->row];
    if (s->mode == SUB_DROPPED) return 0.0;
    const int32_t k = s->col[0];
    const double zk = state->z[k];
    if (!(zk > 0.0 && s->upper_moved) && !(zk < 0.0 && s->lower_moved)) return 0.0;
    state->z[k] = 0.0;
    return zk / s->a[0];
}

static void restore_multipliers(const SubRecord *s, PfRecoverState *state,
                                double cost)
{
    const double reduced = reduced_multiplier(s, state);
    double force = cost;
    for (int64_t p = 0; p < s->n_rows; ++p)
        force += s->a_in_row[p] * state->y[s->in_row[p]];
    state->y[s->row] = reduced - force / s->pivot;
    state->z[s->j] = -s->pivot * reduced;
}

static void undo_dual(const PfRecord *record, PfRecoverState *state)
{
    const SubRecord s = decode(record);
    restore_multipliers(&s, state, s.cost);
}

static void undo_farkas(const PfRecord *record, PfRecoverState *state)
{
    const SubRecord s = decode(record);
    restore_multipliers(&s, state, 0.0);
}

const PfRecordOps pf_substitute_ops = {
    "substitute", PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY,
    undo_primal,  undo_dual,
    undo_farkas,  undo_ray};
