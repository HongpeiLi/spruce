/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* fix_at_infinity(j, side): x_j moves to infinity in direction `side` (SP_LOWER:
 * towards -inf) and takes its rows with it.
 *
 * Precondition: x_j is linear, its cost is zero, its bound in that direction is
 * infinite, and no row blocks the direction (the matching lock count is zero). As
 * x_j moves, the activity of each of its rows moves away from one side, s_i, and
 * towards the other, which is infinite since the row does not block x_j. Moving x_j
 * far enough therefore satisfies every one of its rows whatever the other columns
 * are, and at no cost: the problem without column j and its rows has the same
 * optimal value, and each of its solutions extends to one with x_j.
 *
 * Record, with the data as they are before the change:
 *   (j, opposite)      opposite: the bound of x_j on the other side, maybe infinite
 *   (side, rows)       the direction, and the number of removed rows
 * then for each removed row i:
 *   (i, a_ij)
 *   (others, s_i)      s_i: the side the activity moves away from (infinite for a
 *                      free row); others: the number of entries that follow
 *   (k, a_ik) ...      the other entries of row i
 * The rows are copied, not shared through snapshots (tape.h): they leave the problem
 * with x_j, so no later record could share them.
 *
 * Inverse.
 *   Primal: with r_i = sum_k a_ik x_k over the recovered columns, row i holds once
 *     x_j <= (s_i - r_i) / a_ij when moving down (>= when moving up). x_j moves only
 *     as far as needed: it takes the opposite bound or the limit of one row,
 *     whichever lies further in the direction, or zero when nothing limits it.
 *   Dual and Farkas: the removed rows get y = 0. The stationarity of x_j then reads
 *     c_j + z_j = 0, and c_j = 0 (z_j = 0 outright for Farkas), so z_j = 0, which
 *     holds wherever x_j lies; the stationarity of the other columns is unchanged.
 *   Ray: the same limits with zero sides and r_i taken over the direction, starting
 *     from zero rather than from the opposite bound. The component then keeps the
 *     recession conditions of the removed rows and of the bounds of x_j (infinite in
 *     the direction of movement), and leaves the slope alone since c_j = 0.
 *
 * sp_prove_unbounded_column lives here too: it is the case of a cost that improves
 * along the free direction. */

#include "primitives.h"

/* Whether x_j may move without limit towards `side`: a live linear column whose
 * bound there is infinite and which no row blocks in that direction. */
static bool unblocked(const SpWorkspace *ws, int32_t j, SpSide side)
{
    if (j < 0 || j >= ws->n || !sp_ws_col_live(ws, j) ||
        !sp_col_linear(ws->col_tag[j]))
        return false;
    if (side == SP_LOWER) return ws->col_lo[j] == -SP_INF && ws->locks[j].down == 0;
    return side == SP_UPPER && ws->col_hi[j] == SP_INF && ws->locks[j].up == 0;
}

static void record(SpWorkspace *ws, int32_t j, SpSide side)
{
    SpTape *tape = ws->tape;
    const int64_t len = sp_ws_col_len(ws, j);
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *coefs = sp_matrix_vals(&ws->AT, j);
    sp_tape_begin(tape, SP_REC_FIX_AT_INFINITY);
    sp_tape_push(tape, j, side == SP_LOWER ? ws->col_hi[j] : ws->col_lo[j]);
    sp_tape_push(tape, (int32_t) side, (double) len);
    for (int64_t r = 0; r < len; ++r)
    {
        const int32_t i = rows[r];
        const double a = coefs[r];
        /* Moving down lowers the activity when a > 0: it leaves the upper side. */
        const bool leaves_upper = (a > 0.0) == (side == SP_LOWER);
        const int64_t row_len = sp_ws_row_len(ws, i);
        sp_tape_push(tape, i, a);
        sp_tape_push(tape, (int32_t) (row_len - 1),
                     leaves_upper ? ws->row_hi[i] : ws->row_lo[i]);
        const int32_t *cols = sp_matrix_cols(&ws->A, i);
        const double *vals = sp_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < row_len; ++k)
            if (cols[k] != j) sp_tape_push(tape, cols[k], vals[k]);
    }
    sp_tape_end(tape);
}

/* The record as the forward action and the inverses read it. */
typedef struct
{
    int32_t j;
    SpSide side;
    double opposite;
    int64_t rows;
    const int32_t *idx; /* the removed rows, one after another */
    const double *val;
} InfinityRecord;

typedef struct
{
    int32_t i;
    double a;    /* coefficient of x_j */
    double side; /* s_i */
    int64_t others;
    const int32_t *col;
    const double *coef;
} RemovedRow;

static InfinityRecord decode(const SpRecord *r)
{
    InfinityRecord f;
    f.j = r->idx[0];
    f.opposite = r->val[0];
    f.side = (SpSide) r->idx[1];
    f.rows = (int64_t) r->val[1];
    f.idx = r->idx + 2;
    f.val = r->val + 2;
    return f;
}

/* The removed row at offset *pos; advances *pos to the next one. */
static RemovedRow next_row(const InfinityRecord *f, int64_t *pos)
{
    RemovedRow row;
    row.i = f->idx[*pos];
    row.a = f->val[*pos];
    row.others = f->idx[*pos + 1];
    row.side = f->val[*pos + 1];
    row.col = f->idx + *pos + 2;
    row.coef = f->val + *pos + 2;
    *pos += 2 + row.others;
    return row;
}

SpStatus sp_fix_at_infinity(SpWorkspace *ws, int32_t j, SpSide side)
{
    /* Costs cancel to exact zero when they change (sp_ws_add_cost), so a zero cost
     * is a fact here, not a comparison within tolerance. */
    if (!unblocked(ws, j, side) || ws->c[j] != 0.0) return SP_REJECTED;
    record(ws, j, side);
    if (ws->tape->failed) return SP_NO_MEMORY;
    /* The column goes first, and its rows, which the record lists in column order,
     * follow one at a time. */
    sp_ws_remove_col(ws, j, SP_COL_FIXED);
    const SpRecord last = sp_tape_record(ws->tape, ws->tape->count - 1);
    const InfinityRecord f = decode(&last);
    int64_t pos = 0;
    for (int64_t r = 0; r < f.rows; ++r) sp_ws_remove_row(ws, next_row(&f, &pos).i);
    return SP_OK;
}

/* From any feasible point, moving x_j in a direction where its cost improves and
 * nothing stops it lowers the objective without limit. */
SpStatus sp_prove_unbounded_column(const SpWorkspace *ws, int32_t j)
{
    if (j < 0 || j >= ws->n) return SP_REJECTED;
    const double c = ws->c[j];
    if (c > 0.0 && unblocked(ws, j, SP_LOWER)) return SP_UNBOUNDED;
    if (c < 0.0 && unblocked(ws, j, SP_UPPER)) return SP_UNBOUNDED;
    return SP_REJECTED;
}

/* ---- Inverse ------------------------------------------------------------ */

/* The value of x_j nearest to `start` at which every removed row holds, given the
 * other columns in x. A ray uses zero sides. */
static double reach(const InfinityRecord *f, const double *x, double start, bool ray)
{
    const bool down = f->side == SP_LOWER;
    double value = start;
    int64_t pos = 0;
    for (int64_t r = 0; r < f->rows; ++r)
    {
        const RemovedRow row = next_row(f, &pos);
        if (!sp_finite(row.side)) continue; /* a free row holds anywhere */
        double rest = 0.0;
        for (int64_t k = 0; k < row.others; ++k) rest += row.coef[k] * x[row.col[k]];
        const double limit = ((ray ? 0.0 : row.side) - rest) / row.a;
        value = down ? sp_min(value, limit) : sp_max(value, limit);
    }
    return value;
}

static void undo_primal(const SpRecord *record, SpRecoverState *s)
{
    const InfinityRecord f = decode(record);
    const double value = reach(&f, s->x, f.opposite, false);
    s->x[f.j] = sp_finite(value) ? value : 0.0;
}

static void undo_multipliers(const SpRecord *record, SpRecoverState *s)
{
    const InfinityRecord f = decode(record);
    int64_t pos = 0;
    for (int64_t r = 0; r < f.rows; ++r) s->y[next_row(&f, &pos).i] = 0.0;
    s->z[f.j] = 0.0;
}

static void undo_ray(const SpRecord *record, SpRecoverState *s)
{
    const InfinityRecord f = decode(record);
    s->x[f.j] = reach(&f, s->x, 0.0, true);
}

const SpRecordOps sp_fix_at_infinity_ops = {
    "fix_at_infinity", SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    undo_primal,       undo_multipliers,
    undo_multipliers,  undo_ray};
