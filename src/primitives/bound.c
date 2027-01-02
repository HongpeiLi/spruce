/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* bound(j, side, v, proof): sets a bound of column j.
 *
 * A tighter bound is implied by the proof and the current bounds of its other
 * columns. A looser bound replaces one that the proof implies. The proof is a row
 * of A, or a row r of G of any length whose coordinate has e_r in K_k*
 * (sp_support_unit): the valid row g_r'x >= -h_r. Either is read on its extent
 * (support.h): the bounds of its box columns and the supports of its slices on
 * direct cones.
 *
 * Record: (j, v) (side, previous bound) (proof, its coefficient of x_j), and
 * (snapshot of the proof row, 0) when tightening; the proof is a row of A, or
 * sp_affine_proof of the input coordinate of its row of G. In a solution of the
 * reduced problem, the normal of a tightened bound belongs to the proof, and the
 * inverse moves it there (transfer). Propagation proves many bounds from one row,
 * and their records share its snapshot until the row changes. */

#include "items.h"
#include "primitives.h"

#include <stdlib.h>

/* The proof of a bound: row `row` of A, or of G when `affine`, in which x_j has the
 * coefficient a. */
typedef struct
{
    bool affine;
    int32_t row;
    double a;
} Proof;

/* Reads the proof code of sp_bound: a live row of A, or a live row of G with e_r in
 * K_k*. */
static bool read_proof(const SpWorkspace *ws, int32_t code, int32_t j, Proof *p)
{
    if (code >= 0)
    {
        if (code >= ws->m || !sp_ws_row_live(ws, code)) return false;
        *p = (Proof) {false, code, sp_ws_coef(ws, code, j)};
        return true;
    }
    const int32_t r = -2 - code;
    if (code > -2 || r >= ws->G.rows || !sp_ws_affine_live(ws, r) ||
        !sp_support_unit(ws, r))
        return false;
    const int64_t q = sp_matrix_find(&ws->G, &ws->GT, r, j);
    *p = (Proof) {true, r, q < 0 ? 0.0 : ws->G.val[q]};
    return true;
}

static bool implies(double implied, double bound, SpSide side, const SpNumerics *nm)
{
    return side == SP_UPPER ? sp_le(implied, bound, nm) : sp_ge(implied, bound, nm);
}

/* Records bound(j, side, value) with its proof code and coefficient, and, when
 * tightening, the snapshot of the proof row; then sets the bound. */
static void commit(SpWorkspace *ws, int32_t j, SpSide side, double value,
                   double current, int32_t proof, double a, bool tighter,
                   int32_t snapshot)
{
    SpTape *tape = ws->tape;
    sp_tape_begin(tape, SP_REC_BOUND);
    sp_tape_push(tape, j, value);
    sp_tape_push(tape, (int32_t) side, current);
    sp_tape_push(tape, proof, a);
    if (tighter) sp_tape_push(tape, snapshot, 0.0);
    sp_tape_end(tape);
    sp_ws_set_bound(ws, j, side, value);
}

/* Whether the proof row meets the side that bounds x_j on `side`, at the row's
 * scale, with x_j at `at` and its other columns at the extreme extent the bound
 * comes from. A row of G has only its lower side, -h_r: its upper side, infinite,
 * is always met. */
static bool meets_side(const SpWorkspace *ws, const Proof *p, int32_t j, SpSide side,
                       double at)
{
    const double a = p->a;
    if ((side == SP_UPPER) == (a > 0.0))
        return p->affine || sp_le(a * at + sp_extent_min_without(ws, p->row, j, a),
                                  ws->row_hi[p->row], &ws->nm);
    const double lo = p->affine ? sp_affine_side(ws, p->row) : ws->row_lo[p->row];
    return sp_ge(a * at + sp_line_extent_max_without(ws, p->affine, p->row, j, a),
                 lo, &ws->nm);
}

/* A tighter bound at or past the other bound of x_j is judged by the proof row at
 * its own scale: the problem is infeasible if the row cannot be met with x_j at
 * that other bound. Otherwise the row meets its side within its tolerance there,
 * and a bound past the other one by no more than x_j's tolerance closes the column
 * at the other bound (the row relaxed by what it misses); one further past is the
 * row's tolerance divided by a small coefficient, which says nothing on x_j's
 * scale, and is refused. A bound short of the other one is set as it is, however
 * close: closing the column there would cut the problem by the gap, and a rule
 * that finds the two equal up to rounding proposes the other bound itself. */
SpStatus sp_bound(SpWorkspace *ws, int32_t j, SpSide side, double value,
                  int32_t proof)
{
    Proof p;
    if (!sp_ws_col_live(ws, j) || (ws->col_tag[j] & SP_COL_IN_CONE) ||
        !read_proof(ws, proof, j, &p) || p.a == 0.0)
        return SP_REJECTED;
    const double current = side == SP_LOWER ? ws->col_lo[j] : ws->col_hi[j];
    const double other = side == SP_LOWER ? ws->col_hi[j] : ws->col_lo[j];
    const bool tighter = side == SP_UPPER ? value < current : value > current;
    const double implied = sp_line_implied_bound(ws, p.affine, p.row, j, p.a, side);
    if (!implies(implied, tighter ? value : current, side, &ws->nm) ||
        value == current)
        return SP_REJECTED;
    if (tighter && (side == SP_UPPER ? value <= other : value >= other))
    {
        if (!meets_side(ws, &p, j, side, other)) return SP_INFEASIBLE;
        if (!sp_eq(value, other, &ws->nm)) return SP_REJECTED;
        value = other;
    }
    const int32_t snapshot = !tighter   ? -1
                             : p.affine ? sp_snapshot_affine_row(ws, p.row)
                                        : sp_snapshot_row(ws, p.row);
    commit(ws, j, side, value, current,
           p.affine ? sp_affine_proof(ws->g_coord[p.row]) : proof, p.a, tighter,
           snapshot);
    return SP_OK;
}

/* ---- Relaxations in a batch --------------------------------------------- */

/* sp_relax_bounds proves and commits; the caller only orders the columns. Each
 * relaxation is checked as sp_bound checks one, against the workspace as the
 * relaxations before it left it, and recorded as sp_bound records it. The batch adds
 * what one step cannot see: the bounds that its proofs read stay, so that each
 * relaxed bound is implied by one row over bounds of the reduced problem and
 * tolerances do not compound along chains. */

/* Bit of a side in the needed masks. */
static uint8_t side_bit(SpSide side)
{
    return (uint8_t) (1u << side);
}

typedef struct
{
    SpWorkspace *ws;
    uint8_t *needed; /* [n]: sides whose bound a relaxation of the batch read */
    /* [2m]: per row and activity (0 least, 1 greatest) that proofs read: 1 + the
     * column of the first proof, whose own bound it did not read; -1 once the
     * bounds of all its columns are read; 0 before any proof. */
    int32_t *proved;
} Batch;

/* A row of x_j that implies a bound: the shortest, then the lowest. */
typedef struct
{
    int32_t row; /* -1: none */
    int64_t len;
    double a; /* the coefficient of x_j in the row */
} Candidate;

/* The bound of x_j that row i implies on `side`, read through the row's box part
 * alone: infinite unless every infinite contribution to the activity it reads is
 * x_j's own; or, with `extent`, through its extent: infinite unless those
 * contributions, x_j's aside, are the row's cone entries, each slice supported that
 * way. Where finite, sp_line_implied_bound's value, bit for bit. */
static double implied(const SpWorkspace *ws, int32_t i, int32_t j, double a,
                      SpSide side, bool extent)
{
    const bool from_hi = (side == SP_UPPER) == (a > 0.0); /* least activity */
    const double row_side = from_hi ? ws->row_hi[i] : ws->row_lo[i];
    const SpContribution own =
        sp_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const SpActivity *act = &ws->act[i];
    const int32_t others =
        from_hi ? act->inf_min - own.min_inf : act->inf_max - own.max_inf;
    if (!sp_finite(row_side) || (others > 0) != extent ||
        (extent &&
         !sp_support_covers(ws, false, i, others, from_hi ? SP_LOWER : SP_UPPER)))
        return side == SP_UPPER ? SP_INF : -SP_INF;
    const double rest = from_hi ? act->min - (own.min_inf ? 0.0 : own.min)
                                : act->max - (own.max_inf ? 0.0 : own.max);
    return (row_side - rest) / a;
}

/* For each side of x_j in `wanted`, the shortest row of two entries or more that
 * implies its bound in the workspace as it is, the lowest on ties: sp_bound's check,
 * made on every row that could be the proof. First through box parts, then, in a
 * workspace with direct cones, through extents, under the same order, so that a
 * row's slices are asked about only when the row could be the proof. One scan
 * serves both sides: relaxing one bound of x_j leaves what its rows imply for the
 * other unchanged, since x_j is taken out of the activities, up to the rounding of
 * an activity recomputed exactly (relax). */
static void search(const SpWorkspace *ws, int32_t j, const bool wanted[2],
                   Candidate best[2])
{
    const double bound[2] = {ws->col_lo[j], ws->col_hi[j]};
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *vals = sp_matrix_vals(&ws->AT, j);
    const int64_t len_j = sp_ws_col_len(ws, j);
    best[SP_LOWER].row = best[SP_UPPER].row = -1;
    for (int pass = 0; pass < (ws->support ? 2 : 1); ++pass)
        for (int64_t k = 0; k < len_j; ++k)
        {
            const int32_t i = rows[k];
            const int64_t len = sp_ws_row_len(ws, i);
            for (int s = SP_LOWER; s <= SP_UPPER && len >= 2; ++s)
            {
                if (!wanted[s] ||
                    (best[s].row >= 0 &&
                     (len > best[s].len || (len == best[s].len && i > best[s].row))))
                    continue;
                const double v = implied(ws, i, j, vals[k], (SpSide) s, pass > 0);
                if (implies(v, bound[s], (SpSide) s, &ws->nm))
                    best[s] = (Candidate) {i, len, vals[k]};
            }
        }
}

/* Marks as needed the bound of column k that an activity of a row reads: the least
 * activity reads the lower bound of a positive entry. */
static void need(Batch *b, int32_t k, double a, bool least)
{
    b->needed[k] |= side_bit((a > 0.0) == least ? SP_LOWER : SP_UPPER);
}

/* Row i proved a bound of x_j through one activity, which reads the bounds of the
 * row's other columns. Marking them all at the first proof and the first column at
 * the second keeps the cost per row linear. */
static void hold(Batch *b, int32_t i, int32_t j, bool least)
{
    int32_t *state = &b->proved[2 * (int64_t) i + (least ? 0 : 1)];
    const SpWorkspace *ws = b->ws;
    if (*state == 0)
    {
        const int32_t *cols = sp_matrix_cols(&ws->A, i);
        const double *vals = sp_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < sp_ws_row_len(ws, i); ++k)
            if (cols[k] != j) need(b, cols[k], vals[k], least);
        *state = j + 1;
    }
    else if (*state > 0 && *state - 1 != j)
    {
        const int32_t first = *state - 1;
        need(b, first, sp_ws_coef(ws, i, first), least);
        *state = -1;
    }
}

/* Relaxes the bound of x_j on `side` that row c->row implies, and records it as
 * sp_bound records a relaxation. The search checked the proof against the workspace
 * as it is unless the column's other bound went since (`checked` false): the
 * activities of the column's rows then changed, and may have been recomputed
 * exactly, so the proof is checked again, as sp_bound checks one. */
static bool relax(Batch *b, int32_t j, SpSide side, const Candidate *c, bool checked)
{
    SpWorkspace *ws = b->ws;
    const double current = side == SP_LOWER ? ws->col_lo[j] : ws->col_hi[j];
    if (!checked && !implies(sp_line_implied_bound(ws, false, c->row, j, c->a, side),
                             current, side, &ws->nm))
        return false;
    commit(ws, j, side, side == SP_UPPER ? SP_INF : -SP_INF, current, c->row, c->a,
           false, -1);
    hold(b, c->row, j, (side == SP_UPPER) == (c->a > 0.0));
    return true;
}

SpStatus sp_relax_bounds(SpWorkspace *ws, int64_t count, const int32_t *cols)
{
    const size_t m = (size_t) (ws->m > 0 ? ws->m : 1);
    const size_t n = (size_t) (ws->n > 0 ? ws->n : 1);
    Batch b = {ws, calloc(n, 1), calloc(2 * m, sizeof(int32_t))};
    if (!b.needed || !b.proved)
    {
        free(b.needed);
        free(b.proved);
        return SP_NO_MEMORY;
    }
    int64_t relaxed = 0;
    for (int64_t k = 0; k < count; ++k)
    {
        const int32_t j = cols[k];
        if (j < 0 || j >= ws->n || !sp_ws_col_live(ws, j) ||
            (ws->col_tag[j] & SP_COL_IN_CONE) ||
            sp_closed(ws->col_lo[j], ws->col_hi[j], &ws->nm))
            continue;
        const bool wanted[2] = {
            sp_finite(ws->col_lo[j]) && !(b.needed[j] & side_bit(SP_LOWER)),
            sp_finite(ws->col_hi[j]) && !(b.needed[j] & side_bit(SP_UPPER))};
        if (!wanted[SP_LOWER] && !wanted[SP_UPPER]) continue;
        Candidate best[2];
        search(ws, j, wanted, best);
        const bool upper =
            best[SP_UPPER].row >= 0 && relax(&b, j, SP_UPPER, &best[SP_UPPER], true);
        const bool lower = best[SP_LOWER].row >= 0 &&
                           relax(&b, j, SP_LOWER, &best[SP_LOWER], !upper);
        relaxed += upper + lower;
    }
    free(b.needed);
    free(b.proved);
    return relaxed > 0 ? SP_OK : SP_REJECTED;
}

/* ---- Inverse ------------------------------------------------------------ */

/* A tightened bound of x_j: the proof's code, its coefficient a of x_j, and its
 * entries. */
typedef struct
{
    int32_t j, side, proof;
    double value, previous, a;
    SpLine row;
} Tightened;

/* Moves the normal of a tightened bound to its proof: a_pj * delta = z_j, the
 * proof's multiplier (y of a row of A, affine_z of a row of G) takes delta, and the
 * other columns of the row absorb -a_pk * delta, so stationarity is unchanged. The
 * row holds x_j as well, whose normal then goes to zero exactly.
 *
 * The cones stay dual feasible. Of a slice sigma of the proof row, the extent used
 * sigma where the bound came from the row's least activity (an upper side), which
 * needs sigma in K*, and -sigma otherwise; delta has the sign of the row's normal at
 * that side, so the move adds |delta| times that vector to -z_K. A row of G is used
 * at its lower side -h_r, where delta <= 0, and the move adds |delta| e_r, in K_k*,
 * to -affine_z_k. Where the bound is active the proof is tight and every slice of it
 * zero, so complementarity holds. */
static void transfer(const Tightened *t, SpRecoverState *s)
{
    const double zj = s->z[t->j];
    const bool active = t->side == SP_UPPER ? zj > 0.0 : zj < 0.0;
    if (!active || (t->proof < 0 && !s->affine_z)) return;
    if (sp_finite(t->previous) &&
        fabs(t->previous - t->value) <= s->tolerance * (1.0 + fabs(t->previous)))
        return; /* the previous bound holds the normal as well */
    const double delta = zj / t->a;
    if (t->proof >= 0)
        s->y[t->proof] += delta;
    else
        s->affine_z[-2 - t->proof] += delta;
    for (int64_t k = 0; k < t->row.len; ++k)
        s->z[t->row.idx[k]] -= t->row.val[k] * delta;
    s->z[t->j] = 0.0;
}

static void undo(const SpRecord *r, SpRecoverState *s)
{
    const int32_t side = r->idx[1];
    const double value = r->val[0], previous = r->val[1];
    if (side == SP_UPPER ? value >= previous : value <= previous) return;
    const Tightened t = {r->idx[0],
                         side,
                         r->idx[2],
                         value,
                         previous,
                         r->val[2],
                         sp_record_line(r, r->idx[3])};
    transfer(&t, s);
}

const SpRecordOps sp_bound_ops = {
    "bound", SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    NULL,    undo,
    undo,    NULL};

/* Many tightened bounds (items.h), each proved by a row of the input. The normals
 * the row's other columns absorb include those of columns that went before the step,
 * which are set when recovery reaches them. */
static void undo_many(const SpRecord *r, SpRecoverState *s)
{
    for (int64_t at = r->len - SP_BOUND_ITEM; at >= 0; at -= SP_BOUND_ITEM)
    {
        const int32_t *idx = r->idx + at;
        const double *val = r->val + at;
        const Tightened t = {idx[0],
                             idx[1],
                             idx[2],
                             val[0],
                             val[1],
                             val[2],
                             sp_record_line(r, idx[2])};
        transfer(&t, s);
    }
}

const SpRecordOps sp_bound_many_ops = {
    "bound_many", SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    NULL,         undo_many,
    undo_many,    NULL};
