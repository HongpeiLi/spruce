/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Redundant bounds (PSLP's remove_redundant_bounds), for interior-point solvers,
 * which pay for every finite bound: a bound that a row implies, given the bounds of
 * the row's other columns, is removed.
 *
 * Removals interact: a removed bound leaves its column's rows with an infinite
 * activity on one side, and those rows can then no longer prove bounds of their
 * other columns. The rule plans every removal in one pass, against activities that
 * already count the planned removals as infinite, so each plan holds when it
 * commits. Its choices aim at removing many bounds:
 *
 *   - columns are visited shortest first, as PSLP does: a removal there takes the
 *     fewest rows out of play;
 *   - among the rows that imply a bound, the shortest is the proof;
 *   - the bounds a planned proof uses are needed and stay. Each removed bound is
 *     then implied by one row and bounds of the reduced problem, so tolerances do
 *     not compound along chains of removals.
 *
 * A fixed column keeps its bounds, and singleton rows, which the trivial rules turn
 * into bounds, prove nothing. One pass costs O(nnz + m + n): a counting sort of the
 * columns by length, then one scan of each column for both of its bounds.
 *
 * A row with cone entries proves on its extent (design §6.8): its cone entries,
 * never relaxed, count as infinite in the activities, and the slices of the row
 * are asked for only when they are all the infinite contributions left on the side
 * the bound needs; supported that way, they contribute zero. Supports are facts
 * about the cones, so no removal can take them from a proof, and an extent cannot
 * come from the bound it removes. */

#include "schedule/rule.h"

#include <stdlib.h>
#include <string.h>

/* Bit of a side in the removed and needed masks. */
static uint8_t bit(PfSide side)
{
    return (uint8_t) (1u << side);
}

typedef struct
{
    const PfWorkspace *ws;
    PfActivity *act;  /* [m]: activities once the planned removals commit */
    uint8_t *removed; /* [n]: sides whose bound a plan removes */
    uint8_t *needed;  /* [n]: sides whose bound a planned proof uses */
    /* [2m]: per row and activity (0 minimum, 1 maximum) used by proofs: 1 + the
     * column of the first proof, whose own bound is not needed by it; -1 once the
     * bounds of all columns are needed; 0 before any proof. */
    int32_t *proved;
} Relaxation;

/* A row that implies a bound of x_j. */
typedef struct
{
    int32_t row; /* -1: none */
    int64_t len;
    double a; /* the coefficient of x_j in the row */
} Proof;

/* The contribution of column j with coefficient a, given the sides in `removed`. */
static inline PfContribution contribution(const PfWorkspace *ws, int32_t j, double a,
                                          uint8_t removed)
{
    PfColTag tag = ws->col_tag[j];
    if (removed & bit(PF_LOWER)) tag |= PF_COL_LOWER_INF;
    if (removed & bit(PF_UPPER)) tag |= PF_COL_UPPER_INF;
    return pf_contribution(a, ws->col_lo[j], ws->col_hi[j], tag);
}

static void add(PfActivity *act, PfContribution part, int32_t sign)
{
    if (part.min_inf)
        act->inf_min += sign;
    else
        act->min += sign * part.min;
    if (part.max_inf)
        act->inf_max += sign;
    else
        act->max += sign * part.max;
}

/* The bound of x_j that row i implies, as pf_bound computes it after the planned
 * removals. */
static double implied(const Relaxation *r, int32_t i, int32_t j, double a,
                      PfSide side)
{
    const PfWorkspace *ws = r->ws;
    const bool from_hi = (side == PF_UPPER) == (a > 0.0); /* minimum activity */
    const double row_side = from_hi ? ws->row_hi[i] : ws->row_lo[i];
    const PfContribution own = contribution(ws, j, a, r->removed[j]);
    const PfActivity *act = &r->act[i];
    const bool infinite =
        from_hi ? act->inf_min - own.min_inf > 0 : act->inf_max - own.max_inf > 0;
    if (!pf_finite(row_side) || infinite) return side == PF_UPPER ? PF_INF : -PF_INF;
    const double rest = from_hi ? act->min - (own.min_inf ? 0.0 : own.min)
                                : act->max - (own.max_inf ? 0.0 : own.max);
    return (row_side - rest) / a;
}

/* The bound of x_j that row i implies through its extent (design §6.8): when the
 * infinite contributions to the activity the bound reads, x_j's aside, are the
 * row's cone entries, each slice supported that way, the extent is the finite
 * part. Infinite otherwise, and for a row whose activity is finite there, which
 * implied() reads. */
static double implied_extent(const Relaxation *r, int32_t i, int32_t j, double a,
                             PfSide side)
{
    const PfWorkspace *ws = r->ws;
    const bool from_hi = (side == PF_UPPER) == (a > 0.0); /* minimum activity */
    const double row_side = from_hi ? ws->row_hi[i] : ws->row_lo[i];
    const PfContribution own = contribution(ws, j, a, r->removed[j]);
    const PfActivity *act = &r->act[i];
    const int32_t others =
        from_hi ? act->inf_min - own.min_inf : act->inf_max - own.max_inf;
    if (!pf_finite(row_side) || others == 0 ||
        !pf_support_covers(ws, false, i, others, from_hi ? PF_LOWER : PF_UPPER))
        return side == PF_UPPER ? PF_INF : -PF_INF;
    const double rest = from_hi ? act->min - (own.min_inf ? 0.0 : own.min)
                                : act->max - (own.max_inf ? 0.0 : own.max);
    return (row_side - rest) / a;
}

/* The rows of x_j that imply a wanted bound through their extent, taken as in
 * proof_rows: a second scan, of a workspace with direct cones, under the same
 * order (the shortest row, then the lowest), so that the proofs are those one scan
 * over both readings would find. */
static void extent_rows(const Relaxation *r, int32_t j, const double bound[2],
                        const bool wanted[2], Proof proof[2])
{
    const PfWorkspace *ws = r->ws;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *vals = pf_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < pf_ws_col_len(ws, j); ++k)
    {
        const int32_t i = rows[k];
        const int64_t len = pf_ws_row_len(ws, i);
        for (int s = PF_LOWER; s <= PF_UPPER && len >= 2; ++s)
        {
            if (!wanted[s] ||
                (proof[s].row >= 0 &&
                 (len > proof[s].len || (len == proof[s].len && i > proof[s].row))))
                continue;
            const double v = implied_extent(r, i, j, vals[k], (PfSide) s);
            if (s == PF_UPPER ? pf_le(v, bound[s], &ws->nm)
                              : pf_ge(v, bound[s], &ws->nm))
                proof[s] = (Proof){i, len, vals[k]};
        }
    }
}

/* For each finite bound of x_j that no planned proof needs, the shortest row that
 * implies it (the lowest on ties): proof[side], with row -1 when there is none. One
 * scan serves both sides: removing one bound of x_j leaves what its rows imply for
 * the other unchanged, since `implied` takes x_j out of the activities. */
static void proof_rows(const Relaxation *r, int32_t j, Proof proof[2])
{
    const PfWorkspace *ws = r->ws;
    const double bound[2] = {ws->col_lo[j], ws->col_hi[j]};
    bool wanted[2];
    for (int s = PF_LOWER; s <= PF_UPPER; ++s)
    {
        proof[s].row = -1;
        wanted[s] = pf_finite(bound[s]) && !(r->needed[j] & bit((PfSide) s));
    }
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *vals = pf_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < pf_ws_col_len(ws, j); ++k)
    {
        const int32_t i = rows[k];
        const int64_t len = pf_ws_row_len(ws, i);
        for (int s = PF_LOWER; s <= PF_UPPER && len >= 2; ++s)
        {
            if (!wanted[s] ||
                (proof[s].row >= 0 &&
                 (len > proof[s].len || (len == proof[s].len && i > proof[s].row))))
                continue;
            const double v = implied(r, i, j, vals[k], (PfSide) s);
            if (s == PF_UPPER ? pf_le(v, bound[s], &ws->nm)
                              : pf_ge(v, bound[s], &ws->nm))
                proof[s] = (Proof) {i, len, vals[k]};
        }
    }
    if (ws->support) extent_rows(r, j, bound, wanted, proof);
}

/* Marks as needed the bound of column k that an activity of a row uses: the
 * minimum activity uses the lower bound of a positive entry. */
static void need(Relaxation *r, int32_t k, double a, bool min_activity)
{
    r->needed[k] |= bit((a > 0.0) == min_activity ? PF_LOWER : PF_UPPER);
}

/* Row i proves a bound of x_j through one activity, which uses the bounds of the
 * row's other columns. Marking them all at the first proof and the first column at
 * the second keeps the cost per row linear. */
static void hold(Relaxation *r, int32_t i, int32_t j, bool min_activity)
{
    int32_t *state = &r->proved[2 * (int64_t) i + (min_activity ? 0 : 1)];
    const PfWorkspace *ws = r->ws;
    if (*state == 0)
    {
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        const double *vals = pf_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
            if (cols[k] != j) need(r, cols[k], vals[k], min_activity);
        *state = j + 1;
    }
    else if (*state > 0 && *state - 1 != j)
    {
        const int32_t first = *state - 1;
        need(r, first, pf_ws_coef(ws, i, first), min_activity);
        *state = -1;
    }
}

/* Plans the removal of the bound of x_j on `side`, which `proof` implies, and
 * counts it in the activities. */
static void remove_bound(Relaxation *r, PfPlans *plans, int32_t j, PfSide side,
                         Proof proof)
{
    const PfWorkspace *ws = r->ws;
    pf_plan_bound(plans, j, side, side == PF_UPPER ? PF_INF : -PF_INF, proof.row);
    hold(r, proof.row, j, (side == PF_UPPER) == (proof.a > 0.0));
    const uint8_t before = r->removed[j], after = before | bit(side);
    r->removed[j] = after;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *vals = pf_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < pf_ws_col_len(ws, j); ++k)
    {
        add(&r->act[rows[k]], contribution(ws, j, vals[k], before), -1);
        add(&r->act[rows[k]], contribution(ws, j, vals[k], after), +1);
    }
}

static bool relaxable(const PfWorkspace *ws, int32_t j)
{
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    return pf_ws_col_live(ws, j) && !(ws->col_tag[j] & PF_COL_IN_CONE) &&
           pf_ws_col_len(ws, j) > 0 && (pf_finite(lo) || pf_finite(hi)) &&
           !pf_closed(lo, hi, &ws->nm);
}

static bool enabled(const PfOptions *o)
{
    return o->relax_bounds != 0.0;
}

/* The relaxable candidates, shortest first and in increasing order on ties: the
 * candidates in increasing order (sorted, unless they come so, as on the first
 * run), then a stable counting sort by length, over the lengths up to the longest
 * candidate's. Returns their number, in *order, which the caller frees, or -1
 * without memory. The run so costs the columns it is given, not the rows. */
static int64_t shortest_first(const PfContext *ctx, int32_t **order)
{
    const PfWorkspace *ws = ctx->ws;
    PfIntVec relax = {0};
    *order = NULL;
    if (pf_int_reserve(&relax, ctx->n_cols) != PF_OK) return -1;
    bool increasing = true;
    int64_t longest = 0;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (!relaxable(ws, j)) continue;
        increasing =
            increasing && (relax.count == 0 || relax.data[relax.count - 1] < j);
        relax.data[relax.count++] = j;
        if (pf_ws_col_len(ws, j) > longest) longest = pf_ws_col_len(ws, j);
    }
    if (!increasing && pf_sort_ids(&relax, ws->n) != PF_OK)
    {
        pf_int_free(&relax);
        return -1;
    }
    const int64_t count = relax.count;
    int64_t *start =
        count > 0 ? calloc((size_t) longest + 2, sizeof(int64_t)) : NULL;
    *order = count > 0 ? malloc((size_t) count * sizeof(int32_t)) : NULL;
    if (count > 0 && (!start || !*order))
    {
        free(start);
        free(*order);
        *order = NULL;
        pf_int_free(&relax);
        return -1;
    }
    for (int64_t k = 0; k < count; ++k)
        ++start[pf_ws_col_len(ws, relax.data[k]) + 1];
    for (int64_t len = 0; count > 0 && len <= longest; ++len)
        start[len + 1] += start[len];
    for (int64_t k = 0; k < count; ++k)
    {
        const int32_t j = relax.data[k];
        (*order)[start[pf_ws_col_len(ws, j)]++] = j;
    }
    free(start);
    pf_int_free(&relax);
    return count;
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    int32_t *order;
    const int64_t count = shortest_first(ctx, &order);
    if (count <= 0)
    {
        if (count < 0) ctx->plans->failed = true;
        return;
    }
    const size_t m = (size_t) (ws->m > 0 ? ws->m : 1);
    const size_t n = (size_t) (ws->n > 0 ? ws->n : 1);
    Relaxation r = {ws, malloc(m * sizeof(PfActivity)), calloc(n, 1), calloc(n, 1),
                    calloc(2 * m, sizeof(int32_t))};
    const bool made = r.act && r.removed && r.needed && r.proved;
    if (!made)
        ctx->plans->failed = true;
    else
        memcpy(r.act, ws->act, (size_t) ws->m * sizeof(PfActivity));
    for (int64_t k = 0; made && k < count; ++k)
    {
        const int32_t j = order[k];
        Proof proof[2];
        proof_rows(&r, j, proof);
        if (proof[PF_UPPER].row >= 0)
            remove_bound(&r, ctx->plans, j, PF_UPPER, proof[PF_UPPER]);
        if (proof[PF_LOWER].row >= 0)
            remove_bound(&r, ctx->plans, j, PF_LOWER, proof[PF_LOWER]);
    }
    free(r.act);
    free(r.removed);
    free(r.needed);
    free(r.proved);
    free(order);
}

const PfRule pf_rule_relax_bounds = {"relax_bounds", PF_FINAL,
                                     PF_CHANGE(PF_COL_BOUNDS), enabled, find};
