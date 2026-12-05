/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Activity propagation (PSLP's primal propagation).
 *
 * A finite side of a row bounds each column by what the other columns leave: with
 * the minimum activity of row i over every column but x_k finite, a_ik x_k is at
 * most row_hi minus that minimum. Only a side whose activity has at most one
 * infinite contribution can say anything finite: with none, every column of the row
 * gets a bound; with one, only the column that contributes it.
 *
 * The rule works in waves over the bounds as the plans proposed so far will leave
 * them. A wave derives bounds from its rows, keeps the tightest proposal per column
 * and side (the lowest row on ties, so the result does not depend on the order of
 * the rows), and proposes those; the rows whose activity they change form the next
 * wave. A proposal of one wave depends only on earlier waves, so the committer,
 * which applies the plans in order, verifies each against a workspace that already
 * holds what it was derived from. A row joins at most PF_VISITS waves per call,
 * which bounds the work by a multiple of the entries of the rows reached; cycles
 * that converge slowly continue at the next call, and the minimum gain of
 * pf_improves_lower and pf_improves_upper ends them.
 *
 * With expose_new_bounds = 0 (interior point), a bound that is infinite, or too
 * large to enter activities, stays so unless the new value fixes the column. */

#include "schedule/rule.h"

#include <stdlib.h>

enum
{
    PF_VISITS = 3,   /* waves a row may join in one call */
    PF_QUEUED = 0x80 /* flag: the row is in the next wave */
};

/* A column whose bounds a plan of this call changes, or which has a proposal in the
 * current wave. */
typedef struct
{
    double lo, hi;   /* its bounds once the plans proposed so far commit */
    int64_t wave;    /* the wave best[] belongs to */
    int32_t best[2]; /* per side: index of the wave's proposal, or -1 */
} Column;

typedef struct
{
    int32_t col, row;
    PfSide side;
    double value;
} Proposal;

typedef struct
{
    const PfWorkspace *ws;
    const PfNumerics *nm;
    PfPlans *plans;
    bool expose;
    int32_t *slot; /* [n]: 1 + index in cols, 0 for a column no plan touches */
    Column *cols;
    int64_t n_cols, cols_capacity;
    uint8_t *flags; /* [m]: waves joined, and PF_QUEUED */
    PfIntVec wave, next;
    PfDblVec lo, hi; /* bounds of the columns of the row in process, by position */
    Proposal *found; /* the current wave's proposals, one per column and side */
    int64_t n_found, found_capacity;
    int64_t wave_id;
    int32_t infeasible; /* a row whose activity cannot meet its sides, or -1 */
    bool failed, crossed;
} Propagation;

/* Extreme activities of a row: finite parts, the number of infinite contributions,
 * and the position of the last one. */
typedef struct
{
    double min, max;
    int32_t inf_min, inf_max;
    int64_t at_min, at_max;
} Extremes;

/* A bound that can enter an activity: finite and not huge. */
static bool usable(double bound, const PfNumerics *nm)
{
    return !pf_huge(bound, nm);
}

static void bounds_of(const Propagation *p, int32_t j, double *lo, double *hi)
{
    if (p->slot[j] > 0)
    {
        const Column *c = &p->cols[p->slot[j] - 1];
        *lo = c->lo, *hi = c->hi;
    }
    else
        *lo = p->ws->col_lo[j], *hi = p->ws->col_hi[j];
}

/* The entry of column j, created on first use. Entries move when one is added. */
static Column *column(Propagation *p, int32_t j)
{
    if (p->slot[j] == 0)
    {
        if (pf_grow((void **) &p->cols, &p->cols_capacity, p->n_cols + 1,
                    sizeof(Column)) != PF_OK)
        {
            p->failed = true;
            return NULL;
        }
        p->cols[p->n_cols] =
            (Column) {p->ws->col_lo[j], p->ws->col_hi[j], -1, {-1, -1}};
        p->slot[j] = (int32_t) ++p->n_cols;
    }
    return &p->cols[p->slot[j] - 1];
}

static void queue(Propagation *p, int32_t i)
{
    const uint8_t flags = p->flags[i];
    if ((flags & PF_QUEUED) || (flags & ~PF_QUEUED) >= PF_VISITS ||
        pf_ws_row_len(p->ws, i) < 2)
        return;
    if (pf_int_push(&p->next, i) != PF_OK)
    {
        p->failed = true;
        return;
    }
    p->flags[i] = flags | PF_QUEUED;
}

/* ---- One wave ----------------------------------------------------------- */

/* The extreme activities of row i; also keeps the bounds of its columns. */
static Extremes extremes(Propagation *p, int32_t i)
{
    const PfWorkspace *ws = p->ws;
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    PfAcc min = pf_acc(0.0), max = pf_acc(0.0);
    Extremes e = {0.0, 0.0, 0, 0, -1, -1};
    for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
    {
        const double a = vals[k];
        double lo, hi;
        bounds_of(p, cols[k], &lo, &hi);
        p->lo.data[k] = lo, p->hi.data[k] = hi;
        const double for_min = a > 0.0 ? lo : hi, for_max = a > 0.0 ? hi : lo;
        if (usable(for_min, p->nm))
            pf_acc_axpy(&min, a, for_min);
        else
            ++e.inf_min, e.at_min = k;
        if (usable(for_max, p->nm))
            pf_acc_axpy(&max, a, for_max);
        else
            ++e.inf_max, e.at_max = k;
    }
    e.min = min.sum + min.compensation;
    e.max = max.sum + max.compensation;
    return e;
}

/* Keeps the tightest proposal per column and side of the wave. */
static void propose(Propagation *p, int32_t j, PfSide side, double value,
                    int32_t row)
{
    Column *c = column(p, j);
    if (!c) return;
    if (c->wave != p->wave_id)
    {
        c->wave = p->wave_id;
        c->best[PF_LOWER] = c->best[PF_UPPER] = -1;
    }
    if (c->best[side] >= 0)
    {
        Proposal *q = &p->found[c->best[side]];
        const bool tighter = side == PF_UPPER ? value < q->value : value > q->value;
        if (tighter || (value == q->value && row < q->row))
            q->value = value, q->row = row;
        return;
    }
    if (pf_grow((void **) &p->found, &p->found_capacity, p->n_found + 1,
                sizeof(Proposal)) != PF_OK)
    {
        p->failed = true;
        return;
    }
    c->best[side] = (int32_t) p->n_found;
    p->found[p->n_found++] = (Proposal) {j, row, side, value};
}

/* A bound of x_j, now in [lo, hi], that row `row` implies: proposed if it is worth
 * a plan. */
static void consider(Propagation *p, int32_t j, double lo, double hi, PfSide side,
                     double value, int32_t row)
{
    const PfNumerics *nm = p->nm;
    const double current = side == PF_UPPER ? hi : lo;
    const double other = side == PF_UPPER ? lo : hi;
    /* A value past the other bound comes from an activity that used that bound and
     * meets its side within tolerance (process_row checked it): the excess is that
     * tolerance divided by a small coefficient. The column is fixed, not the
     * problem infeasible. */
    if (side == PF_UPPER ? value < other : value > other) value = other;
    const bool improves = side == PF_UPPER ? pf_improves_upper(value, current, nm)
                                           : pf_improves_lower(value, current, nm);
    /* A bound that the preset does not expose, or that gains too little, is still
     * worth a plan when it fixes the column. */
    const bool exposes = !p->expose && !usable(current, nm);
    const bool fixes = (exposes || !improves) && usable(other, nm) &&
                       pf_eq(value, other, nm) && !pf_eq(current, other, nm);
    if (((exposes || !improves) && !fixes) || pf_huge(value, nm) ||
        (p->ws->col_tag[j] & PF_COL_IN_CONE))
        return;
    propose(p, j, side, value, row);
}

/* The bounds that side `upper` of row i (row_hi, else row_lo) implies. */
static void derive(Propagation *p, int32_t i, const Extremes *e, bool upper)
{
    const PfWorkspace *ws = p->ws;
    const double side = upper ? ws->row_hi[i] : ws->row_lo[i];
    const int32_t infinite = upper ? e->inf_min : e->inf_max;
    if (!pf_finite(side) || infinite > 1) return;
    const double activity = upper ? e->min : e->max;
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    const int64_t first = infinite == 0 ? 0 : upper ? e->at_min : e->at_max;
    const int64_t last = infinite == 0 ? pf_ws_row_len(ws, i) : first + 1;
    for (int64_t k = first; k < last; ++k)
    {
        const double a = vals[k];
        /* row_hi caps a x_k from above: an upper bound for a > 0. The activity used
         * the opposite bound of x_k, which the slack of the side extends; with one
         * infinite contribution, the activity is that of the other columns. */
        const PfSide bound = (a > 0.0) == upper ? PF_UPPER : PF_LOWER;
        const double lo = p->lo.data[k], hi = p->hi.data[k];
        const double used = infinite > 0 ? 0.0 : bound == PF_UPPER ? lo : hi;
        consider(p, cols[k], lo, hi, bound, used + (side - activity) / a, i);
    }
}

static void process_row(Propagation *p, int32_t i)
{
    const int64_t len = pf_ws_row_len(p->ws, i);
    if (pf_dbl_reserve(&p->lo, len) != PF_OK || pf_dbl_reserve(&p->hi, len) != PF_OK)
    {
        p->failed = true;
        return;
    }
    const Extremes e = extremes(p, i);
    if ((e.inf_min == 0 && pf_gt(e.min, p->ws->row_hi[i], p->nm)) ||
        (e.inf_max == 0 && pf_lt(e.max, p->ws->row_lo[i], p->nm)))
    {
        p->infeasible = i;
        return;
    }
    derive(p, i, &e, true);
    derive(p, i, &e, false);
}

/* A tighter bound of x_j changes one extreme activity of each of its rows: rows
 * where that extreme meets a finite side join the next wave. */
static void queue_rows(Propagation *p, int32_t j, PfSide side)
{
    const PfWorkspace *ws = p->ws;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *vals = pf_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < pf_ws_col_len(ws, j); ++k)
    {
        const bool min_changed = (vals[k] > 0.0) == (side == PF_LOWER);
        const int32_t i = rows[k];
        if (pf_finite(min_changed ? ws->row_hi[i] : ws->row_lo[i])) queue(p, i);
    }
}

/* Proposes the wave's bounds and applies them to the overlay, as pf_bound will. */
static void close_wave(Propagation *p)
{
    for (int64_t k = 0; k < p->n_found && !p->failed; ++k)
    {
        const Proposal q = p->found[k];
        pf_plan_bound(p->plans, q.col, q.side, q.value, q.row);
        Column *c = column(p, q.col);
        const double other = q.side == PF_UPPER ? c->lo : c->hi;
        const double value = pf_eq(q.value, other, p->nm) ? other : q.value;
        if (q.side == PF_UPPER)
            c->hi = value;
        else
            c->lo = value;
        /* Bounds that cross: the commit proves the problem infeasible. */
        p->crossed |= pf_gt(c->lo, c->hi, p->nm);
        queue_rows(p, q.col, q.side);
    }
    p->n_found = 0;
}

/* ---- The rule ----------------------------------------------------------- */

/* Whether row i, as it stands, can imply a bound or prove infeasibility. */
static bool promising(const PfWorkspace *ws, int32_t i)
{
    const PfActivity *act = &ws->act[i];
    return pf_ws_row_len(ws, i) >= 2 &&
           ((pf_finite(ws->row_hi[i]) && act->inf_min <= 1) ||
            (pf_finite(ws->row_lo[i]) && act->inf_max <= 1));
}

static bool enabled(const PfOptions *o)
{
    return o->rule_propagation != 0.0;
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    Propagation p = {0};
    p.ws = ws;
    p.nm = &ws->nm;
    p.plans = ctx->plans;
    p.expose = ctx->options->expose_new_bounds != 0.0;
    p.infeasible = -1;
    p.slot = calloc((size_t) (ws->n > 0 ? ws->n : 1), sizeof(int32_t));
    p.flags = calloc((size_t) (ws->m > 0 ? ws->m : 1), sizeof(uint8_t));
    p.failed = !p.slot || !p.flags;
    for (int64_t k = 0; k < ctx->n_rows && !p.failed; ++k)
        if (pf_ws_row_live(ws, ctx->rows[k]) && promising(ws, ctx->rows[k]))
            queue(&p, ctx->rows[k]);
    while (p.next.count > 0 && !p.failed && !p.crossed && p.infeasible < 0)
    {
        const PfIntVec wave = p.next;
        p.next = p.wave;
        p.wave = wave;
        p.next.count = 0;
        ++p.wave_id;
        for (int64_t k = 0; k < p.wave.count && p.infeasible < 0 && !p.failed; ++k)
        {
            const int32_t i = p.wave.data[k];
            p.flags[i] = (uint8_t) ((p.flags[i] & ~PF_QUEUED) + 1);
            process_row(&p, i);
        }
        close_wave(&p);
    }
    if (p.infeasible >= 0 && !p.failed)
        pf_plan_infeasible_row(ctx->plans, p.infeasible);
    if (p.failed) ctx->plans->failed = true;
    free(p.slot);
    free(p.flags);
    free(p.cols);
    free(p.found);
    pf_int_free(&p.wave);
    pf_int_free(&p.next);
    pf_dbl_free(&p.lo);
    pf_dbl_free(&p.hi);
}

const PfRule pf_rule_propagation = {
    "propagation", PF_MEDIUM, PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_ROW_SIDES),
    enabled, find};
