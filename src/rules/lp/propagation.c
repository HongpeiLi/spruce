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
 * holds what it was derived from. A row joins at most propagation_visits waves per
 * call, which bounds the work by a multiple of the entries of the rows reached;
 * cycles that converge slowly continue at the next call, and the minimum gain of
 * sp_improves_lower and sp_improves_upper ends them.
 *
 * With expose_new_bounds = 0 (interior point), a bound that is infinite, or too
 * large to enter activities, stays so unless the new value fixes the column.
 *
 * A bound is exact up to rounding, never up to tolerance: a column is
 * closed at its other bound only when the derived value coincides with it within
 * the residue of the sum it came from (|side| and the |a_l b_l| of the others,
 * divided by |a_k|), or crosses it within x_k's tolerance, where the row is relaxed
 * by what it misses. Bounds that agree only within tolerance stay apart: closing
 * them would cut the problem, and a row of small coefficients turns the cut into a
 * large move of its other columns. A value whose residue exceeds x_k's tolerance,
 * the cancellation of large terms, is not used.
 *
 * Cones. A row with cone entries is read on its extent: its
 * cone entries contribute zero on a side where each of its slices is supported,
 * and the activity of its box columns, over the bounds the plans will leave, does
 * the rest; coordinates of direct cones are never bounded. The slices of a row are
 * asked for only when they can decide: for a finite side whose box part has at
 * most one infinite contribution, with a box column a proposal could bound, or
 * whose box part alone misses the other side. A row r of G whose coordinate has
 * e_r in K_k* (sp_support_unit) is the row g_r'x >= -h_r and propagates as one,
 * its bounds proved by (k, e_r) (sp_affine_proof); its candidates are the rows of
 * G whose activity or coefficients changed, and on the first run those of every
 * affine cone, read through the cone: its PSD diagonals, or each of its rows,
 * taken in increasing index. A change of a cone's membership leaves its rows as
 * they are, e_r in K_k* included, and makes none a candidate. The waves hold rows
 * of G as -1 - r, and on ties a row of A comes before a row of G.
 *
 * On a pool, without direct cones, whose supports a row fills its
 * cache with: the promising candidates are found in parts (queue_on), and a wave
 * of many rows runs in parts (wave_part), each over a range of the wave, reading
 * the overlay of bounds, which no row of a wave changes, and listing the bounds its
 * rows derive; keep_wave keeps them in the order of the parts, by the same rule of
 * the tightest and the lowest row, so that the waves and their plans are the same
 * for every number of threads. */

#include "schedule/rule.h"

#include <stdlib.h>
#include <string.h>

/* Flag of a row: it is in the next wave. The bits below count the waves it joined,
 * at most 127 (propagation_visits). */
enum
{
    SP_QUEUED = 0x80
};

/* A column whose bounds a plan of this call changes, or which has a proposal in the
 * current wave. */
typedef struct
{
    double lo, hi;   /* its bounds once the plans proposed so far commit */
    int64_t wave;    /* the wave best[] belongs to */
    int32_t best[2]; /* per side: index of the wave's proposal, or -1 */
    int32_t col;
} Column;

typedef struct
{
    int32_t col, row; /* row: a row of A, or -1 - r for row r of G */
    SpSide side;
    double value;
} Proposal;

/* What a part of a wave on the pool derives (wave_part): the bounds its rows
 * imply, in the order process_row derives them, before any is kept or dropped, and
 * the first of its rows that proves infeasibility; and the promising candidates of
 * a part of a first wave queued on the pool (queue_on). */
typedef struct
{
    Proposal *derived;
    int64_t n_derived, capacity;
    int64_t end; /* the place after the last row it processed */
    int32_t infeasible;
    bool proved, failed;
    SpIntVec queued; /* queue_on's */
} WavePart;

/* The rule's scratch for waves on the pool, kept with its state: the cut of a
 * wave (kept here, not in the frames of the serial loops), a part per range of it,
 * and per worker the bounds of the row in process. */
typedef struct
{
    SpRanges ranges;
    int64_t at[SP_POOL_MOST_PARTS]; /* queue_on's: where each part's rows go */
    WavePart *parts;
    int32_t n_parts;
    SpDblVec *lo, *hi;
    int32_t n_workers;
} Waves;

typedef struct
{
    const SpWorkspace *ws;
    const SpNumerics *nm;
    SpPlans *plans;
    SpPool *pool;   /* the workspace's, for waves without cones; NULL otherwise */
    Waves *waves;   /* the scratch of the waves on the pool */
    WavePart *part; /* in a part of a wave on the pool: where its bounds go */
    bool expose;
    int32_t visits; /* waves a row may join in one call (propagation_visits) */
    bool conic;     /* the workspace has direct cones */
    bool affine;    /* it has live rows of G */
    /* The rule's scratch (State), all zero between calls: */
    int32_t *slot;    /* [n]: 1 + index in cols, 0 for a column no plan touches */
    uint8_t *flags;   /* [m]: waves joined, and SP_QUEUED */
    uint8_t *g_flags; /* [rows of G], the same, for rows of G */
    /* The rows queued in this call, as in the waves: each wave is the rows queued
     * while the one before it ran, which follow it here. */
    SpIntVec *queued;
    Column *cols;
    int64_t n_cols, cols_capacity;
    SpDblVec lo, hi; /* bounds of the columns of the row in process, by position */
    Proposal *found; /* the current wave's proposals, one per column and side */
    int64_t n_found, found_capacity;
    int64_t wave_id;
    int32_t infeasible; /* a row whose extent cannot meet its sides, as `row` */
    bool proved, failed, crossed;
} Propagation;

/* A row of A, or a row of G as the row g_r'x >= -h_r: its entries and sides. */
typedef struct
{
    const int32_t *cols;
    const double *vals;
    int64_t len;
    double lo, hi;
    bool affine;
    int32_t index; /* in A, or in G */
} Line;

static Line line_of(const SpWorkspace *ws, int32_t row)
{
    if (row >= 0)
        return (Line) {sp_matrix_cols(&ws->A, row),
                       sp_matrix_vals(&ws->A, row),
                       sp_ws_row_len(ws, row),
                       ws->row_lo[row],
                       ws->row_hi[row],
                       false,
                       row};
    const int32_t r = -1 - row;
    return (Line) {sp_matrix_cols(&ws->G, r),
                   sp_matrix_vals(&ws->G, r),
                   sp_ws_affine_len(ws, r),
                   sp_affine_side(ws, r),
                   SP_INF,
                   true,
                   r};
}

/* The order of rows on ties: rows of A by index, then rows of G by index. */
static int64_t row_key(int32_t row)
{
    return row >= 0 ? row : (int64_t) INT32_MAX + 1 - (int64_t) row;
}

/* Extreme activities of a row over its box columns: finite parts, the magnitudes
 * of their terms, the number of infinite contributions and the position of the
 * last one; and the number of its cone entries, whose slices decide the rest. */
typedef struct
{
    double min, max;
    double min_mag, max_mag; /* sum of |a_k b_k| over the finite part */
    int32_t inf_min, inf_max;
    int64_t at_min, at_max;
    int64_t cones;
} Extremes;

/* A bound that can enter an activity: finite and not huge. */
static bool usable(double bound, const SpNumerics *nm)
{
    return !sp_huge(bound, nm);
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
        if (sp_grow((void **) &p->cols, &p->cols_capacity, p->n_cols + 1,
                    sizeof(Column)) != SP_OK)
        {
            p->failed = true;
            return NULL;
        }
        p->cols[p->n_cols] =
            (Column) {p->ws->col_lo[j], p->ws->col_hi[j], -1, {-1, -1}, j};
        p->slot[j] = (int32_t) ++p->n_cols;
    }
    return &p->cols[p->slot[j] - 1];
}

/* Adds row `row` (of A, or -1 - r of G) to the next wave, unless it is there or has
 * joined p->visits waves. A row of A needs two entries (one is a singleton row,
 * which the trivial rules take); a row of G, its own rule, one. */
static void queue(Propagation *p, int32_t row)
{
    uint8_t *flags = row >= 0 ? &p->flags[row] : &p->g_flags[-1 - row];
    const int64_t len =
        row >= 0 ? sp_ws_row_len(p->ws, row) : sp_ws_affine_len(p->ws, -1 - row);
    if ((*flags & SP_QUEUED) || (*flags & ~SP_QUEUED) >= p->visits ||
        len < (row >= 0 ? 2 : 1))
        return;
    if (sp_int_push(p->queued, row) != SP_OK)
    {
        p->failed = true;
        return;
    }
    *flags |= SP_QUEUED;
}

/* ---- One wave ----------------------------------------------------------- */

/* The extreme activities of a row; also keeps the bounds of its columns. With
 * `conic` constant in each call, the loop of a workspace without cones is that of
 * a row of an LP. */
static inline Extremes extremes_of(Propagation *p, const Line *row, bool conic)
{
    const int32_t *cols = row->cols;
    const double *vals = row->vals;
    const SpColTag *tag = p->ws->col_tag;
    SpAcc min = sp_acc(0.0), max = sp_acc(0.0);
    Extremes e = {0.0, 0.0, 0.0, 0.0, 0, 0, -1, -1, 0};
    for (int64_t k = 0; k < row->len; ++k)
    {
        const double a = vals[k];
        double lo, hi;
        bounds_of(p, cols[k], &lo, &hi);
        p->lo.data[k] = lo, p->hi.data[k] = hi;
        if (conic && (tag[cols[k]] & SP_COL_IN_CONE))
        {
            ++e.cones; /* its slice decides */
            continue;
        }
        const double for_min = a > 0.0 ? lo : hi, for_max = a > 0.0 ? hi : lo;
        if (usable(for_min, p->nm))
            sp_acc_axpy(&min, a, for_min);
        else
            ++e.inf_min, e.at_min = k;
        if (usable(for_max, p->nm))
            sp_acc_axpy(&max, a, for_max);
        else
            ++e.inf_max, e.at_max = k;
    }
    e.min = min.sum + min.compensation;
    e.max = max.sum + max.compensation;
    e.min_mag = min.magnitude;
    e.max_mag = max.magnitude;
    return e;
}

static Extremes extremes(Propagation *p, const Line *row)
{
    return p->conic ? extremes_of(p, row, true) : extremes_of(p, row, false);
}

/* Keeps the tightest proposal per column and side of the wave. In a part of a wave
 * on the pool, the part lists it instead, for keep_wave to keep in the same order.
 */
static void propose(Propagation *p, int32_t j, SpSide side, double value,
                    int32_t row)
{
    if (p->part)
    {
        WavePart *w = p->part;
        if (sp_grow((void **) &w->derived, &w->capacity, w->n_derived + 1,
                    sizeof(Proposal)) != SP_OK)
            p->failed = true;
        else
            w->derived[w->n_derived++] = (Proposal) {j, row, side, value};
        return;
    }
    Column *c = column(p, j);
    if (!c) return;
    if (c->wave != p->wave_id)
    {
        c->wave = p->wave_id;
        c->best[SP_LOWER] = c->best[SP_UPPER] = -1;
    }
    if (c->best[side] >= 0)
    {
        Proposal *q = &p->found[c->best[side]];
        const bool tighter = side == SP_UPPER ? value < q->value : value > q->value;
        if (tighter || (value == q->value && row_key(row) < row_key(q->row)))
            q->value = value, q->row = row;
        return;
    }
    if (sp_grow((void **) &p->found, &p->found_capacity, p->n_found + 1,
                sizeof(Proposal)) != SP_OK)
    {
        p->failed = true;
        return;
    }
    c->best[side] = (int32_t) p->n_found;
    p->found[p->n_found++] = (Proposal) {j, row, side, value};
}

/* A bound of x_j, now in [lo, hi], that row `row` implies, `value`, computed as
 * used + (side - activity) / a from terms whose magnitudes sum to `terms`:
 * proposed if it is worth a plan. Restrictions are exact: the bound
 * closes x_j at its other bound only when the two coincide up to the residue of the
 * computation, of magnitude |used| + terms / |a| on x_j's scale, never because they
 * agree within tolerance; a row that knows x_j only to more than its tolerance (a
 * coefficient small against the rest of the row) bounds nothing. What is worth a
 * plan is decided first: a value within the residue of the other bound is within
 * x_j's tolerance of it, so a bound that neither gains enough nor comes that close
 * is left before its magnitude is computed. */
static void consider(Propagation *p, int32_t j, double lo, double hi, SpSide side,
                     double value, double used, double terms, double a, int32_t row)
{
    const SpNumerics *nm = p->nm;
    const double current = side == SP_UPPER ? hi : lo;
    const double other = side == SP_UPPER ? lo : hi;
    const bool near = usable(other, nm) && sp_eq(value, other, nm);
    const bool crosses = side == SP_UPPER ? value < other : value > other;
    const bool improves = side == SP_UPPER ? sp_improves_upper(value, current, nm)
                                           : sp_improves_lower(value, current, nm);
    /* A bound that the preset does not expose, or that gains too little, is still
     * worth a plan when it closes the column. A value past the other bound comes
     * from an activity that used that bound and meets the side within the row's
     * tolerance (process_row checked it): the data contradict each other by no
     * more than that. Within x_j's tolerance, x_j closes at `other` (the row
     * relaxed by what it misses); beyond it, the excess is the row's tolerance
     * divided by a small coefficient, which says nothing on x_j's scale. */
    const bool exposes = !p->expose && !usable(current, nm);
    if ((crosses || exposes || !improves) && !near) return;
    if ((p->ws->col_tag[j] & SP_COL_IN_CONE) || sp_huge(value, nm)) return;
    const double magnitude = fabs(used) + terms / fabs(a);
    if (sp_residue(magnitude, nm) > sp_tolerance(value, value, nm)) return;
    if (near && (crosses || sp_coincide(value, other, magnitude, nm)))
    {
        if (current != other) propose(p, j, side, other, row);
        return;
    }
    if (exposes || !improves) return;
    propose(p, j, side, value, row);
}

/* Whether consider() could propose a bound of x_j, now in [lo, hi], on `side`: not
 * when the preset exposes no new bound and neither bound of x_j enters activities.
 */
static bool could_bound(const Propagation *p, double lo, double hi, SpSide side)
{
    const double current = side == SP_UPPER ? hi : lo;
    const double other = side == SP_UPPER ? lo : hi;
    return p->expose || usable(current, p->nm) || usable(other, p->nm);
}

/* Whether the slices of a row with cone entries can let side `upper` (row_hi, else
 * row_lo) bound a column, whose box part has `infinite` infinite contributions,
 * the last at position `at`; and, if so, whether they all are supported toward the
 * activity that side reads (below for the least activity, which row_hi caps). */
static bool slices_allow(Propagation *p, const Line *row, const Extremes *e,
                         bool upper, int32_t infinite, int64_t at)
{
    if (infinite == 1)
    {
        const double a = row->vals[at];
        const SpSide bound = (a > 0.0) == upper ? SP_UPPER : SP_LOWER;
        if (!could_bound(p, p->lo.data[at], p->hi.data[at], bound)) return false;
    }
    else if (e->cones == row->len)
        return false; /* no box column to bound */
    return sp_support_supported(p->ws, row->affine, row->index,
                                upper ? SP_LOWER : SP_UPPER);
}

/* The bounds that side `upper` of the row (row_hi, else row_lo) implies. */
static void derive(Propagation *p, int32_t id, const Line *row, const Extremes *e,
                   bool upper)
{
    const double side = upper ? row->hi : row->lo;
    const int32_t infinite = upper ? e->inf_min : e->inf_max;
    if (!sp_finite(side) || infinite > 1) return;
    const int64_t at = upper ? e->at_min : e->at_max;
    if (e->cones > 0 && !slices_allow(p, row, e, upper, infinite, at)) return;
    const double activity = upper ? e->min : e->max;
    const double terms = fabs(side) + (upper ? e->min_mag : e->max_mag);
    const int64_t first = infinite == 0 ? 0 : at;
    const int64_t last = infinite == 0 ? row->len : first + 1;
    const int32_t *cols = row->cols;
    const double *vals = row->vals;
    for (int64_t k = first; k < last; ++k)
    {
        const double a = vals[k];
        /* row_hi caps a x_k from above: an upper bound for a > 0. The activity used
         * the opposite bound of x_k, which the slack of the side extends; with one
         * infinite contribution, the activity is that of the other columns. The
         * bound is computed from the side and the terms of the activity, divided by
         * a, and from `used`. A value that does not tighten x_k proposes nothing,
         * and most do not: they are left before consider(). A coordinate of a direct
         * cone, whose bounds are infinite, takes no bound: consider() passes over
         * it. */
        const SpSide bound = (a > 0.0) == upper ? SP_UPPER : SP_LOWER;
        const double lo = p->lo.data[k], hi = p->hi.data[k];
        const double used = infinite > 0 ? 0.0 : bound == SP_UPPER ? lo : hi;
        const double value = used + (side - activity) / a;
        if (bound == SP_UPPER ? !(value < hi) : !(value > lo)) continue;
        consider(p, cols[k], lo, hi, bound, value, used, terms, a, id);
    }
}

/* Whether the extreme `upper` activity (the least when false) of a row, whose box
 * part is finite, is that box part: each slice supported that way. Asked when the
 * box part misses a side, of a row with a box column (the rows propagation asks
 * about are those with a box column to bound). */
static bool extent_is_box(const Propagation *p, const Line *row, const Extremes *e,
                          bool upper)
{
    return e->cones == 0 || (e->cones < row->len &&
                             sp_support_supported(p->ws, row->affine, row->index,
                                                  upper ? SP_UPPER : SP_LOWER));
}

/* Whether side `upper` (row_hi, else row_lo) of a row with `entries` cone entries
 * is settled to say nothing before its extremes: it is infinite, or its box part
 * has at most one infinite contribution in the workspace's activity, which the
 * bounds of this call only lower, so that derive asks for its support in any case
 * under expose_new_bounds, and a slice refutes it. */
static bool side_silent(const Propagation *p, const Line *row, const SpActivity *act,
                        int32_t entries, bool upper)
{
    if (!sp_finite(upper ? row->hi : row->lo)) return true;
    if ((upper ? act->inf_min : act->inf_max) - entries > 1) return false;
    return !sp_support_supported(p->ws, row->affine, row->index,
                                 upper ? SP_LOWER : SP_UPPER);
}

/* Whether a row with cone entries says nothing, known before its extremes: a row
 * of cone entries only bounds nothing and proves nothing (derive, extent_is_box);
 * under expose_new_bounds, a row whose sides are both settled so (side_silent),
 * asked in derive's order, row_hi first. Rows with fewer than two infinite
 * contributions either way are left to their extremes, uncounted. */
static bool silent(const Propagation *p, const Line *row)
{
    const SpWorkspace *ws = p->ws;
    const SpActivity *act =
        row->affine ? &ws->g_act[row->index] : &ws->act[row->index];
    if (act->inf_min < 2 || act->inf_max < 2) return false;
    const int32_t entries = sp_support_entries(ws, row->affine, row->index);
    if (entries == 0) return false;
    if (entries == row->len) return true;
    return p->expose && side_silent(p, row, act, entries, true) &&
           side_silent(p, row, act, entries, false);
}

static void process_row(Propagation *p, int32_t id)
{
    const Line row = line_of(p->ws, id);
    if (p->conic && silent(p, &row)) return;
    if (sp_dbl_reserve(&p->lo, row.len) != SP_OK ||
        sp_dbl_reserve(&p->hi, row.len) != SP_OK)
    {
        p->failed = true;
        return;
    }
    const Extremes e = extremes(p, &row);
    if ((e.inf_min == 0 && sp_gt(e.min, row.hi, p->nm) &&
         extent_is_box(p, &row, &e, false)) ||
        (e.inf_max == 0 && sp_lt(e.max, row.lo, p->nm) &&
         extent_is_box(p, &row, &e, true)))
    {
        p->infeasible = id;
        p->proved = true;
        return;
    }
    derive(p, id, &row, &e, true);
    derive(p, id, &row, &e, false);
}

/* A tighter bound of x_j changes one extreme activity of each of its rows: rows
 * where that extreme meets a finite side join the next wave. The rows of G read
 * their greatest activity, which meets their side -h_r. */
static void queue_rows(Propagation *p, int32_t j, SpSide side)
{
    const SpWorkspace *ws = p->ws;
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *vals = sp_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < sp_ws_col_len(ws, j); ++k)
    {
        const bool min_changed = (vals[k] > 0.0) == (side == SP_LOWER);
        const int32_t i = rows[k];
        if (sp_finite(min_changed ? ws->row_hi[i] : ws->row_lo[i])) queue(p, i);
    }
    if (!p->affine) return;
    rows = sp_matrix_cols(&ws->GT, j);
    vals = sp_matrix_vals(&ws->GT, j);
    for (int64_t k = 0; k < sp_ws_col_affine_len(ws, j); ++k)
    {
        const bool max_changed = (vals[k] > 0.0) == (side == SP_UPPER);
        if (max_changed && sp_support_unit(ws, rows[k])) queue(p, -1 - rows[k]);
    }
}

/* The proof of sp_bound for a row of the waves. */
static int32_t proof_of(int32_t row)
{
    return row >= 0 ? row : sp_affine_proof(-1 - row);
}

/* Proposes the wave's bounds and applies them to the overlay, as sp_bound will. A
 * bound is compared with the other bound of its column as it stood when its row was
 * read (consider); one proposed by another row of the same wave only closes the
 * column when the two cross, which sp_bound settles: within x_j's tolerance it
 * closes x_j at the other bound, beyond it it proves infeasibility or refuses the
 * bound, and the waves stop. Bounds that merely come close meet again in the next
 * wave, through the row that derived the second one. */
static void close_wave(Propagation *p)
{
    for (int64_t k = 0; k < p->n_found && !p->failed; ++k)
    {
        const Proposal q = p->found[k];
        sp_plan_bound(p->plans, q.col, q.side, q.value, proof_of(q.row));
        Column *c = column(p, q.col);
        const double other = q.side == SP_UPPER ? c->lo : c->hi;
        double value = q.value;
        if (q.side == SP_UPPER ? value < other : value > other)
        {
            if (sp_eq(value, other, p->nm))
                value = other;
            else
                p->crossed = true;
        }
        if (q.side == SP_UPPER)
            c->hi = value;
        else
            c->lo = value;
        queue_rows(p, q.col, q.side);
    }
    p->n_found = 0;
}

/* ---- The rule ----------------------------------------------------------- */

/* Whether row i of A, or of G when `affine`, of `len` entries, whose activity has
 * `inf_min` and `inf_max` infinite contributions, can say anything through side hi
 * (its upper side, finite) or lo: it has a box column, its box part has at most
 * one infinite contribution on the activity that side reads, and no question asked
 * at the row's epoch refuted the support that side needs (sp_support_refuted,
 * asked last). A row of cone entries only bounds nothing, and its extent is never
 * its box part (extent_is_box). */
static bool conic_promising(const SpWorkspace *ws, bool affine, int32_t i,
                            int64_t len, int32_t inf_min, int32_t inf_max, bool hi,
                            bool lo)
{
    const int32_t entries = sp_support_entries(ws, affine, i);
    hi = hi && inf_min - entries <= 1;
    lo = lo && inf_max - entries <= 1;
    if (entries == 0 || entries >= len || (!hi && !lo)) return false;
    const unsigned refuted = sp_support_refuted(ws, affine, i);
    return (hi && !(refuted & (1u << SP_LOWER))) ||
           (lo && !(refuted & (1u << SP_UPPER)));
}

/* Whether row i, as it stands, can imply a bound or prove infeasibility; a row with
 * cone entries is judged on its box part and what its slices are known to allow. */
static bool promising(const SpWorkspace *ws, int32_t i)
{
    const SpActivity *act = &ws->act[i];
    if (sp_ws_row_len(ws, i) < 2) return false;
    const bool hi = sp_finite(ws->row_hi[i]), lo = sp_finite(ws->row_lo[i]);
    if ((hi && act->inf_min <= 1) || (lo && act->inf_max <= 1)) return true;
    if (!ws->support || !(hi || lo)) return false;
    return conic_promising(ws, false, i, sp_ws_row_len(ws, i), act->inf_min,
                           act->inf_max, hi, lo);
}

/* The same for row r of G as g_r'x >= -h_r, which needs e_r in K_k*. */
static bool affine_promising(const SpWorkspace *ws, int32_t r)
{
    if (!sp_ws_affine_live(ws, r) || sp_ws_affine_len(ws, r) < 1 ||
        !sp_support_unit(ws, r))
        return false;
    const SpActivity *act = &ws->g_act[r];
    if (act->inf_max <= 1) return true;
    return conic_promising(ws, true, r, sp_ws_affine_len(ws, r), 0, act->inf_max,
                           false, true);
}

static bool enabled(const SpOptions *o)
{
    return o->rule_propagation != 0.0;
}

/* The rows of G of the cones handed whole (a first run) that can have e_r in K_k*,
 * PSD diagonals (found in one pass of the cone's rows) or every row of another cone,
 * in increasing index, into `rows`. */
static SpStatus rows_of_cones(const SpContext *ctx, SpIntVec *rows)
{
    const SpCones *cones = &ctx->ws->cones;
    rows->count = 0;
    for (int64_t t = 0; t < ctx->n_cones; ++t)
    {
        const int32_t k = ctx->cones[t];
        const SpConeInfo *cone = &cones->cone[k];
        if (!cone->live || !cone->affine) continue;
        const bool psd = cone->type == SPRUCE_PSD;
        if (sp_int_reserve(rows, rows->count + (psd ? cone->order : cone->n_rows)) !=
            SP_OK)
            return SP_NO_MEMORY;
        const int32_t *list = sp_cone_rows(cones, k);
        for (int32_t q = 0; !psd && q < cone->n_rows; ++q)
            rows->data[rows->count++] = list[q];
        for (int32_t q = 0, from = 0; psd && q < cone->order; ++q)
        {
            const int32_t r =
                sp_cone_row_at(cones, k, sp_geometry_psd_slot(q, q), &from);
            if (r >= 0) rows->data[rows->count++] = r;
        }
    }
    return sp_sort_ids(rows, ctx->ws->G.rows);
}

/* Processes rows [begin, end) of the wave whose first row is at place `first` of
 * `queued`, in order, each joining the wave, until one proves infeasibility or
 * memory runs out; returns the place after the last row processed. The one loop
 * that processes rows, the serial wave's and a part's, so that process_row stays
 * inlined in it. */
static int64_t process_rows(Propagation *p, int64_t first, int64_t begin,
                            int64_t end)
{
    int64_t k = begin;
    for (; k < end && !p->proved && !p->failed; ++k)
    {
        const int32_t row = p->queued->data[first + k];
        uint8_t *flags = row >= 0 ? &p->flags[row] : &p->g_flags[-1 - row];
        *flags = (uint8_t) ((*flags & ~SP_QUEUED) + 1);
        process_row(p, row);
    }
    return k;
}

/* ---- Waves on the pool --------------------------------------------------- */

/* The parts of a wave and the workers' bounds, widened; false when memory runs
 * out, and the wave is then processed as one. */
static bool waves_for(Waves *w, int32_t parts, int32_t workers)
{
    if (parts > w->n_parts)
    {
        WavePart *grown = realloc(w->parts, (size_t) parts * sizeof(WavePart));
        if (!grown) return false;
        memset(grown + w->n_parts, 0,
               (size_t) (parts - w->n_parts) * sizeof(WavePart));
        w->parts = grown;
        w->n_parts = parts;
    }
    if (workers > w->n_workers)
    {
        SpDblVec *lo = realloc(w->lo, (size_t) workers * sizeof(SpDblVec));
        if (lo) w->lo = lo;
        SpDblVec *hi = realloc(w->hi, (size_t) workers * sizeof(SpDblVec));
        if (hi) w->hi = hi;
        if (!lo || !hi) return false;
        memset(w->lo + w->n_workers, 0,
               (size_t) (workers - w->n_workers) * sizeof(SpDblVec));
        memset(w->hi + w->n_workers, 0,
               (size_t) (workers - w->n_workers) * sizeof(SpDblVec));
        w->n_workers = workers;
    }
    return true;
}

typedef struct
{
    const Propagation *p;
    int64_t first; /* the place of the wave's first row in `queued` */
} WaveRun;

/* The rows of a range of the wave, in order, as the serial wave processes them,
 * through a copy of the rule's view whose bounds of the row in process are the
 * worker's and whose bounds derived go to the part (propose). Within a wave the
 * overlay of bounds does not change, and a row of a workspace without direct cones
 * reads no cache: a part writes its rows' flags, its worker's bounds and its own
 * list. */
static void wave_part(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    const WaveRun *run = context;
    const Propagation *p = run->p;
    WavePart *w = &p->waves->parts[part];
    Propagation q = *p;
    q.lo = p->waves->lo[worker];
    q.hi = p->waves->hi[worker];
    q.part = w;
    q.proved = q.failed = false;
    w->n_derived = 0;
    w->end = process_rows(&q, run->first, begin, end);
    p->waves->lo[worker] = q.lo;
    p->waves->hi[worker] = q.hi;
    w->infeasible = q.infeasible;
    w->proved = q.proved;
    w->failed = q.failed;
}

/* Rows weigh as much as about eight entries (run_waves). */
static int64_t wave_weight(const void *data, int64_t k)
{
    (void) data;
    return 8 * k;
}

/* The bounds the parts derived, kept in the order of the parts as the serial wave
 * keeps them (propose): the same tightest proposal per column and side, the lowest
 * row on ties, in the order of their first derivation. A part that proves
 * infeasibility ends the wave there, as the serial wave ends: the rows after it,
 * which the later parts processed, get their flags back. */
static void keep_wave(Propagation *p, const SpRanges *ranges, int64_t first)
{
    for (int32_t k = 0; k < ranges->parts && !p->failed; ++k)
    {
        const WavePart *w = &p->waves->parts[k];
        for (int64_t t = 0; t < w->n_derived && !p->failed; ++t)
        {
            const Proposal d = w->derived[t];
            propose(p, d.col, d.side, d.value, d.row);
        }
        if (w->failed) p->failed = true;
        if (!w->proved) continue;
        p->infeasible = w->infeasible;
        p->proved = true;
        for (int32_t later = k + 1; later < ranges->parts; ++later)
            for (int64_t t = ranges->bound[later]; t < p->waves->parts[later].end;
                 ++t)
            {
                const int32_t row = p->queued->data[first + t];
                uint8_t *flags = row >= 0 ? &p->flags[row] : &p->g_flags[-1 - row];
                *flags = (uint8_t) ((*flags - 1) | SP_QUEUED);
            }
        return;
    }
}

/* Runs the waves from the queued rows to the end. On a pool, a wave of rows enough
 * runs in parts (wave_part), whose bounds keep_wave keeps as the serial wave does.
 */
static void run_waves(Propagation *p)
{
    int64_t next = 0; /* the first row of the next wave in `queued` */
    while (next < p->queued->count && !p->failed && !p->crossed && !p->proved)
    {
        const int64_t first = next;
        next = p->queued->count;
        ++p->wave_id;
        SpRanges *ranges = &p->waves->ranges;
        ranges->parts = 1;
        if (p->pool)
            sp_pool_ranges(p->pool, ranges, next - first, wave_weight, NULL, 0);
        if (ranges->parts > 1 &&
            waves_for(p->waves, ranges->parts, sp_pool_workers(p->pool)))
        {
            WaveRun run = {p, first};
            sp_pool_for(p->pool, ranges, wave_part, &run);
            keep_wave(p, ranges, first);
        }
        else
            process_rows(p, first, 0, next - first);
        close_wave(p);
    }
}

/* The scratch of the rule, kept from call to call so that a call costs what it
 * reaches, not the size of the problem: zero between calls, the columns of `cols`
 * and the rows of `queued` cleared at the end of each. */
typedef struct
{
    SpRuleState base;
    int32_t *slot;
    uint8_t *flags, *g_flags;
    int64_t cols, rows, g_rows; /* covered */
    SpIntVec queued;
    Waves waves;
} State;

static void release(SpRuleState *state)
{
    State *s = (State *) state;
    free(s->slot);
    free(s->flags);
    free(s->g_flags);
    sp_int_free(&s->queued);
    for (int32_t k = 0; k < s->waves.n_parts; ++k)
    {
        free(s->waves.parts[k].derived);
        sp_int_free(&s->waves.parts[k].queued);
    }
    free(s->waves.parts);
    for (int32_t k = 0; k < s->waves.n_workers; ++k)
    {
        sp_dbl_free(&s->waves.lo[k]);
        sp_dbl_free(&s->waves.hi[k]);
    }
    free(s->waves.lo);
    free(s->waves.hi);
    free(s);
}

/* Room for `count` zero entries of `size` bytes in *v, which covers *covered. */
static bool cover(void **v, int64_t *covered, int64_t count, size_t size)
{
    if (count <= *covered) return true;
    if (count < 2 * *covered) count = 2 * *covered;
    void *grown = realloc(*v, (size_t) count * size);
    if (!grown) return false;
    memset((char *) grown + (size_t) *covered * size, 0,
           (size_t) (count - *covered) * size);
    *v = grown;
    *covered = count;
    return true;
}

/* The rule's scratch in *home, made there if none, covering the workspace; NULL
 * when memory runs out. */
static State *state_of(const SpWorkspace *ws, SpRuleState **home)
{
    if (!*home)
    {
        State *made = calloc(1, sizeof(State));
        if (!made) return NULL;
        made->base.release = release;
        *home = &made->base;
    }
    State *s = (State *) *home;
    return cover((void **) &s->slot, &s->cols, ws->n, sizeof(int32_t)) &&
                   cover((void **) &s->flags, &s->rows, ws->m, sizeof(uint8_t)) &&
                   cover((void **) &s->g_flags, &s->g_rows, ws->G.rows,
                         sizeof(uint8_t))
               ? s
               : NULL;
}

/* Leaves the scratch zero. */
static void clean(Propagation *p)
{
    for (int64_t k = 0; k < p->n_cols; ++k) p->slot[p->cols[k].col] = 0;
    for (int64_t k = 0; k < p->queued->count; ++k)
    {
        const int32_t row = p->queued->data[k];
        *(row >= 0 ? &p->flags[row] : &p->g_flags[-1 - row]) = 0;
    }
    p->queued->count = 0;
}

/* The first of the n rows of `rows` that is promising, of A or (`affine`) of G; n
 * if none is. */
static int64_t first_promising(const SpWorkspace *ws, bool affine,
                               const int32_t *rows, int64_t n)
{
    int64_t k = 0;
    if (affine)
        while (k < n && !affine_promising(ws, rows[k])) ++k;
    else
        while (k < n && !(sp_ws_row_live(ws, rows[k]) && promising(ws, rows[k])))
            ++k;
    return k;
}

typedef struct
{
    const Propagation *p;
    const int32_t *rows;
} QueueRun;

/* The promising rows of a range of the candidates, in order, each marked queued:
 * the candidates are distinct rows, which queue() would push each once, the
 * scratch being zero. */
static void queue_part(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) worker;
    const QueueRun *run = context;
    const Propagation *p = run->p;
    WavePart *w = &p->waves->parts[part];
    w->queued.count = 0;
    w->failed = false;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t i = run->rows[k];
        if (!sp_ws_row_live(p->ws, i) || !promising(p->ws, i)) continue;
        if (sp_int_push(&w->queued, i) != SP_OK)
        {
            w->failed = true;
            return;
        }
        p->flags[i] |= SP_QUEUED;
    }
}

static void queue_copy(void *context, int32_t part, int32_t worker)
{
    (void) worker;
    const QueueRun *run = context;
    const SpIntVec *rows = &run->p->waves->parts[part].queued;
    memcpy(run->p->queued->data + run->p->waves->at[part], rows->data,
           (size_t) rows->count * sizeof(int32_t));
}

/* Queues the promising rows among `count` candidate rows of A, distinct, as the
 * serial loop of find() would, on the pool when they are many: the parts' rows put
 * together in their order. False when that cannot be done, the scratch as it was. */
static bool queue_on(Propagation *p, const int32_t *rows, int64_t count)
{
    if (!p->pool || p->queued->count > 0) return false;
    SpRanges *ranges = &p->waves->ranges;
    sp_pool_ranges(p->pool, ranges, count, NULL, NULL, 0);
    if (ranges->parts < 2 || !waves_for(p->waves, ranges->parts, 1)) return false;
    QueueRun run = {p, rows};
    sp_pool_for(p->pool, ranges, queue_part, &run);
    bool failed = false;
    int64_t *at = p->waves->at;
    for (int32_t k = 0; k < ranges->parts; ++k)
    {
        failed = failed || p->waves->parts[k].failed;
        at[k] = p->waves->parts[k].queued.count;
    }
    const int64_t total = sp_pool_offsets(at, ranges->parts);
    if (failed || sp_int_reserve(p->queued, total) != SP_OK)
    {
        for (int32_t k = 0; k < ranges->parts; ++k)
        {
            const SpIntVec *q = &p->waves->parts[k].queued;
            for (int64_t t = 0; t < q->count; ++t) p->flags[q->data[t]] = 0;
        }
        return false;
    }
    sp_pool_run(p->pool, ranges->parts, queue_copy, &run);
    p->queued->count = total;
    return true;
}

/* A call queues the promising candidates, the rows of G of the cones handed whole
 * after those of the candidates; without one it proposes nothing and takes no
 * scratch, which a call leaves zero. */
static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    const bool affine = ws->G.rows > 0 && ws->live_g_rows > 0;
    SpIntVec whole = {0};
    if (affine && ctx->n_cones > 0 && rows_of_cones(ctx, &whole) != SP_OK)
    {
        sp_int_free(&whole);
        ctx->plans->failed = true;
        return;
    }
    const int64_t n_affine = affine ? ctx->n_affine_rows : 0;
    const int64_t from_rows = first_promising(ws, false, ctx->rows, ctx->n_rows),
                  from_affine =
                      first_promising(ws, true, ctx->affine_rows, n_affine),
                  from_whole = first_promising(ws, true, whole.data, whole.count);
    if (from_rows == ctx->n_rows && from_affine == n_affine &&
        from_whole == whole.count)
    {
        sp_int_free(&whole);
        return;
    }
    SpRuleState *own = NULL; /* the scratch of this call, when none is kept */
    State *s = state_of(ws, ctx->state ? ctx->state : &own);
    if (!s)
    {
        if (own) own->release(own);
        sp_int_free(&whole);
        ctx->plans->failed = true;
        return;
    }
    Propagation p = {0};
    p.ws = ws;
    p.nm = &ws->nm;
    p.plans = ctx->plans;
    p.expose = ctx->options->expose_new_bounds != 0.0;
    p.visits = (int32_t) ctx->options->propagation_visits;
    p.conic = ws->support != NULL;
    p.pool = p.conic ? NULL : ws->pool;
    p.waves = &s->waves;
    p.affine = affine;
    p.slot = s->slot;
    p.flags = s->flags;
    p.g_flags = s->g_flags;
    p.queued = &s->queued;
    if (!queue_on(&p, ctx->rows + from_rows, ctx->n_rows - from_rows))
        for (int64_t k = from_rows; k < ctx->n_rows && !p.failed; ++k)
            if (sp_ws_row_live(ws, ctx->rows[k]) && promising(ws, ctx->rows[k]))
                queue(&p, ctx->rows[k]);
    for (int64_t k = from_affine; k < n_affine && !p.failed; ++k)
        if (affine_promising(ws, ctx->affine_rows[k]))
            queue(&p, -1 - ctx->affine_rows[k]);
    for (int64_t k = from_whole; k < whole.count && !p.failed; ++k)
        if (affine_promising(ws, whole.data[k])) queue(&p, -1 - whole.data[k]);
    sp_int_free(&whole);
    run_waves(&p);
    if (p.proved && !p.failed)
        sp_plan_infeasible_row(ctx->plans, proof_of(p.infeasible));
    if (p.failed) ctx->plans->failed = true;
    clean(&p);
    if (own) own->release(own);
    free(p.cols);
    free(p.found);
    sp_dbl_free(&p.lo);
    sp_dbl_free(&p.hi);
}

const SpRule sp_rule_propagation = {
    "propagation", SP_MEDIUM,
    SP_CHANGE(SP_ROW_ACTIVITY) | SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_COEFS) |
        SP_CHANGE(SP_AFFINE_ACTIVITY) | SP_CHANGE(SP_AFFINE_COEFS),
    enabled, find};
