/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The bodies of the batch stage: what its passes do at a line or an entry of the
 * flat problem (flat.h), in the common part of C11 and C++. The engine goes through
 * the lines, and makes its loops of the lists at the end of this file (engine.h).
 *
 * A body reads everything of the other sort of line and writes its own line alone,
 * so that no result depends on the order of the work. The one exception cannot race:
 * a row that gives up a column writes that column, which lies in no other row.
 *
 * A sweep folds the entries of a line into a part and makes something of it, in five
 * bodies: which lines it wants; a part at its start; an entry added to a part; a
 * part joined to the one before it; and the end of the line. The entries of a line
 * are added in pieces of SP_PIECE in their order, the pieces joined in their order
 * in groups of SP_PIECE, those groups again, and so on, on every machine and with
 * any number of threads: a part's sums associate in one way. */

#ifndef SP_BODIES_H
#define SP_BODIES_H

#include "flat.h"
#include "primitives/items.h"

/* Entries of a piece, and pieces of a group: part of the definition of the sums, not
 * a parameter. */
#define SP_PIECE 32

SP_HD static inline void sp_tally_least(SpTally *t, int32_t line)
{
    if (line < t->least) t->least = line;
}

/* ---- Opening ------------------------------------------------------------ */

SP_HD static inline void open_rows_at(const SpFlat *f, int64_t i)
{
    SpFlatRow *r = &f->rows[i];
    r->side.lo = f->row_lo[i];
    r->side.hi = f->row_hi[i];
    r->len = r->offers = 0;
}

SP_HD static inline void open_cols_at(const SpFlat *f, int64_t j)
{
    SpFlatCol *c = &f->cols[j];
    c->x.lo = f->col_lo[j];
    c->x.hi = f->col_hi[j];
    c->cost = f->cost[j];
    c->len = (int32_t) (f->AT.start[j + 1] - f->AT.start[j]);
    c->mark = 0;
}

/* ---- rows --------------------------------------------------------------- */

/* The sides of a row without what the columns that the last pass fixed take from
 * them, and its activities over the others: what it is still needed for. */
typedef struct
{
    SpAcc least, greatest, gone;
    double largest;
    int32_t least_inf, greatest_inf, len, offers;
} rows_Part;

SP_HD static inline bool rows_wants(const SpFlat *f, int32_t i)
{
    return f->rows[i].len >= 0;
}

SP_HD static inline void rows_start(const SpFlat *f, int32_t i, rows_Part *p)
{
    (void) f;
    (void) i;
    p->least = p->greatest = p->gone = sp_acc(0.0);
    p->largest = 0.0;
    p->least_inf = p->greatest_inf = p->len = p->offers = 0;
}

SP_HD static inline void rows_add(const SpFlat *f, int32_t i, int64_t k,
                                  rows_Part *p)
{
    (void) i;
    const double a = f->A.val[k];
    const SpFlatCol *c = &f->cols[f->A.cross[k]];
    if (c->len < 0)
    {
        if (c->len == 1 - f->pass) sp_acc_axpy(&p->gone, a, c->x.lo);
        return;
    }
    const double low = a > 0.0 ? c->x.lo : c->x.hi;
    const double high = a > 0.0 ? c->x.hi : c->x.lo;
    if (sp_huge(low, &f->nm))
        ++p->least_inf;
    else
        sp_acc_axpy(&p->least, a, low);
    if (sp_huge(high, &f->nm))
        ++p->greatest_inf;
    else
        sp_acc_axpy(&p->greatest, a, high);
    p->largest = sp_max(p->largest, fabs(a));
    ++p->len;
    p->offers += c->len == 1;
}

SP_HD static inline void rows_join(const SpFlat *f, rows_Part *p, const rows_Part *q)
{
    (void) f;
    sp_acc_join(&p->least, &q->least);
    sp_acc_join(&p->greatest, &q->greatest);
    sp_acc_join(&p->gone, &q->gone);
    p->largest = sp_max(p->largest, q->largest);
    p->least_inf += q->least_inf;
    p->greatest_inf += q->greatest_inf;
    p->len += q->len;
    p->offers += q->offers;
}

/* Every row is judged on the bounds as the last pass over the columns left them, and
 * no row that goes changes a bound: they could go one after the other, in any order.
 * Of a row of one entry, that activity is its column's, whose bound the row has
 * given it in the last pass (cols): what is left of it is redundant. */
SP_HD static inline void rows_end(const SpFlat *f, int32_t i, const rows_Part *p,
                                  SpTally *t)
{
    SpFlatRow *r = &f->rows[i];
    const bool equation = r->side.lo == r->side.hi;
    const double gone = sp_acc_value(&p->gone, &f->nm);
    if (gone != 0.0)
    {
        if (sp_finite(r->side.lo))
            r->side.lo = sp_combine(r->side.lo, -1.0, gone, &f->nm);
        if (equation)
            r->side.hi = r->side.lo;
        else if (sp_finite(r->side.hi))
            r->side.hi = sp_combine(r->side.hi, -1.0, gone, &f->nm);
    }
    r->least = p->least.sum + p->least.compensation;
    r->greatest = p->greatest.sum + p->greatest.compensation;
    r->least_terms = p->least.magnitude;
    r->greatest_terms = p->greatest.magnitude;
    r->least_inf = p->least_inf;
    r->greatest_inf = p->greatest_inf;
    r->len = p->len;
    r->offers = p->offers;
    const int rule = p->len == 0   ? SP_BATCH_EMPTY_ROWS
                     : p->len == 1 ? SP_BATCH_SINGLETON_ROWS
                                   : SP_BATCH_REDUNDANT_ROWS;
    if (sp_batch_applies(f, rule))
        switch (sp_judge_row(p->least_inf > 0 ? -SP_INF : r->least,
                             p->greatest_inf > 0 ? SP_INF : r->greatest, r->side.lo,
                             r->side.hi, equation, &f->nm))
        {
            case SP_ROW_NEEDED:
                break;
            case SP_ROW_REDUNDANT:
                r->len = -f->pass;
                ++t->sum[rule];
                return;
            case SP_ROW_LOWER_IMPLIED:
                r->side.lo = -SP_INF;
                ++t->sum[rule];
                break;
            case SP_ROW_UPPER_IMPLIED:
                r->side.hi = SP_INF;
                ++t->sum[rule];
                break;
            case SP_ROW_IMPOSSIBLE:
                sp_tally_least(t, i);
                break;
        }
    ++t->sum[SP_SUM_ROWS];
    t->sum[SP_SUM_ENTRIES] += p->len;
    if (p->offers == 0 || p->len < 2) return;
    f->offers[i].largest = p->largest;
    ++t->sum[SP_SUM_OFFERS];
}

/* ---- offers ------------------------------------------------------------- */

/* The columns of a row that lie in no other: the row, solved for one of them, gives
 * it up, and the objective with it. */

/* Whether the column of entry k of row i, which lies in no other, is a sizable part
 * of the row, or free: a pivot that is neither is left to the workspace stage, which
 * weighs it against the objective, or keeps an equation for a better one. */
SP_HD static inline bool sp_sizable(const SpFlat *f, int32_t i, int64_t k)
{
    const SpInterval x = f->cols[f->A.cross[k]].x;
    return fabs(f->A.val[k]) >= f->nm.pivot * f->offers[i].largest ||
           (!sp_finite(x.lo) && !sp_finite(x.hi));
}

/* What row i would become without the column of its entry k: false if it may not
 * give that one up. The column of an equation may always go; that of an inequality
 * when its cost brings the row to a side (sp_met_side). */
SP_HD static inline bool sp_row_without(const SpFlat *f, int32_t i, int64_t k,
                                        double *rhs, SpRemainder *left)
{
    const SpFlatRow *r = &f->rows[i];
    const SpFlatCol *c = &f->cols[f->A.cross[k]];
    const double a = f->A.val[k];
    if (c->len != 1 || !sp_sizable(f, i, k)) return false;
    SpInterval x = c->x;
    /* the activity of the other columns of the row */
    const double low = a > 0.0 ? x.lo : x.hi, high = a > 0.0 ? x.hi : x.lo;
    const bool low_inf = sp_huge(low, &f->nm), high_inf = sp_huge(high, &f->nm);
    const double least = r->least_inf - low_inf > 0 ? -SP_INF
                         : low_inf                  ? r->least
                                                    : r->least - a * low;
    const double greatest = r->greatest_inf - high_inf > 0 ? SP_INF
                            : high_inf                     ? r->greatest
                                                           : r->greatest - a * high;
    *rhs = r->side.lo;
    if (r->side.lo != r->side.hi)
    {
        const SpMetSide met =
            sp_met_side(a, c->cost, x, r->side, least, greatest, &f->nm);
        if (!met.found) return false;
        *rhs = met.side == SP_LOWER ? r->side.lo : r->side.hi;
        if (met.lower_free) x.lo = -SP_INF;
        if (met.upper_free) x.hi = SP_INF;
    }
    *left = sp_remainder(a, *rhs, x, least, greatest, &f->nm);
    return true;
}

typedef struct
{
    SpOffer best;
    int64_t at;    /* its entry, -1 without one */
    int32_t small; /* columns whose entry is too small */
} offers_Part;

SP_HD static inline bool offers_wants(const SpFlat *f, int32_t i)
{
    const SpFlatRow *r = &f->rows[i];
    return r->offers > 0 && r->len >= 2 &&
           sp_batch_applies(f, r->side.lo == r->side.hi
                                   ? SP_BATCH_SINGLETON_COLUMNS
                                   : SP_BATCH_SINGLETON_INEQUALITIES);
}

SP_HD static inline void offers_start(const SpFlat *f, int32_t i, offers_Part *p)
{
    (void) f;
    (void) i;
    p->best.left = p->best.quadratic = 0;
    p->best.pivot = 0.0;
    p->best.col = -1;
    p->at = -1;
    p->small = 0;
}

SP_HD static inline void offers_join(const SpFlat *f, offers_Part *p,
                                     const offers_Part *q)
{
    (void) f;
    p->small += q->small;
    if (q->at < 0 || (p->at >= 0 && !sp_offer_before(&q->best, &p->best))) return;
    p->best = q->best;
    p->at = q->at;
}

SP_HD static inline void offers_add(const SpFlat *f, int32_t i, int64_t k,
                                    offers_Part *p)
{
    double rhs;
    SpRemainder left;
    p->small += f->cols[f->A.cross[k]].len == 1 && !sp_sizable(f, i, k);
    if (!sp_row_without(f, i, k, &rhs, &left)) return;
    offers_Part one;
    one.small = 0;
    one.best.left = sp_sides_left(&left);
    one.best.quadratic = 0;
    one.best.pivot = fabs(f->A.val[k]);
    one.best.col = f->A.cross[k];
    one.at = k;
    offers_join(f, p, &one);
}

/* Each row gives up one column, which lies in it alone: the steps of a pass touch
 * rows and columns of their own. What is left of a row whose sides its other columns
 * both imply goes at once. */
SP_HD static inline void offers_end(const SpFlat *f, int32_t i, const offers_Part *p,
                                    SpTally *t)
{
    double rhs;
    SpRemainder left;
    SpFlatRow *r = &f->rows[i];
    if (r->side.lo != r->side.hi) t->sum[SP_SUM_SMALL_PIVOTS] += p->small;
    if (p->at < 0 || !sp_row_without(f, i, p->at, &rhs, &left)) return;
    SpFlatCol *c = &f->cols[f->A.cross[p->at]];
    SpFlatOffer *o = &f->offers[i];
    const double a = f->A.val[p->at];
    ++t->sum[r->side.lo == r->side.hi ? SP_BATCH_SINGLETON_COLUMNS
                                      : SP_BATCH_SINGLETON_INEQUALITIES];
    ++t->sum[SP_SUM_GIVEN];
    --t->sum[SP_SUM_ENTRIES];
    o->at = p->at;
    o->rhs = rhs;
    o->price = c->cost / a;
    c->x.lo = c->x.hi = rhs / a;
    c->len = -f->pass;
    r->offers = -1;
    r->side.lo = left.lower_implied ? -SP_INF : left.side.lo;
    r->side.hi = left.upper_implied ? SP_INF : left.side.hi;
    --r->len;
    if (!left.lower_implied || !left.upper_implied) return;
    t->sum[SP_SUM_ENTRIES] -= r->len;
    --t->sum[SP_SUM_ROWS];
    r->len = -f->pass;
}

/* Whether a row gave up a column in pass `pass`. */
SP_HD static inline bool sp_row_gave(const SpFlatRow *r, int32_t pass)
{
    return r->offers < 0 && (r->len >= 0 || r->len == -pass);
}

/* ---- cols --------------------------------------------------------------- */

/* The cost of a column with the prices of the rows that gave one up, its locks, and
 * the tightest bounds its rows imply, each with the lowest entry that does. */
typedef struct
{
    SpAcc cost;
    SpInterval x, best; /* its bounds, and with those implied */
    int64_t lower, upper;
    int32_t len, up, down;
} cols_Part;

SP_HD static inline bool cols_wants(const SpFlat *f, int32_t j)
{
    return f->cols[j].len >= 0;
}

SP_HD static inline void cols_start(const SpFlat *f, int32_t j, cols_Part *p)
{
    p->cost = sp_acc(0.0);
    p->x = p->best = f->cols[j].x;
    p->lower = p->upper = -1;
    p->len = p->up = p->down = 0;
}

/* Keeps `value`, which entry k implies, when it is tighter than the best so far. */
SP_HD static inline void cols_keep(cols_Part *p, SpSide side, double value,
                                   int64_t k)
{
    if (side == SP_UPPER ? !(value < p->best.hi) : !(value > p->best.lo)) return;
    *(side == SP_UPPER ? &p->best.hi : &p->best.lo) = value;
    *(side == SP_UPPER ? &p->upper : &p->lower) = k;
}

/* What the upper side of row r, or its lower one, says about the column of entry k,
 * with coefficient a in it. A row of one entry is a bound, of which any gain counts;
 * a longer one is judged as propagation judges it. */
SP_HD static inline void cols_side(const SpFlat *f, const SpFlatRow *r, bool upper,
                                   int64_t k, double a, cols_Part *p)
{
    const double limit = upper ? r->side.hi : r->side.lo;
    if (!sp_finite(limit)) return;
    const SpSide side = sp_capped_bound(a, upper);
    ++*(side == SP_UPPER ? &p->up : &p->down);
    if (r->offers < 0) return;
    if (r->len == 1)
    {
        double value = limit / a;
        if (sp_batch_applies(f, SP_BATCH_SINGLETON_ROWS) &&
            sp_bound_or_other(p->x, side, &value, &f->nm))
            cols_keep(p, side, value, k);
        return;
    }
    if (!sp_batch_applies(f, SP_BATCH_PROPAGATION)) return;
    const double own = side == SP_UPPER ? p->x.lo : p->x.hi;
    const bool inf = sp_huge(own, &f->nm);
    if ((upper ? r->least_inf : r->greatest_inf) != inf) return;
    const double used = inf ? 0.0 : own;
    const double value =
        sp_implied_value(a, limit, upper ? r->least : r->greatest, used);
    /* most imply nothing tighter: they are left before they are judged */
    if (side == SP_UPPER ? !(value < p->best.hi) : !(value > p->best.lo)) return;
    const double terms = fabs(limit) + (upper ? r->least_terms : r->greatest_terms);
    switch (
        sp_judge_bound(p->x, side, value, used, terms, a, f->expose != 0, &f->nm))
    {
        case SP_BOUND_IDLE:
            return;
        case SP_BOUND_TIGHTER:
            cols_keep(p, side, value, k);
            return;
        case SP_BOUND_CLOSES:
            cols_keep(p, side, side == SP_UPPER ? p->x.lo : p->x.hi, k);
            return;
    }
}

SP_HD static inline void cols_add(const SpFlat *f, int32_t j, int64_t k,
                                  cols_Part *p)
{
    (void) j;
    const double a = f->AT.val[k];
    const int32_t i = f->AT.cross[k];
    const SpFlatRow *r = &f->rows[i];
    if (sp_row_gave(r, f->pass - 1)) sp_acc_axpy(&p->cost, -f->offers[i].price, a);
    if (r->len <= 0) return;
    ++p->len;
    cols_side(f, r, true, k, a, p);
    cols_side(f, r, false, k, a, p);
}

SP_HD static inline void cols_join(const SpFlat *f, cols_Part *p, const cols_Part *q)
{
    (void) f;
    sp_acc_join(&p->cost, &q->cost);
    if (q->upper >= 0) cols_keep(p, SP_UPPER, q->best.hi, q->upper);
    if (q->lower >= 0) cols_keep(p, SP_LOWER, q->best.lo, q->lower);
    p->len += q->len;
    p->up += q->up;
    p->down += q->down;
}

/* Where a column goes: the rule that fixes it, and its value; -1 if it stays, and
 * *unbounded when the objective falls without limit along it. A column that may move
 * to infinity at no cost, its rows with it, stays: the workspace stage takes it. */
SP_HD static inline int sp_col_fixed(const SpFlat *f, double cost, SpInterval x,
                                     const cols_Part *p, double *value,
                                     bool *unbounded)
{
    *unbounded = false;
    if (sp_closed(x.lo, x.hi, &f->nm) && sp_batch_applies(f, SP_BATCH_FIXED_COLUMNS))
    {
        *value = x.lo;
        return SP_BATCH_FIXED_COLUMNS;
    }
    if (p->len == 0)
    {
        if (!sp_batch_applies(f, SP_BATCH_EMPTY_COLUMNS)) return -1;
        *value = sp_empty_value(cost, x.lo, x.hi);
        *unbounded = !sp_finite(*value);
        return *unbounded ? -1 : SP_BATCH_EMPTY_COLUMNS;
    }
    if (!sp_batch_applies(f, SP_BATCH_DUAL_FIXING)) return -1;
    const SpMove move = sp_dual_move(cost, p->up, p->down);
    if (move == SP_STAYS) return -1;
    *value = move == SP_GOES_DOWN ? x.lo : x.hi;
    *unbounded = !sp_finite(*value) && cost != 0.0;
    return sp_huge(*value, &f->nm) ? -1 : SP_BATCH_DUAL_FIXING;
}

/* The bounds first, then the value. Each bound is proved from those the other
 * columns had before the pass, and stays implied as they only get tighter: the
 * bounds of a pass hold in any order, but that of one column the lower goes first,
 * and the upper is judged against it. And a column that is closed, or that no row
 * stops, stays so when others are fixed, which moves sides and adds no lock. */
SP_HD static inline void cols_end(const SpFlat *f, int32_t j, const cols_Part *p,
                                  SpTally *t)
{
    SpFlatCol *c = &f->cols[j];
    SpFlatProof proof;
    proof.before = c->x;
    proof.lower = p->lower;
    proof.upper = p->upper;
    SpInterval x = p->best;
    SpInterval raised = x;
    raised.hi = c->x.hi;
    if (!sp_bound_or_other(raised, SP_UPPER, &x.hi, &f->nm))
    {
        x.hi = c->x.hi;
        proof.upper = -1;
    }
    SpAcc cost = sp_acc(c->cost);
    sp_acc_join(&cost, &p->cost);
    c->cost = sp_acc_value(&cost, &f->nm);
    double value = 0.0;
    bool unbounded;
    const int rule = sp_col_fixed(f, c->cost, x, p, &value, &unbounded);
    if (unbounded) sp_tally_least(t, j);
    t->sum[SP_SUM_TO_INFINITY] += p->len > 0 && rule < 0 && !unbounded &&
                                  sp_dual_move(c->cost, p->up, p->down) != SP_STAYS;
    /* no row implies the bound that a column goes to which none stops, and nothing
     * asks for the other one's proof once it is there */
    if (rule == SP_BATCH_DUAL_FIXING) proof.lower = proof.upper = -1;
    c->mark &= SP_TIGHTER_EVER;
    if (proof.lower >= 0 || proof.upper >= 0)
    {
        const int64_t entries[2] = {proof.lower, proof.upper};
        for (int side = SP_LOWER; side <= SP_UPPER; ++side)
        {
            if (entries[side] < 0) continue;
            const SpFlatRow *r = &f->rows[f->AT.cross[entries[side]]];
            ++t->sum[r->len == 1 ? SP_BATCH_SINGLETON_ROWS : SP_BATCH_PROPAGATION];
            ++t->sum[SP_SUM_BOUNDS];
            c->mark |= SP_TIGHTER_EVER |
                       (side == SP_UPPER ? SP_TIGHTER_UPPER : SP_TIGHTER_LOWER);
        }
        f->proofs[j] = proof;
    }
    if (rule < 0)
    {
        t->sum[SP_SUM_ALONE] += p->len == 1 && c->len != 1;
        ++t->sum[SP_SUM_COLS];
        c->x = x;
        c->len = p->len;
        return;
    }
    c->x.lo = c->x.hi = value;
    c->len = -f->pass;
    ++t->sum[rule];
    ++t->sum[SP_SUM_FIXED];
    t->sum[SP_SUM_ENTRIES] -= p->len;
}

/* ---- total -------------------------------------------------------------- */

/* What the columns that went add to c0: each its cost times its value, that of a
 * column given up being the one it has in its row where the others are zero. Over
 * one line of all columns (SpFlat.every). */
typedef struct
{
    SpAcc sum;
} total_Part;

SP_HD static inline bool total_wants(const SpFlat *f, int32_t line)
{
    (void) f;
    (void) line;
    return true;
}

SP_HD static inline void total_start(const SpFlat *f, int32_t line, total_Part *p)
{
    (void) f;
    (void) line;
    p->sum = sp_acc(0.0);
}

SP_HD static inline void total_add(const SpFlat *f, int32_t line, int64_t k,
                                   total_Part *p)
{
    (void) line;
    const SpFlatCol *c = &f->cols[k];
    if (c->len < 0) sp_acc_axpy(&p->sum, c->cost, c->x.lo);
}

SP_HD static inline void total_join(const SpFlat *f, total_Part *p,
                                    const total_Part *q)
{
    (void) f;
    sp_acc_join(&p->sum, &q->sum);
}

SP_HD static inline void total_end(const SpFlat *f, int32_t line,
                                   const total_Part *p, SpTally *t)
{
    (void) line;
    (void) t;
    *f->c0 = sp_acc_value(&p->sum, &f->nm);
}

/* ---- Records ------------------------------------------------------------ */

/* What a pass did, as the items of a record of many steps (items.h), in the order of
 * their lines. */

SP_HD static inline void sp_put_entry(const SpFlat *f, int64_t at, int32_t idx,
                                      double val)
{
    f->idx[at] = idx;
    f->val[at] = val;
}

/* The columns given up. */
SP_HD static inline int given_count(const SpFlat *f, int32_t i)
{
    return sp_row_gave(&f->rows[i], f->pass);
}

SP_HD static inline void given_write(const SpFlat *f, int32_t i, int64_t place)
{
    if (!given_count(f, i)) return;
    const SpFlatOffer *o = &f->offers[i];
    const int32_t j = f->A.cross[o->at];
    const int64_t at = place * SP_SUBSTITUTE_ITEM;
    sp_put_entry(f, at, j, f->A.val[o->at]);
    sp_put_entry(f, at + 1, i, o->rhs);
    sp_put_entry(f, at + 2, 0, f->cols[j].cost);
}

/* The bounds tightened. */
SP_HD static inline int bounds_count(const SpFlat *f, int32_t j)
{
    const SpFlatCol *c = &f->cols[j];
    if (c->len < 0 && c->len != -f->pass) return 0;
    return ((c->mark & SP_TIGHTER_LOWER) != 0) + ((c->mark & SP_TIGHTER_UPPER) != 0);
}

SP_HD static inline void bounds_write(const SpFlat *f, int32_t j, int64_t place)
{
    if (!bounds_count(f, j)) return;
    const SpFlatCol *c = &f->cols[j];
    const SpFlatProof *proof = &f->proofs[j];
    for (int side = SP_LOWER; side <= SP_UPPER; ++side)
    {
        const bool upper = side == SP_UPPER;
        if (!(c->mark & (upper ? SP_TIGHTER_UPPER : SP_TIGHTER_LOWER))) continue;
        const int64_t k = upper ? proof->upper : proof->lower;
        const int64_t at = place++ * SP_BOUND_ITEM;
        sp_put_entry(f, at, j, upper ? c->x.hi : c->x.lo);
        sp_put_entry(f, at + 1, side, upper ? proof->before.hi : proof->before.lo);
        sp_put_entry(f, at + 2, f->AT.cross[k], f->AT.val[k]);
    }
}

/* The columns fixed; the multiplier of one is asked for when a bound of it was
 * tightened before. */
SP_HD static inline int fixings_count(const SpFlat *f, int32_t j)
{
    return f->cols[j].len == -f->pass;
}

SP_HD static inline void fixings_write(const SpFlat *f, int32_t j, int64_t place)
{
    if (!fixings_count(f, j)) return;
    const SpFlatCol *c = &f->cols[j];
    sp_put_entry(f, place * SP_FIX_ITEM, j, c->x.lo);
    sp_put_entry(f, place * SP_FIX_ITEM + 1, c->mark != 0, c->cost);
}

/* ---- What is left ------------------------------------------------------- */

SP_HD static inline int left_rows_count(const SpFlat *f, int32_t i)
{
    return f->rows[i].len >= 0;
}

SP_HD static inline void left_rows_write(const SpFlat *f, int32_t i, int64_t place)
{
    if (!left_rows_count(f, i)) return;
    f->row_of[place] = i;
    f->row_lo_left[place] = f->rows[i].side.lo;
    f->row_hi_left[place] = f->rows[i].side.hi;
}

SP_HD static inline int left_cols_count(const SpFlat *f, int32_t j)
{
    return f->cols[j].len >= 0;
}

SP_HD static inline void left_cols_write(const SpFlat *f, int32_t j, int64_t place)
{
    const bool left = left_cols_count(f, j) != 0;
    f->name[j] = left ? (int32_t) place : -1;
    if (!left) return;
    f->col_of[place] = j;
    f->col_lo_left[place] = f->cols[j].x.lo;
    f->col_hi_left[place] = f->cols[j].x.hi;
    f->cost_left[place] = f->cols[j].cost;
}

SP_HD static inline bool left_entries_wants(const SpFlat *f, int32_t i)
{
    return f->rows[i].len >= 0;
}

SP_HD static inline bool left_entries_keeps(const SpFlat *f, int64_t k)
{
    return f->name[f->A.cross[k]] >= 0;
}

SP_HD static inline void left_entries_move(const SpFlat *f, int64_t k, int64_t place)
{
    f->cross_left[place] = f->name[f->A.cross[k]];
    f->val_left[place] = f->A.val[k];
}

/* ---- The lists ---------------------------------------------------------- */

/* Every pass, once, by its kind: bodies at each of so many lines (NAME_at); sweeps
 * (NAME_Part and NAME_wants, _start, _add, _join, _end); lists of the items of
 * lines, which NAME_count counts and NAME_write writes from their first place on,
 * called for every line; and packings of the entries of lines, those that NAME_keeps
 * of the lines that NAME_wants, each of which NAME_move takes to its place. */
#define SP_EACHES(X) X(open_rows) X(open_cols)
#define SP_SWEEPS(X) X(rows) X(offers) X(cols) X(total)
#define SP_LISTS(X) X(given) X(bounds) X(fixings) X(left_rows) X(left_cols)
#define SP_PACKINGS(X) X(left_entries)

typedef enum
{
#define SP_NAMED(name) SP_EACH_##name,
    SP_EACHES(SP_NAMED)
#undef SP_NAMED
} SpEach;

typedef enum
{
#define SP_NAMED(name) SP_SWEEP_##name,
    SP_SWEEPS(SP_NAMED)
#undef SP_NAMED
} SpSweep;

typedef enum
{
#define SP_NAMED(name) SP_LIST_##name,
    SP_LISTS(SP_NAMED)
#undef SP_NAMED
} SpList;

typedef enum
{
#define SP_NAMED(name) SP_PACK_##name,
    SP_PACKINGS(SP_NAMED)
#undef SP_NAMED
} SpPacking;

#endif
