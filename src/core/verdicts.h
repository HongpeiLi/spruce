/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Verdicts: what the numbers of one line decide.
 *
 * The mathematics of the rules on linear rows and columns, as far as it concerns one
 * row, one column or one entry of them: numbers in, a decision out, made in one way
 * wherever a line is looked at. Nothing here reads a workspace or an array. The
 * caller brings the numbers, of an activity, of an extent with its slices
 * (support.h) or of a sum of its own, and knows which columns may take part
 * (tags.h). A primitive that checks what a rule decided keeps a condition of its
 * own. The functions compile for a host and for a device (numerics.h). */

#ifndef SP_VERDICTS_H
#define SP_VERDICTS_H

#include "numerics.h"

typedef enum
{
    SP_LOWER = 0,
    SP_UPPER = 1
} SpSide;

/* What lies between two ends, either of which may be infinite. */
typedef struct
{
    double lo, hi;
} SpInterval;

/* ---- Columns ------------------------------------------------------------ */

/* Whether the cost of a linear column lets it move towards `side`: the objective
 * does not rise on the way. */
SP_HD static inline bool sp_cost_allows(double cost, SpSide side)
{
    return side == SP_LOWER ? cost >= 0.0 : cost <= 0.0;
}

typedef enum
{
    SP_STAYS = 0,
    SP_GOES_DOWN,
    SP_GOES_UP
} SpMove;

/* Where a linear column goes that no row stops on a way its cost allows, `up` and
 * `down` counting the rows that stop it each way: some optimum has it at that end of
 * its bounds. A cost of zero allows both ways, and the lower end comes first. */
SP_HD static inline SpMove sp_dual_move(double cost, int32_t up, int32_t down)
{
    if (down == 0 && sp_cost_allows(cost, SP_LOWER)) return SP_GOES_DOWN;
    if (up == 0 && sp_cost_allows(cost, SP_UPPER)) return SP_GOES_UP;
    return SP_STAYS;
}

/* The value of a linear column in no row: the bound its cost prefers; without a cost
 * a finite bound, the lower one first, or zero. Infinite when the objective falls
 * without limit along the column. */
SP_HD static inline double sp_empty_value(double cost, double lo, double hi)
{
    if (cost > 0.0) return lo;
    if (cost < 0.0) return hi;
    return sp_finite(lo) ? lo : sp_finite(hi) ? hi : 0.0;
}

/* ---- Rows --------------------------------------------------------------- */

typedef enum
{
    SP_ROW_NEEDED = 0,
    SP_ROW_REDUNDANT,     /* its activity lies within its sides */
    SP_ROW_LOWER_IMPLIED, /* an inequality whose activity implies this side alone */
    SP_ROW_UPPER_IMPLIED,
    SP_ROW_IMPOSSIBLE /* its activity cannot meet its sides */
} SpRowVerdict;

/* What the least and the greatest activity of a row, infinite without a limit, say
 * of its sides [lo, hi]; those of a row without entries are both zero. The sides of
 * an equation go together or stay: relaxing one would turn it into an inequality,
 * which most solvers give a slack, and when the activity implies one side, the row
 * forces its columns to their bounds, which their implied bounds show. */
SP_HD static inline SpRowVerdict sp_judge_row(double least, double greatest,
                                              double lo, double hi, bool equation,
                                              const SpNumerics *nm)
{
    if (sp_gt(least, hi, nm) || sp_lt(greatest, lo, nm)) return SP_ROW_IMPOSSIBLE;
    const bool lower = !sp_finite(lo) || sp_ge(least, lo, nm);
    const bool upper = !sp_finite(hi) || sp_le(greatest, hi, nm);
    if (lower && upper) return SP_ROW_REDUNDANT;
    if (equation) return SP_ROW_NEEDED;
    if (lower && sp_finite(lo)) return SP_ROW_LOWER_IMPLIED;
    if (upper && sp_finite(hi)) return SP_ROW_UPPER_IMPLIED;
    return SP_ROW_NEEDED;
}

/* ---- The bounds a row implies ------------------------------------------- */

/* The x whose multiple a x lies in `side`. */
SP_HD static inline SpInterval sp_divided(SpInterval side, double a)
{
    const double from_lo = side.lo / a, from_hi = side.hi / a;
    SpInterval x = {a > 0.0 ? from_lo : from_hi, a > 0.0 ? from_hi : from_lo};
    return x;
}

/* The bound of a column with coefficient a that the upper side of a row caps, or
 * with `upper` false its lower side. */
SP_HD static inline SpSide sp_capped_bound(double a, bool upper)
{
    return (a > 0.0) == upper ? SP_UPPER : SP_LOWER;
}

/* The bound of a column with coefficient a that a side of its row implies,
 * `activity` being the extreme activity that side reads and `used` the bound of the
 * column that went into it: the slack of the side extends that bound. When the
 * column is the one infinite contribution, the activity is that of the others, and
 * `used` zero. */
SP_HD static inline double sp_implied_value(double a, double side, double activity,
                                            double used)
{
    return used + (side - activity) / a;
}

typedef enum
{
    SP_BOUND_IDLE = 0, /* not worth taking */
    SP_BOUND_TIGHTER,  /* the bound becomes the implied value */
    SP_BOUND_CLOSES    /* the bound becomes the column's other bound */
} SpBoundVerdict;

/* What a bound that a row implies for a column, now in x, is worth: `value` on
 * `side`, computed by sp_implied_value from `used` and from terms whose magnitudes
 * sum to `terms`. Restrictions are exact: the bound closes the column at its other
 * bound only when the two coincide up to the residue of the computation, of
 * magnitude |used| + terms / |a| on the column's scale, never because they agree
 * within tolerance; a row that knows the column only to more than its tolerance (a
 * coefficient small against the rest of the row) bounds nothing. What is worth
 * taking is decided first: a value within the residue of the other bound is within
 * the column's tolerance of it, so a bound that neither gains enough nor comes that
 * close is left before its magnitude is computed.
 *
 * With `expose` false, a bound that is infinite, or too large to enter activities,
 * stays so unless the value closes the column; so does one that gains too little. A
 * value past the other bound comes from an activity that used that bound and meets
 * the side within the row's tolerance, if the caller checked the row: the data
 * contradict each other by no more than that. Within the column's tolerance it
 * closes at the other bound (the row relaxed by what it misses); beyond it, the
 * excess is the row's tolerance divided by a small coefficient, which says nothing
 * on the column's scale. */
SP_HD static inline SpBoundVerdict sp_judge_bound(SpInterval x, SpSide side,
                                                  double value, double used,
                                                  double terms, double a,
                                                  bool expose, const SpNumerics *nm)
{
    const double current = side == SP_UPPER ? x.hi : x.lo;
    const double other = side == SP_UPPER ? x.lo : x.hi;
    const bool touches = !sp_huge(other, nm) && sp_eq(value, other, nm);
    const bool crosses = side == SP_UPPER ? value < other : value > other;
    const bool improves = side == SP_UPPER ? sp_improves_upper(value, current, nm)
                                           : sp_improves_lower(value, current, nm);
    const bool exposes = !expose && sp_huge(current, nm);
    if ((crosses || exposes || !improves) && !touches) return SP_BOUND_IDLE;
    if (sp_huge(value, nm)) return SP_BOUND_IDLE;
    const double magnitude = fabs(used) + terms / fabs(a);
    if (sp_residue(magnitude, nm) > sp_tolerance(value, value, nm))
        return SP_BOUND_IDLE;
    if (touches && (crosses || sp_coincide(value, other, magnitude, nm)))
        return current != other ? SP_BOUND_CLOSES : SP_BOUND_IDLE;
    return exposes || !improves ? SP_BOUND_IDLE : SP_BOUND_TIGHTER;
}

/* What a bound of x on `side`, *value, becomes when it lies past the other bound:
 * that bound, if the two agree within the column's tolerance, the row that implies
 * it relaxed by what it misses. False further past, where a row that can be met says
 * nothing on the column's scale (sp_judge_bound). */
SP_HD static inline bool sp_bound_or_other(SpInterval x, SpSide side, double *value,
                                           const SpNumerics *nm)
{
    const double other = side == SP_UPPER ? x.lo : x.hi;
    if (side == SP_UPPER ? *value >= other : *value <= other) return true;
    if (!sp_eq(*value, other, nm)) return false;
    *value = other;
    return true;
}

/* ---- Columns of one row ------------------------------------------------- */

/* What the equation a x + s = b leaves for s over the x of an interval: that of
 * b - a x. */
SP_HD static inline SpInterval sp_left_over(double a, double b, SpInterval x)
{
    const double at_lower =
        sp_finite(x.lo) ? b - a * x.lo : (a > 0.0 ? SP_INF : -SP_INF);
    const double at_upper =
        sp_finite(x.hi) ? b - a * x.hi : (a > 0.0 ? -SP_INF : SP_INF);
    SpInterval s = {a > 0.0 ? at_upper : at_lower, a > 0.0 ? at_lower : at_upper};
    return s;
}

/* What is left of an equation once its column x, of no other row, is substituted
 * through it: the sides, and whether the activity of its other columns, in
 * [least, greatest], implies each of them; an infinite side counts as implied. */
typedef struct
{
    SpInterval side;
    bool lower_implied, upper_implied;
} SpRemainder;

SP_HD static inline SpRemainder sp_remainder(double a, double b, SpInterval x,
                                             double least, double greatest,
                                             const SpNumerics *nm)
{
    SpRemainder r;
    r.side = sp_left_over(a, b, x);
    r.lower_implied = !sp_finite(r.side.lo) || sp_ge(least, r.side.lo, nm);
    r.upper_implied = !sp_finite(r.side.hi) || sp_le(greatest, r.side.hi, nm);
    return r;
}

/* The place of a column of one row among those its equation could give up: fewer
 * sides left first, then a column outside the quadratic terms, then the larger
 * pivot, then the lower column. */
typedef struct
{
    int32_t left, quadratic;
    double pivot;
    int32_t col; /* -1: none */
} SpOffer;

SP_HD static inline int32_t sp_sides_left(const SpRemainder *r)
{
    return !r->lower_implied + !r->upper_implied;
}

SP_HD static inline bool sp_offer_before(const SpOffer *a, const SpOffer *b)
{
    if (a->left != b->left) return a->left < b->left;
    if (a->quadratic != b->quadratic) return a->quadratic < b->quadratic;
    if (a->pivot != b->pivot) return a->pivot > b->pivot;
    return a->col < b->col;
}

/* The side at which some optimum has an inequality because of its column x, of no
 * other row and linear: the cost pushes the row towards one side, which the row
 * meets before the bound of x that way, because the row implies that bound or the
 * bound is infinite; without a cost either side serves, the lower one first.
 * lower_free and upper_free: the bounds of x that the row implies, or that are
 * infinite. */
typedef struct
{
    bool found, lower_free, upper_free;
    SpSide side;
} SpMetSide;

SP_HD static inline SpMetSide sp_met_side(double a, double cost, SpInterval x,
                                          SpInterval side, double least,
                                          double greatest, const SpNumerics *nm)
{
    /* The bounds of x that the row implies, the activity of its other columns in
     * [least, greatest]: a x >= side.lo - greatest, a x <= side.hi - least. */
    double lower = -SP_INF, upper = SP_INF;
    if (sp_finite(side.lo) && sp_finite(greatest))
        *(a > 0.0 ? &lower : &upper) = (side.lo - greatest) / a;
    if (sp_finite(side.hi) && sp_finite(least))
        *(a > 0.0 ? &upper : &lower) = (side.hi - least) / a;
    SpMetSide met = {false, false, false, SP_LOWER};
    met.lower_free = !sp_finite(x.lo) || sp_ge(lower, x.lo, nm);
    met.upper_free = !sp_finite(x.hi) || sp_le(upper, x.hi, nm);
    /* a x falls towards the lower side as x falls (a > 0) or rises (a < 0); the row
     * meets that side first when the bound of x that way gives way. The cost pushes
     * a x down when cost / a > 0, up when cost / a < 0. */
    const bool falls =
        sp_finite(side.lo) && (a > 0.0 ? met.lower_free : met.upper_free);
    const bool rises =
        sp_finite(side.hi) && (a > 0.0 ? met.upper_free : met.lower_free);
    const int push = cost == 0.0 ? 0 : (cost > 0.0) == (a > 0.0) ? -1 : 1;
    met.found = (falls && push <= 0) || (rises && push >= 0);
    met.side = falls && push <= 0 ? SP_LOWER : SP_UPPER;
    return met;
}

#endif
