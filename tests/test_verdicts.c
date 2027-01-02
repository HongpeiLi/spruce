/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The decisions on the numbers of one line (core/verdicts.h), case by case: values
 * worked out by hand, both signs, infinite ends, ties, and values on either side of
 * a tolerance. Then, on random small rows, what the implied bounds and the sides
 * that a column meets mean: no point of the row lies beyond them. */

#include "core/verdicts.h"
#include "test.h"

#include <stdint.h>

static bool same(SpInterval a, double lo, double hi)
{
    return a.lo == lo && a.hi == hi;
}

static SpInterval between(double lo, double hi)
{
    const SpInterval x = {lo, hi};
    return x;
}

/* ---- Columns ------------------------------------------------------------ */

static int columns(void)
{
    /* the lower end first, a lock or the cost in the way */
    CHECK(sp_dual_move(1, 0, 0) == SP_GOES_DOWN &&
          sp_dual_move(1, 0, 2) == SP_STAYS);
    CHECK(sp_dual_move(-1, 0, 0) == SP_GOES_UP &&
          sp_dual_move(-1, 1, 0) == SP_STAYS);
    CHECK(sp_dual_move(0, 0, 0) == SP_GOES_DOWN &&
          sp_dual_move(0, 0, 1) == SP_GOES_UP);
    CHECK(sp_dual_move(0, 1, 1) == SP_STAYS);
    CHECK(sp_empty_value(2, -3, 4) == -3 && sp_empty_value(-2, -3, 4) == 4);
    CHECK(sp_empty_value(0, -3, 4) == -3 && sp_empty_value(0, -SP_INF, 4) == 4);
    CHECK(sp_empty_value(0, -SP_INF, SP_INF) == 0);
    CHECK(sp_empty_value(2, -SP_INF, 4) == -SP_INF);
    return 0;
}

/* ---- Rows --------------------------------------------------------------- */

static int rows(void)
{
    const SpNumerics nm = sp_numerics_default();
    const double in = 0.5 * nm.feasibility, out = 2 * nm.feasibility;
    static const double inf = SP_INF;
    const struct
    {
        double least, greatest, lo, hi;
        bool equation;
        SpRowVerdict verdict;
    } cases[] = {{1, 2, 0, 3, false, SP_ROW_REDUNDANT},
                 {1, 2, -inf, 3, false, SP_ROW_REDUNDANT},
                 {-1, 2, 0, 3, false, SP_ROW_UPPER_IMPLIED},
                 {1, 4, 0, 3, false, SP_ROW_LOWER_IMPLIED},
                 {1, 4, -inf, 3, false, SP_ROW_NEEDED},
                 {-1, 4, 0, 3, false, SP_ROW_NEEDED},
                 {-inf, inf, 0, 3, false, SP_ROW_NEEDED},
                 {-inf, inf, -inf, inf, false, SP_ROW_REDUNDANT},
                 {4, 5, 0, 3, false, SP_ROW_IMPOSSIBLE},
                 {-2, -1, 0, 3, false, SP_ROW_IMPOSSIBLE},
                 {1, 1, 1, 1, true, SP_ROW_REDUNDANT},
                 {1, 2, 1, 1, true, SP_ROW_NEEDED}, /* its sides go together */
                 {2, 3, 1, 1, true, SP_ROW_IMPOSSIBLE},
                 {1 - in, 1 + in, 1, 1, true, SP_ROW_REDUNDANT},
                 {1 - out, 1, 1, 1, true, SP_ROW_NEEDED},
                 {3 + in, 4, 0, 3, false, SP_ROW_LOWER_IMPLIED},
                 {3 + 4 * out, 4, 0, 3, false, SP_ROW_IMPOSSIBLE},
                 {0, 0, -1, 1, false, SP_ROW_REDUNDANT}, /* a row without entries */
                 {0, 0, 1, 2, false, SP_ROW_IMPOSSIBLE}};
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k)
        CHECK(sp_judge_row(cases[k].least, cases[k].greatest, cases[k].lo,
                           cases[k].hi, cases[k].equation, &nm) == cases[k].verdict);
    return 0;
}

/* ---- Implied bounds ----------------------------------------------------- */

static int intervals(void)
{
    CHECK(same(sp_divided(between(2, 6), 2), 1, 3));
    CHECK(same(sp_divided(between(2, 6), -2), -3, -1));
    CHECK(same(sp_divided(between(-SP_INF, 6), -2), -3, SP_INF));
    CHECK(same(sp_left_over(2, 10, between(1, 3)), 4, 8));
    CHECK(same(sp_left_over(-2, 10, between(1, 3)), 12, 16));
    CHECK(same(sp_left_over(2, 10, between(-SP_INF, 3)), 4, SP_INF));
    CHECK(same(sp_left_over(-2, 10, between(1, SP_INF)), 12, SP_INF));
    CHECK(sp_capped_bound(2, true) == SP_UPPER &&
          sp_capped_bound(-2, true) == SP_LOWER);
    CHECK(sp_capped_bound(2, false) == SP_LOWER);
    /* 2 x + y <= 10, x in [1, 9], y in [4, 5]: least activity 6, x <= 1 + 4 / 2 */
    CHECK(sp_implied_value(2, 10, 6, 1) == 3);
    return 0;
}

/* The upper bound of a column of coefficient 1 in [0, 10], from terms of size 10. */
static SpBoundVerdict upper(double value, double lo, double hi, bool expose)
{
    const SpNumerics nm = sp_numerics_default();
    return sp_judge_bound(between(lo, hi), SP_UPPER, value, lo, 10, 1, expose, &nm);
}

static int worth(void)
{
    const SpNumerics nm = sp_numerics_default();
    const double inf = SP_INF;
    CHECK(upper(5, 0, 10, false) == SP_BOUND_TIGHTER);
    CHECK(upper(9.99, 0, 10, false) == SP_BOUND_IDLE); /* gains too little */
    CHECK(upper(5, 0, inf, false) == SP_BOUND_IDLE);   /* a new bound */
    CHECK(upper(5, 0, inf, true) == SP_BOUND_TIGHTER);
    CHECK(upper(5, 0, 2 * nm.huge, false) == SP_BOUND_IDLE);
    CHECK(upper(2 * nm.huge, 0, inf, true) == SP_BOUND_IDLE);
    /* at the lower bound up to rounding it closes the column, exposed or not; past
     * it within tolerance too; near it within tolerance it is a bound like another
     */
    CHECK(upper(0, 0, 10, false) == SP_BOUND_CLOSES);
    CHECK(upper(0, 0, inf, false) == SP_BOUND_CLOSES);
    CHECK(upper(-0.5 * nm.feasibility, 0, 10, false) == SP_BOUND_CLOSES);
    CHECK(upper(0.5 * nm.feasibility, 0, 10, false) == SP_BOUND_TIGHTER);
    CHECK(upper(-1, 0, 10, false) == SP_BOUND_IDLE);
    CHECK(upper(0, 0, 0, false) == SP_BOUND_IDLE); /* closed already */
    /* a coefficient too small for its row to know the column to its tolerance */
    CHECK(sp_judge_bound(between(0, 10), SP_UPPER, 5, 0, 1e7, 1e-3, false, &nm) ==
          SP_BOUND_IDLE);
    /* the lower bound, the mirror image */
    CHECK(sp_judge_bound(between(-10, 0), SP_LOWER, -5, 0, 10, 1, false, &nm) ==
          SP_BOUND_TIGHTER);
    CHECK(sp_judge_bound(between(-10, 0), SP_LOWER, 0, 0, 10, 1, false, &nm) ==
          SP_BOUND_CLOSES);
    return 0;
}

/* ---- Columns of one row ------------------------------------------------- */

static int equations(void)
{
    const SpNumerics nm = sp_numerics_default();
    /* x + s = 4, x in [0, 3], s in [1, 9]: s in [1, 4], the lower side implied */
    SpRemainder r = sp_remainder(1, 4, between(0, 3), 1, 9, &nm);
    CHECK(same(r.side, 1, 4) && r.lower_implied && !r.upper_implied);
    CHECK(sp_sides_left(&r) == 1);
    r = sp_remainder(1, 4, between(-SP_INF, SP_INF), -SP_INF, SP_INF, &nm);
    CHECK(sp_sides_left(&r) == 0);
    /* fewer sides, then outside the quadratic terms, then the pivot, the column */
    const SpOffer order[] = {
        {0, 1, 1, 9}, {1, 0, 1, 8}, {1, 1, 3, 7}, {1, 1, 2, 5}, {1, 1, 2, 6}};
    for (int a = 0; a < 5; ++a)
        for (int b = 0; b < 5; ++b)
            CHECK(sp_offer_before(&order[a], &order[b]) == (a < b));
    return 0;
}

static int inequalities(void)
{
    const SpNumerics nm = sp_numerics_default();
    /* 0 <= x + s <= 4 with s in [0, 1]: the row implies x in [-1, 4] */
    const SpInterval side = {0, 4}, wide = {-2, 5}, tight = {-2, 3};
    SpMetSide met = sp_met_side(1, -1, wide, side, 0, 1, &nm);
    CHECK(met.found && met.side == SP_UPPER && met.lower_free && met.upper_free);
    met = sp_met_side(1, 1, wide, side, 0, 1, &nm);
    CHECK(met.found && met.side == SP_LOWER);
    met = sp_met_side(1, 0, wide, side, 0, 1, &nm);
    CHECK(met.found && met.side == SP_LOWER);
    met = sp_met_side(1, -1, tight, side, 0, 1, &nm); /* x <= 3 comes first */
    CHECK(!met.found && met.lower_free && !met.upper_free);
    met = sp_met_side(1, 0, tight, side, 0, 1, &nm);
    CHECK(met.found && met.side == SP_LOWER);
    /* -x + s: a falling cost pushes the row down */
    met = sp_met_side(-1, -1, between(-5, SP_INF), side, 0, 1, &nm);
    CHECK(met.found && met.side == SP_LOWER);
    met = sp_met_side(1, -1, between(0, SP_INF), between(0, SP_INF), 0, 1, &nm);
    CHECK(!met.found); /* no side that way */
    return 0;
}

/* ---- Random rows -------------------------------------------------------- */

static uint64_t next_random(uint64_t *s)
{
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s * 0x2545F4914F6CDD1DULL;
}

static double uniform(uint64_t *s, double lo, double hi)
{
    return lo + (hi - lo) * (double) (next_random(s) >> 11) * 0x1.0p-53;
}

/* Rows of four columns in boxes: a point of the boxes that satisfies the row keeps
 * to every implied bound, and is there for a row that is not impossible often enough
 * to tell. */
static int random_rows(void)
{
    const SpNumerics nm = sp_numerics_default();
    uint64_t s = 11;
    int inside = 0, outside = 0;
    for (int k = 0; k < 20000; ++k)
    {
        double a[4], x[4], value = 0.0, least = 0.0, greatest = 0.0;
        SpInterval box[4];
        for (int j = 0; j < 4; ++j)
        {
            a[j] = uniform(&s, 0.2, 3.0) * (next_random(&s) % 2 ? 1.0 : -1.0);
            box[j].lo = uniform(&s, -3.0, 3.0);
            box[j].hi = box[j].lo + uniform(&s, 0.0, 4.0);
            x[j] = uniform(&s, box[j].lo, box[j].hi);
            value += a[j] * x[j];
            least += a[j] * (a[j] > 0.0 ? box[j].lo : box[j].hi);
            greatest += a[j] * (a[j] > 0.0 ? box[j].hi : box[j].lo);
        }
        const double lo = uniform(&s, -12.0, 8.0), hi = lo + uniform(&s, 0.0, 12.0);
        const SpRowVerdict verdict =
            sp_judge_row(least, greatest, lo, hi, false, &nm);
        const bool holds = value >= lo && value <= hi;
        CHECK(!holds || verdict != SP_ROW_IMPOSSIBLE);
        CHECK(holds || verdict != SP_ROW_REDUNDANT);
        CHECK(value >= lo - 1e-5 || verdict != SP_ROW_LOWER_IMPLIED);
        CHECK(value <= hi + 1e-5 || verdict != SP_ROW_UPPER_IMPLIED);
        for (int j = 0; j < 4 && holds; ++j)
            for (int top = 0; top < 2; ++top)
            {
                const SpSide bound = sp_capped_bound(a[j], top != 0);
                const double used = bound == SP_UPPER ? box[j].lo : box[j].hi;
                const double v = sp_implied_value(a[j], top ? hi : lo,
                                                  top ? least : greatest, used);
                CHECK(bound == SP_UPPER ? x[j] <= v + 1e-9 : x[j] >= v - 1e-9);
            }
        inside += holds, outside += !holds;
    }
    CHECK(inside > 4000 && outside > 4000);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(columns, failures);
    RUN(rows, failures);
    RUN(intervals, failures);
    RUN(worth, failures);
    RUN(equations, failures);
    RUN(inequalities, failures);
    RUN(random_rows, failures);
    return failures != 0;
}
