/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The merge primitive and the parallel columns rule: merges over every
 * combination of bounds, scales and costs, the reduced problem solved by hand
 * and its solution recovered onto the original; optima at merged bounds, Farkas
 * certificates, rays, and the rejections of the primitive. */

#include "parallel_fixture.h"

/* The support value of a Farkas certificate (y, z) of the original problem, which
 * is negative when it proves infeasibility; infinite when A'y + z != 0 or when a
 * multiplier points at an infinite side or bound. */
static double farkas_value(const SpruceProblem *p, const double *y, const double *z)
{
    double residual[T_MAX], value = 0.0;
    memcpy(residual, z, (size_t) p->n * sizeof(double));
    for (int32_t i = 0; i < p->A.rows; ++i)
    {
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
            residual[p->A.col[k]] += p->A.val[k] * y[i];
        const double side = y[i] > 0.0 ? p->row_upper[i] : p->row_lower[i];
        if (y[i] != 0.0) value += isinf(side) ? INFINITY : y[i] * side;
    }
    for (int32_t j = 0; j < p->n; ++j)
    {
        const double bound = z[j] > 0.0 ? p->col_upper[j] : p->col_lower[j];
        if (z[j] != 0.0) value += isinf(bound) ? INFINITY : z[j] * bound;
        if (fabs(residual[j]) > 1e-12) return INFINITY;
    }
    return value;
}

/* c'd for a direction d in the recession cone of the feasible set of the original
 * problem; infinite when d is not in it. */
static double ray_value(const SpruceProblem *p, const double *d)
{
    double value = 0.0;
    for (int32_t i = 0; i < p->A.rows; ++i)
    {
        double ad = 0.0;
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
            ad += p->A.val[k] * d[p->A.col[k]];
        if ((ad > 1e-12 && !isinf(p->row_upper[i])) ||
            (ad < -1e-12 && !isinf(p->row_lower[i])))
            return INFINITY;
    }
    for (int32_t j = 0; j < p->n; ++j)
    {
        if ((d[j] > 1e-12 && !isinf(p->col_upper[j])) ||
            (d[j] < -1e-12 && !isinf(p->col_lower[j])))
            return INFINITY;
        value += p->c[j] * d[j];
    }
    return value;
}

/* ---- Merge -------------------------------------------------------------- */

/* min c v s.t. rlo <= v <= rhi, l <= v <= u, solved by hand; false when it is
 * infeasible or unbounded. The multiplier goes to the row when the row decides. */
static bool solve_line(double c, double rlo, double rhi, double l, double u,
                       double *v, double *y, double *z)
{
    const double lo = fmax(l, rlo), hi = fmin(u, rhi);
    if (lo > hi) return false;
    *y = *z = 0.0;
    if (c > 0.0)
    {
        if (isinf(lo)) return false;
        *v = lo;
        *(lo == rlo ? y : z) = -c;
    }
    else if (c < 0.0)
    {
        if (isinf(hi)) return false;
        *v = hi;
        *(hi == rhi ? y : z) = -c;
    }
    else
        *v = isfinite(lo) ? lo : isfinite(hi) ? hi : 0.0;
    return true;
}

static bool at_bound(double x, double lo, double hi)
{
    return (isfinite(lo) && x == lo) || (isfinite(hi) && x == hi);
}

typedef struct
{
    int solved, corners;
} Tally;

/* min c0 x0 + s c0 x1  s.t.  rlo <= x0 + s x1 <= rhi,  x0 in box[0..1],
 * x1 in box[2..3]. After merge(0, 1, s) the reduced problem has one column and one
 * row; it is solved by hand, and the recovered point checked on the original. */
static int merge_case(double s, double c0, double rlo, double rhi, const double *box,
                      Tally *tally)
{
    Fixture f;
    const double A[] = {1, s};
    const double rl[] = {rlo}, ru[] = {rhi};
    const double cl[] = {box[0], box[2]}, cu[] = {box[1], box[3]};
    const double c[] = {c0, s * c0};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(sp_merge(f.ws, 0, 1, s) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.ws->live_cols == 1 && f.tape.count == 1);
    const double lw = s > 0.0 ? s * box[2] : s * box[3];
    const double uw = s > 0.0 ? s * box[3] : s * box[2];
    const double lo = box[0] + lw, hi = box[1] + uw;
    CHECK(f.ws->col_lo[0] == lo && f.ws->col_hi[0] == hi && f.ws->c[0] == c0);
    double v, y, z;
    if (solve_line(c0, rlo, rhi, lo, hi, &v, &y, &z))
    {
        ++tally->solved;
        tally->corners += z != 0.0;
        const double xr[] = {v}, yr[] = {y}, zr[] = {z};
        CHECK(recover(&f, xr, yr, zr) < 1e-12);
        CHECK(fabs(f.x[0] + s * f.x[1] - v) <= 1e-14 * (1.0 + fabs(v)));
        /* Primal alone: inside both boxes, and a vertex stays a vertex. */
        CHECK(scatter(&f, xr, NULL, NULL) && replay(&f, SPRUCE_PRIMAL) == SP_OK);
        CHECK(test_distance(f.x[0], box[0], box[1]) == 0.0);
        CHECK(test_distance(f.x[1], box[2], box[3]) < 1e-14);
        CHECK(fabs(f.x[0] + s * f.x[1] - v) <= 1e-14 * (1.0 + fabs(v)));
        const bool any_finite = isfinite(box[0]) || isfinite(box[1]) ||
                                isfinite(box[2]) || isfinite(box[3]);
        CHECK(!any_finite || at_bound(f.x[0], box[0], box[1]) ||
              at_bound(f.x[1], box[2], box[3]));
    }
    close_fixture(&f);
    return 0;
}

/* Every combination of finite and infinite bounds, positive and negative scales,
 * positive, negative and zero costs, and free, one-sided and equality rows. */
static int merge_round_trips(void)
{
    const double scales[] = {2.0, -0.5, 1.0};
    const double costs[] = {1.0, -1.0, 0.0};
    const double rows[][2] = {
        {-INFINITY, INFINITY}, {0.25, INFINITY}, {-INFINITY, 1.5}, {1.0, 1.0}};
    Tally tally = {0, 0};
    for (int bits = 0; bits < 16; ++bits)
    {
        const double box[] = {bits & 1 ? -INFINITY : -1.0, bits & 2 ? INFINITY : 2.0,
                              bits & 4 ? -INFINITY : 0.5, bits & 8 ? INFINITY : 3.0};
        for (int k = 0; k < 3; ++k)
            for (int q = 0; q < 3; ++q)
                for (int r = 0; r < 4; ++r)
                    CHECK(merge_case(scales[k], costs[q], rows[r][0], rows[r][1],
                                     box, &tally) == 0);
    }
    CHECK(tally.solved >= 400 && tally.corners >= 40);
    return 0;
}

/* The optimum at a merged bound puts both columns at the corner its multiplier
 * points to.  min -x0 - 2 x1 (s = 2) and min -x0 + 2 x1 (s = -2), x0 in [0, 1],
 * x1 in [0, 3], with a slack row x0 + s x1 <= 100. The reduced point lies inside
 * the merged bound by less than the tolerance, then by more (an inexact solution):
 * x0 still goes to the corner the multiplier names, and the KKT violation stays
 * that of the reduced point. */
static int merge_corners(void)
{
    const double scales[] = {2.0, -2.0};
    const double expect_x1[] = {3.0, 0.0}, expect_v[] = {7.0, 1.0};
    const double inside[] = {1e-10, 1e-6};
    for (int k = 0; k < 4; ++k)
    {
        Fixture f;
        const double s = scales[k % 2], gap = inside[k / 2];
        const double A[] = {1, s};
        const double rl[] = {-INFINITY}, ru[] = {100};
        const double cl[] = {0, 0}, cu[] = {1, 3}, c[] = {-1, -s};
        test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        CHECK(sp_merge(f.ws, 0, 1, s) == SP_OK);
        CHECK(f.ws->col_hi[0] == expect_v[k % 2]);
        /* Reduced: min -v over v <= expect_v: z = 1. */
        const double x[] = {expect_v[k % 2] - gap}, y[] = {0}, z[] = {1};
        CHECK(recover(&f, x, y, z) < 2.0 * gap);
        CHECK(f.x[0] == 1.0 && fabs(f.x[1] - expect_x1[k % 2]) < gap);
        CHECK(f.z[0] == 1.0 && f.z[1] == s);
        close_fixture(&f);
    }
    return 0;
}

/* A bound of the dropped column tightened before the merge: its normal reaches
 * the proof row only if the merge hands the dropped column z_drop = s z.
 *   min -x0 - 2 x1   s.t.   row 0: x0 + 2 x1 <= 100,   row 1: x0 + 2 x1 <= 4,
 *   x0 in [1, 1], x1 in [0, 3]. Row 1 implies x1 <= 1.5; then x1 merges into x0,
 *   v = x0 + 2 x1 in [1, 4]. With row 2: x0 + 2 x1 >= 6, the same steps leave an
 *   infeasible problem whose certificate must reach row 1 as well. */
static int merge_after_bound(void)
{
    for (int farkas = 0; farkas < 2; ++farkas)
    {
        Fixture f;
        const double A[] = {1, 2, 1, 2, 1, 2};
        const double rl[] = {-INFINITY, -INFINITY, farkas ? 6 : -INFINITY};
        const double ru[] = {100, 4, INFINITY};
        const double cl[] = {1, 0}, cu[] = {1, 3}, c[] = {-1, -2};
        test_problem(&f.t, 3, 2, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        CHECK(sp_bound(f.ws, 1, SP_UPPER, 1.5, 1) == SP_OK);
        CHECK(sp_merge(f.ws, 0, 1, 2.0) == SP_OK);
        CHECK(f.ws->col_lo[0] == 1.0 && f.ws->col_hi[0] == 4.0);
        if (!farkas)
        {
            /* Reduced: v = 4 at its merged bound, z = 1 (row 1 is active too). */
            const double x[] = {4}, y[] = {0, 0, 0}, z[] = {1};
            CHECK(recover(&f, x, y, z) < 1e-12);
            CHECK(f.x[0] == 1.0 && f.x[1] == 1.5 && f.y[1] == 1.0);
        }
        else
        {
            /* Reduced certificate: y2 = -1, z = 1, support value -6 + 4 = -2. */
            const double y[] = {0, 0, -1}, z[] = {1};
            CHECK(scatter(&f, NULL, y, z) && replay(&f, SPRUCE_FARKAS) == SP_OK);
            CHECK(f.y[1] == 1.0 && farkas_value(&f.t.p, f.y, f.z) == -2.0);
        }
        close_fixture(&f);
    }
    return 0;
}

/* Columns: 0 and 1 = 2 * column 0 merge; 2 differs in value, 3 in pattern, 4 is
 * a multiple of 0 in Q, 5 a multiple of 0 with a cost that does not follow, and
 * 6 a multiple of 0 with crossing bounds.
 *   rows:  x0 + 2 x1 + x2       + x4 + 3 x5 + x6
 *         2x0 + 4 x1 + 3 x2 + x3 + 2x4 + 6 x5 + 2x6 */
static int merge_rejections(void)
{
    Fixture f;
    const double A[] = {1, 2, 1, 0, 1, 3, 1, 2, 4, 3, 1, 2, 6, 2};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {10, 20};
    const double cl[] = {0, 0, 0, 0, 0, 0, 1}, cu[] = {1, 1, 1, 1, 1, 1, 0};
    const double c[] = {1, 2, 1, 1, 1, 1, 1};
    test_problem(&f.t, 2, 7, A, rl, ru, cl, cu, c);
    double Q[49] = {0};
    Q[4 * 7 + 4] = 1.0;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    CHECK(sp_merge(f.ws, 0, 2, 1.0) == SP_REJECTED); /* values differ */
    CHECK(sp_merge(f.ws, 0, 3, 1.0) == SP_REJECTED); /* patterns differ */
    CHECK(sp_merge(f.ws, 0, 1, 3.0) == SP_REJECTED); /* wrong scale */
    CHECK(sp_merge(f.ws, 0, 5, 3.0) == SP_REJECTED); /* cost 1 != 3 * 1 */
    CHECK(sp_merge(f.ws, 0, 4, 1.0) == SP_REJECTED); /* column 4 is in Q */
    CHECK(sp_merge(f.ws, 4, 0, 1.0) == SP_REJECTED);
    CHECK(sp_merge(f.ws, 0, 6, 1.0) == SP_REJECTED); /* empty box [1, 0] */
    CHECK(sp_merge(f.ws, 0, 0, 1.0) == SP_REJECTED);
    CHECK(sp_merge(f.ws, 0, 1, 0.0) == SP_REJECTED);
    CHECK(sp_merge(f.ws, 0, 1, INFINITY) == SP_REJECTED);
    CHECK(sp_merge(f.ws, 0, 7, 1.0) == SP_REJECTED &&
          sp_merge(f.ws, -1, 1, 2.0) == SP_REJECTED);
    CHECK(sp_ws_check(f.ws) && f.tape.count == 0 && f.ws->live_cols == 7);
    CHECK(f.ws->col_lo[0] == 0.0 && f.ws->col_hi[0] == 1.0);
    CHECK(sp_merge(f.ws, 0, 1, 2.0) == SP_OK && f.ws->col_hi[0] == 3.0);
    CHECK(sp_merge(f.ws, 0, 1, 2.0) == SP_REJECTED); /* column 1 is gone */
    CHECK(sp_ws_check(f.ws) && f.tape.count == 1 && f.ws->live_cols == 6);
    close_fixture(&f);
    return 0;
}

/* ---- Parallel columns --------------------------------------------------- */

/*   min x0 + 2 x1 + 3 x2 + x3
 *   row 0:   x0 + 2 x1 + x2 + 3 x3 >= 2
 *   row 1:  2x0 + 4 x1 - x2 + 6 x3 <= 8
 *   x0 in [0, 1], x1 in [0, 2], x2 in [0, 4], x3 in [0, 1].
 * Column 1 = 2 column 0 with cost 2 = 2 * 1: they merge into v = x0 + 2 x1 in
 * [0, 5]. Column 3 = 3 column 0 but costs 1, not 3: it stays. Column 1 alone is
 * the candidate; column 0 is found through the rows they share. */
static int columns_rule(void)
{
    Fixture f;
    const double A[] = {1, 2, 1, 3, 2, 4, -1, 6};
    const double rl[] = {2, -INFINITY}, ru[] = {INFINITY, 8};
    const double cl[] = {0, 0, 0, 0}, cu[] = {1, 2, 4, 1}, c[] = {1, 2, 3, 1};
    test_problem(&f.t, 2, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const int32_t second[] = {1};
    const Outcome out = run_on(&f, &sp_rule_parallel_columns, NULL, 0, second, 1);
    CHECK(out.status == SP_OK && out.plans == 1 && out.steps == 1);
    CHECK(sp_ws_check(f.ws) && f.ws->live_cols == 3 && !sp_ws_col_live(f.ws, 1));
    CHECK(f.ws->col_lo[0] == 0.0 && f.ws->col_hi[0] == 5.0);
    /* Reduced (v, x2, x3): x3 = 2/3 covers row 0 most cheaply, y0 = -1/3; v and
     * x2 sit at their lower bounds with z = -2/3 and -8/3. v at its lower bound
     * puts x0 and x1 at theirs. */
    const double x[] = {0, 0, 2.0 / 3.0}, y[] = {-1.0 / 3.0, 0};
    const double z[] = {-2.0 / 3.0, -8.0 / 3.0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[0] == 0.0 && f.x[1] == 0.0);
    close_fixture(&f);
    return 0;
}

/* Three parallel columns with proportional costs become one; a column of Q that
 * is parallel to them stays. Row: x0 - x1 + 2 x2 + x3 >= 1, x in [0, 1], costs
 * (1, -1, 2, 1), Q = x3^2. */
static int columns_group(void)
{
    Fixture f;
    const double A[] = {1, -1, 2, 1};
    const double rl[] = {1}, ru[] = {INFINITY};
    const double cl[] = {0, 0, 0, 0}, cu[] = {1, 1, 1, 1}, c[] = {1, -1, 2, 1};
    test_problem(&f.t, 1, 4, A, rl, ru, cl, cu, c);
    double Q[16] = {0};
    Q[15] = 1.0;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_columns);
    CHECK(out.status == SP_OK && out.plans == 2 && out.steps == 2);
    CHECK(sp_ws_check(f.ws) && f.ws->live_cols == 2 && sp_ws_col_live(f.ws, 3));
    /* v = x0 - x1 + 2 x2 in [0 - 1 + 0, 1 - 0 + 2] = [-1, 3]. */
    CHECK(f.ws->col_lo[0] == -1.0 && f.ws->col_hi[0] == 3.0);
    /* Reduced: min v + x3 + x3^2/2 s.t. v + x3 >= 1: v = 1, x3 = 0, y = -1. */
    const double x[] = {1, 0}, y[] = {-1}, z[] = {0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    close_fixture(&f);
    return 0;
}

/* The costs decide the groups: x0, x1 and x2 are parallel in A, x1 and x2 alone
 * have proportional costs. The cost of x0 differs by a relative 1e-9, so it hashes
 * with the others and must fail the exact comparison; x0 is then no leader for x1
 * and x2. Row: x0 + x1 + x2 >= 1, x in [0, 1], costs (1 + 1e-9, 1, 1). */
static int columns_costs(void)
{
    Fixture f;
    const double A[] = {1, 1, 1};
    const double rl[] = {1}, ru[] = {INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {1, 1, 1}, c[] = {1 + 1e-9, 1, 1};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_columns);
    CHECK(out.status == SP_OK && out.plans == 1 && out.steps == 1 &&
          out.rejected == 0);
    CHECK(sp_ws_check(f.ws) && sp_ws_col_live(f.ws, 0) && !sp_ws_col_live(f.ws, 2));
    CHECK(f.ws->col_lo[1] == 0.0 && f.ws->col_hi[1] == 2.0);
    /* Reduced (x0, v): v = 1 is cheaper than x0 by 1e-9: y = -1, z0 = -1e-9. */
    const double x[] = {0, 1}, y[] = {-1}, z[] = {-1e-9, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[1] == 0.0 && f.x[2] == 1.0);
    close_fixture(&f);
    return 0;
}

/* ---- Certificates and rays ---------------------------------------------- */

/* A Farkas certificate through a merge with a negative scale: x0 - x1 >= 10,
 * x0 in [0, 2], x1 in [0, 3]. The merged column x0 - x1 lies in [-3, 2]. */
static int merge_farkas(void)
{
    Fixture f;
    const double A[] = {1, -1};
    const double rl[] = {10}, ru[] = {INFINITY};
    const double cl[] = {0, 0}, cu[] = {2, 3}, c[] = {0, 0};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(sp_merge(f.ws, 0, 1, -1.0) == SP_OK);
    CHECK(f.ws->col_lo[0] == -3.0 && f.ws->col_hi[0] == 2.0);
    /* Reduced: y = -1, z = 1, support value -10 + 2 = -8. */
    const double y[] = {-1}, z[] = {1};
    CHECK(scatter(&f, NULL, y, z) && replay(&f, SPRUCE_FARKAS) == SP_OK);
    CHECK(f.z[0] == 1.0 && f.z[1] == -1.0);
    CHECK(farkas_value(&f.t.p, f.y, f.z) == -8.0);
    close_fixture(&f);
    return 0;
}

/* A ray through a merge goes to the column whose box is unbounded its way:
 *   min -x0 - s x1 s.t. x0 + s x1 >= 1 with x1 unbounded the way of the ray
 * (s = 2: x1 in [0, inf); s = -1: x1 in (-inf, 0]) and x0 in [0, 1]; then with
 * the boxes exchanged, x0 takes it. */
static int merge_rays(void)
{
    const double scales[] = {2.0, -1.0};
    for (int k = 0; k < 2; ++k)
        for (int swap = 0; swap < 2; ++swap)
        {
            Fixture f;
            const double s = scales[k];
            const double A[] = {1, s};
            const double rl[] = {1}, ru[] = {INFINITY}, c[] = {-1, -s};
            const double open_lo = s > 0.0 ? 0.0 : -INFINITY;
            const double open_hi = s > 0.0 ? INFINITY : 0.0;
            const double cl[] = {0, swap ? -1 : open_lo};
            const double cu[] = {swap ? INFINITY : 1, swap ? 1 : open_hi};
            test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
            CHECK(open_fixture(&f) == 0);
            CHECK(sp_merge(f.ws, 0, 1, s) == SP_OK && isinf(f.ws->col_hi[0]));
            const double d[] = {1};
            CHECK(scatter(&f, d, NULL, NULL) && replay(&f, SPRUCE_RAY) == SP_OK);
            CHECK(ray_value(&f.t.p, f.x) == -1.0);
            CHECK(swap ? (f.x[0] == 1.0 && f.x[1] == 0.0)
                       : (f.x[0] == 0.0 && f.x[1] == 1.0 / s));
            close_fixture(&f);
        }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(merge_round_trips, failures);
    RUN(merge_corners, failures);
    RUN(merge_after_bound, failures);
    RUN(merge_rejections, failures);
    RUN(columns_rule, failures);
    RUN(columns_group, failures);
    RUN(columns_costs, failures);
    RUN(merge_farkas, failures);
    RUN(merge_rays, failures);
    return failures != 0;
}
