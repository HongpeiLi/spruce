/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Parallel rows. The rule runs once on a small problem and its plans are
 * committed as the schedule commits them; the reduced problem is solved by hand,
 * and the recovered point must satisfy the KKT conditions of the original. The
 * grouping it shares with parallel columns is checked at scale against a
 * comparison of every pair, and both rules run end to end through the public
 * interface. */

#include "fixture.h"
#include "rules/lp/parallel.h"

extern const SpRule sp_rule_parallel_rows, sp_rule_parallel_columns;

/* ---- Parallel rows ------------------------------------------------------ */

/*   min -x0 - 2 x1 + x2
 *   row 0:          x0 +   x1 +   x2 <= 4
 *   row 1:  -10 <= 2x0 + 2 x1 + 2 x2 <= 6      (row 0 = 0.5 row 1)
 *   row 2:          x0        -   x2 >= -1
 *   x in [0, 10]. Row 0 takes both sides of row 1, [-5, 3], and row 1 goes. */
static int rows_positive_ratio(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 2, 2, 2, 1, 0, -1};
    const double rl[] = {-INFINITY, -10, -1}, ru[] = {4, 6, INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {-1, -2, 1};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 1 && out.steps == 3 &&
          out.rejected == 0);
    CHECK(sp_ws_check(f.ws) && f.ws->live_rows == 2 && !sp_ws_row_live(f.ws, 1));
    CHECK(f.ws->row_lo[0] == -5.0 && f.ws->row_hi[0] == 3.0);
    /* Reduced: x = (0, 3, 0) with row 0 at its upper side, y0 = 2; the multiplier
     * returns to row 1, whose side it was: y1 = 0.5 * 2. */
    const double x[] = {0, 3, 0}, y[] = {2, 0}, z[] = {-1, 0, -3};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 0.0 && f.y[1] == 1.0 && f.y[2] == 0.0);
    close_fixture(&f);
    return 0;
}

/*   min -x0 + x1   s.t.   row 0: x0 - x1 >= -1,   row 1: -3 x0 + 3 x1 >= -6,
 *   x in [0, 10]. Row 0 = -1/3 row 1, so the lower side of row 1 bounds row 0 from
 *   above: x0 - x1 <= 2. */
static int rows_negative_ratio(void)
{
    Fixture f;
    const double A[] = {1, -1, -3, 3};
    const double rl[] = {-1, -6}, ru[] = {INFINITY, INFINITY};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {-1, 1};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 1 && out.steps == 2);
    CHECK(sp_ws_check(f.ws) && f.ws->live_rows == 1);
    CHECK(f.ws->row_lo[0] == -1.0 && fabs(f.ws->row_hi[0] - 2.0) < 1e-15);
    /* Reduced: x = (2, 0), y0 = 1 at the upper side, which belongs to the lower
     * side of row 1: y1 = -1/3. */
    const double x[] = {2, 0}, y[] = {1}, z[] = {0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 0.0 && fabs(f.y[1] + 1.0 / 3.0) < 1e-15);
    close_fixture(&f);
    return 0;
}

/*   min x0 + 2 x1 + 3 x2
 *   row 0:   x0 +  x1 +  x2 <= 5
 *   row 1:  2x0 + 2x1 + 2x2  = 4
 *   row 2:   x0 -  x1        >= 0,    x in [0, 10].
 * The equality stays although it comes second; row 0 goes without a side change.
 */
static int rows_equality_kept(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 2, 2, 2, 1, -1, 0};
    const double rl[] = {-INFINITY, 4, 0}, ru[] = {5, 4, INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 2, 3};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 1 && out.steps == 1);
    CHECK(sp_ws_check(f.ws) && !sp_ws_row_live(f.ws, 0) && sp_ws_row_live(f.ws, 1));
    CHECK(f.ws->row_lo[1] == 4.0 && f.ws->row_hi[1] == 4.0 && f.tape.count == 1);
    /* Reduced rows 1, 2: x = (2, 0, 0), y1 = -1/2. */
    const double x[] = {2, 0, 0}, y[] = {-0.5, 0}, z[] = {0, -1, -2};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 0.0 && f.y[1] == -0.5);
    close_fixture(&f);
    return 0;
}

/* Four parallel rows; row 0 = 0.5 row 1 = -row 2 = -1/3 row 3:
 *   row 0:          x0 - x1 + x2 <= 10
 *   row 1:  -4 <= 2x0 - 2x1 + 2x2           ->  row 0 >= -2
 *   row 2:  -6 <= -x0 + x1 - x2             ->  row 0 <= 6
 *   row 3:        -3x0 + 3x1 - 3x2 <= 30    ->  row 0 >= -10, looser than -2
 * x in [0, 10], cost c. Row 0 ends as -2 <= x0 - x1 + x2 <= 6. */
static int build_four_rows(Fixture *f, const double *c)
{
    const double A[] = {1, -1, 1, 2, -2, 2, -1, 1, -1, -3, 3, -3};
    const double rl[] = {-INFINITY, -4, -6, -INFINITY};
    const double ru[] = {10, INFINITY, INFINITY, 30};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10};
    test_problem(&f->t, 4, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(f) == 0);
    const Outcome out = run_rule(f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 3 && out.steps == 5);
    CHECK(sp_ws_check(f->ws) && f->ws->live_rows == 1);
    CHECK(f->ws->row_lo[0] == -2.0 && f->ws->row_hi[0] == 6.0);
    return 0;
}

static int rows_both_sides(void)
{
    Fixture f;
    /* min -x0 + x1 + x2: x = (6, 0, 0) at the upper side, which came from row 2:
     * y2 = -1. */
    const double up[] = {-1, 1, 1};
    CHECK(build_four_rows(&f, up) == 0);
    const double x[] = {6, 0, 0}, y[] = {1}, z[] = {0, 0, -2};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 0.0 && f.y[1] == 0.0 && f.y[2] == -1.0 && f.y[3] == 0.0);
    close_fixture(&f);
    /* min x0 - x1 + x2: x = (0, 2, 0) at the lower side, from row 1: y1 = -0.5. */
    const double down[] = {1, -1, 1};
    CHECK(build_four_rows(&f, down) == 0);
    const double x2[] = {0, 2, 0}, y2[] = {-1}, z2[] = {0, 0, 0};
    CHECK(recover(&f, x2, y2, z2) < 1e-12);
    CHECK(f.y[0] == 0.0 && f.y[1] == -0.5 && f.y[2] == 0.0 && f.y[3] == 0.0);
    close_fixture(&f);
    return 0;
}

/* Parallel equalities: consistent ones merge, inconsistent ones prove
 * infeasibility through the side they would lend each other. */
static int rows_equalities(void)
{
    Fixture f;
    const double A[] = {1, 2, 1, -2, -4, -2};
    const double rl[] = {3, -6}, ru[] = {3, -6};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    Outcome out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 1 && out.steps == 1);
    CHECK(sp_ws_check(f.ws) && f.ws->live_rows == 1 && sp_ws_row_live(f.ws, 0));
    /* Reduced: min x0 + x1 + x2 s.t. x0 + 2 x1 + x2 = 3: x1 = 1.5, y0 = -1/2. */
    const double x[] = {0, 1.5, 0}, y[] = {-0.5}, z[] = {-0.5, 0, -0.5};
    CHECK(recover(&f, x, y, z) < 1e-12);
    close_fixture(&f);
    /* x0 + 2 x1 + x2 = 3 and -2 x0 - 4 x1 - 2 x2 = -5. */
    const double ru2[] = {3, -5};
    test_problem(&f.t, 2, 3, A, ru2, ru2, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_INFEASIBLE);
    close_fixture(&f);
    return 0;
}

/* Rows with one pattern that are not multiples: one differs plainly, one by a
 * relative 1e-9, which hashes alike and must fail the exact comparison. */
static int rows_not_parallel(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1, 2, 1, 1, 1 + 1e-9, 1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY}, ru[] = {4, 6, 5};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 0 && f.tape.count == 0);
    CHECK(sp_ws_check(f.ws) && f.ws->live_rows == 3);
    close_fixture(&f);
    return 0;
}

/* The primitives check the plans; the rule does not compare the rows again. Rows
 * 1 and 2 are each a multiple of row 0, the leader, within the tolerance of
 * sp_proportional (a relative 64 eps), but not of each other: their coefficients of
 * x2 differ by a relative 2e-14. The equality, row 1, stays: row 0 goes, and
 * drop_row refuses row 2, whose comparison with row 1 fails, so that it stays too.
 *   row 0:  x0 + x1 +           x2 <= 10
 *   row 1:  x0 + x1 + (1 + 1e-14) x2 = 4
 *   row 2:  x0 + x1 + (1 - 1e-14) x2 <= 10 */
static int rows_checked_at_commit(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1, 1, 1 + 1e-14, 1, 1, 1 - 1e-14};
    const double rl[] = {-INFINITY, 4, -INFINITY}, ru[] = {10, 4, 10};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const SpNumerics *nm = &f.ws->nm;
    CHECK(sp_matrix_multiple(&f.ws->A, 1, 0, 1.0, f.ws->scatter, nm) &&
          sp_matrix_multiple(&f.ws->A, 2, 0, 1.0, f.ws->scatter, nm) &&
          !sp_matrix_multiple(&f.ws->A, 2, 1, 1.0, f.ws->scatter, nm));
    const Outcome out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 2 && out.steps == 1 &&
          out.rejected == 1);
    CHECK(sp_ws_check(f.ws) && f.ws->live_rows == 2 && !sp_ws_row_live(f.ws, 0));
    CHECK(sp_ws_row_live(f.ws, 2) && f.ws->row_hi[2] == 10.0 && f.tape.count == 1);
    close_fixture(&f);
    return 0;
}

/* Candidates: a group is found from any one of its rows, and a group without a
 * candidate is left alone; without a live candidate nothing is found.
 *   row 0:   x0 +  x1 <= 4      row 1:  3x0 + 3x1 <= 6       (row 0 = row 1 / 3)
 *   row 2:   x0 -  x1 >= -1     row 3: -2x0 + 2x1 >= -1      (row 2 = -row 3 / 2)
 */
static int rows_candidates(void)
{
    Fixture f;
    const double A[] = {1, 1, 3, 3, 1, -1, -2, 2};
    const double rl[] = {-INFINITY, -INFINITY, -1, -1};
    const double ru[] = {4, 6, INFINITY, INFINITY};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {1, 1};
    test_problem(&f.t, 4, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    /* Row 2 alone: all four rows are hashed, only the group of row 2 acts; row 3
     * >= -1 gives row 2 <= 0.5. */
    const int32_t third[] = {2};
    Outcome out = run_on(&f, &sp_rule_parallel_rows, third, 1, NULL, 0);
    CHECK(out.status == SP_OK && out.plans == 1 && f.ws->live_rows == 3);
    CHECK(!sp_ws_row_live(f.ws, 3) && f.ws->row_hi[2] == 0.5);
    CHECK(f.ws->row_hi[0] == 4.0 && sp_ws_row_live(f.ws, 1));
    const int32_t second[] = {1};
    out = run_on(&f, &sp_rule_parallel_rows, second, 1, NULL, 0);
    CHECK(out.status == SP_OK && out.plans == 1 && f.ws->live_rows == 2);
    CHECK(!sp_ws_row_live(f.ws, 1) && fabs(f.ws->row_hi[0] - 2.0) < 1e-15);
    const int32_t gone[] = {1, 0}; /* a removed candidate, and a lone row */
    out = run_on(&f, &sp_rule_parallel_rows, gone, 2, NULL, 0);
    CHECK(out.status == SP_OK && out.plans == 0 && sp_ws_check(f.ws));
    const int32_t removed[] = {3, 1};
    out = run_on(&f, &sp_rule_parallel_rows, removed, 2, NULL, 0);
    CHECK(out.status == SP_OK && out.plans == 0 && f.ws->live_rows == 2);
    close_fixture(&f);
    return 0;
}

/* Sides close to each other. sp_side makes a row an equality when a new side
 * coincides with the other one up to rounding, or crosses it within tolerance; one
 * within tolerance but short of the other leaves a range. The rule follows it, so
 * that later rows of the group meet the sides the kept row really has, and it
 * proposes no side that would change nothing.
 *   row 0:  5 <= x0 + x1 + x2 <= 10        row 1:  x0 + x1 + x2 <= 5 + 1e-9
 *   row 2:       x0 + x1 + x2 <= 5 + 2^-48
 *   row 3:  x0 - x1 = 1                    row 4:  2 x0 - 2 x1 <= 2 - 2e-10
 * Row 1 leaves row 0 in [5, 5 + 1e-9], row 2 closes it at 5; row 4 crosses row 3
 * within tolerance and goes without a side change. */
static int rows_snapping(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 0, 2, -2, 0};
    const double rl[] = {5, -INFINITY, -INFINITY, 1, -INFINITY};
    const double ru[] = {10, 5 + 1e-9, 5 + 0x1p-48, 1, 2 - 2e-10};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    test_problem(&f.t, 5, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 3 && out.steps == 5 &&
          out.rejected == 0);
    CHECK(sp_ws_check(f.ws) && f.ws->live_rows == 2 && f.tape.count == 5);
    CHECK(f.ws->row_lo[0] == 5.0 && f.ws->row_hi[0] == 5.0 &&
          (f.ws->row_tag[0] & SP_ROW_EQ));
    CHECK(f.ws->row_lo[3] == 1.0 && f.ws->row_hi[3] == 1.0);
    close_fixture(&f);
    return 0;
}

/* Rows that maintenance left unsorted: removing x0 from row 1 and putting it back
 * moves its last entry to the front and x0 to the end. The rule still finds the
 * pair, and side and drop_row, which compare the rows through a position map,
 * accept them.
 *   min x0 + x1 + x2
 *   row 0:   x0 + 2 x1 + 3 x2 >= 1
 *   row 1:  2x0 + 4 x1 + 6 x2 >= 4      (row 0 = 0.5 row 1: row 0 >= 2)
 *   x in [0, 10]. */
static int rows_unsorted(void)
{
    Fixture f;
    const double A[] = {1, 2, 3, 2, 4, 6};
    const double rl[] = {1, 4}, ru[] = {INFINITY, INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    sp_ws_set_coef(f.ws, 1, 0, 0.0);
    sp_ws_set_coef(f.ws, 1, 0, 2.0);
    const int32_t *cols = sp_matrix_cols(&f.ws->A, 1);
    CHECK(sp_ws_check(f.ws) && cols[0] == 2 && cols[1] == 1 && cols[2] == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_rows);
    CHECK(out.status == SP_OK && out.plans == 1 && out.steps == 2 &&
          out.rejected == 0);
    CHECK(sp_ws_check(f.ws) && f.ws->live_rows == 1 && f.ws->row_lo[0] == 2.0);
    /* Reduced: x = (0, 0, 2/3) with row 0 at its lower side, y0 = -1/3; the side
     * came from row 1: y1 = -1/6. */
    const double x[] = {0, 0, 2.0 / 3.0}, y[] = {-1.0 / 3.0},
                 z[] = {-2.0 / 3.0, -1.0 / 3.0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 0.0 && fabs(f.y[1] + 1.0 / 6.0) < 1e-15);
    close_fixture(&f);
    return 0;
}

/* A column that maintenance left unsorted: column 1 = 2 column 0 in A and in the
 * cost, with its entry in row 0 removed and put back at the end. The rule finds the
 * pair and merge, which compares the columns through a position map, accepts it.
 *   min -x0 - 2 x1 + x2
 *   row 0:   x0 + 2 x1 + x2 <= 4,   row 1:  2 x0 + 4 x1 - x2 <= 6
 *   x0, x1 in [0, 2], x2 in [0, 5]. */
static int columns_unsorted(void)
{
    Fixture f;
    const double A[] = {1, 2, 1, 2, 4, -1};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {4, 6};
    const double cl[] = {0, 0, 0}, cu[] = {2, 2, 5}, c[] = {-1, -2, 1};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    sp_ws_set_coef(f.ws, 0, 1, 0.0);
    sp_ws_set_coef(f.ws, 0, 1, 2.0);
    const int32_t *rows = sp_matrix_cols(&f.ws->AT, 1);
    CHECK(sp_ws_check(f.ws) && rows[0] == 1 && rows[1] == 0);
    const Outcome out = run_rule(&f, &sp_rule_parallel_columns);
    CHECK(out.status == SP_OK && out.plans == 1 && out.steps == 1);
    CHECK(sp_ws_check(f.ws) && f.ws->live_cols == 2 && !sp_ws_col_live(f.ws, 1));
    CHECK(f.ws->col_hi[0] == 6.0);
    close_fixture(&f);
    return 0;
}

/* ---- Grouping at scale -------------------------------------------------- */

enum
{
    MANY_LINES = 300, /* enough for the radix sort */
    MANY_COLS = 8,
    MANY_BASES = 40
};

typedef struct
{
    int64_t start[MANY_LINES + 1];
    int32_t col[MANY_LINES * MANY_COLS];
    double val[MANY_LINES * MANY_COLS], extra[MANY_LINES];
} ManyLines;

static uint32_t random_next(uint32_t *state)
{
    *state = *state * 1664525u + 1013904223u;
    return *state >> 8;
}

/* Multiples of MANY_BASES lines with coefficients in {±1, ±2, ±3} and an extra
 * coefficient. Line 50k has its last coefficient perturbed by a relative 1e-9 and
 * line 50k + 1 is twice it; line 50k + 25 has its extra coefficient perturbed.
 * Perturbed lines hash with their base but are no multiples of it. */
static void many_lines(ManyLines *g)
{
    static const double multipliers[] = {1.0, -1.0, 2.0, -0.5, 3.0, 0.1};
    int32_t len[MANY_BASES], cols[MANY_BASES][4];
    double vals[MANY_BASES][4], extra[MANY_BASES];
    uint32_t state = 12345u;
    for (int b = 0; b < MANY_BASES; ++b)
    {
        len[b] = 1 + (int32_t) (random_next(&state) % 4);
        int32_t c = (int32_t) (random_next(&state) % 2);
        for (int k = 0; k < len[b];
             ++k, c += 1 + (int32_t) (random_next(&state) % 2))
        {
            const uint32_t r = random_next(&state);
            cols[b][k] = c;
            vals[b][k] = (double) (1 + r % 3) * (r & 8 ? -1.0 : 1.0);
        }
        extra[b] = (double) (random_next(&state) % 3) - 1.0;
    }
    g->start[0] = 0;
    for (int i = 0; i < MANY_LINES; ++i)
    {
        const int64_t at = g->start[i], prev = i > 0 ? g->start[i - 1] : 0;
        if (i % 50 == 1)
        {
            for (int64_t k = 0; k < at - prev; ++k)
            {
                g->col[at + k] = g->col[prev + k];
                g->val[at + k] = 2.0 * g->val[prev + k];
            }
            g->extra[i] = 2.0 * g->extra[i - 1];
            g->start[i + 1] = at + (at - prev);
            continue;
        }
        const int b = (int) (random_next(&state) % MANY_BASES);
        const double m = multipliers[random_next(&state) % 6];
        for (int k = 0; k < len[b]; ++k)
        {
            g->col[at + k] = cols[b][k];
            g->val[at + k] = m * vals[b][k];
        }
        g->extra[i] = m * extra[b];
        if (i % 50 == 0) g->val[at + len[b] - 1] *= 1.0 + 1e-9;
        if (i % 50 == 25) g->extra[i] += 1e-9 * fabs(m);
        g->start[i + 1] = at + len[b];
    }
}

/* The groups of sp_parallel_groups are exactly the classes that comparing every
 * pair of lines finds, in increasing order of their leaders, each member with the
 * pivot it has. */
static int groups_many_lines(void)
{
    static ManyLines g;
    many_lines(&g);
    const SpNumerics nm = sp_numerics_default();
    SpMatrix M;
    CHECK(sp_matrix_from_csr(&M, MANY_LINES, MANY_COLS, g.start, g.col, g.val) ==
          SP_OK);
    int32_t lines[MANY_LINES], cls[MANY_LINES], size[MANY_LINES] = {0};
    int32_t map[MANY_COLS];
    for (int32_t c = 0; c < MANY_COLS; ++c) map[c] = -1;
    for (int32_t i = 0; i < MANY_LINES; ++i)
    {
        lines[i] = cls[i] = i;
        for (int32_t j = 0; j < i && cls[i] == i; ++j)
        {
            const double ratio = sp_parallel_pivot(&M, i) / sp_parallel_pivot(&M, j);
            if (sp_matrix_multiple(&M, i, j, ratio, map, &nm) &&
                sp_proportional(g.extra[i], ratio, g.extra[j], &nm))
                cls[i] = cls[j];
        }
        ++size[cls[i]];
    }
    int64_t classes = 0, members = 0;
    for (int32_t c = 0; c < MANY_LINES; ++c)
        if (size[c] >= 2)
        {
            ++classes;
            members += size[c];
        }
    SpParallelGroups groups;
    CHECK(sp_parallel_groups(&M, g.extra, lines, MANY_LINES, NULL, &nm, &groups) ==
          SP_OK);
    /* Each group lies in one class and covers members once; with as many groups
     * and members as the classes have, every class is exactly one group. */
    CHECK(classes >= 30 && groups.count == classes &&
          groups.start[groups.count] == members);
    for (int64_t k = 0; k < groups.count; ++k)
    {
        const int32_t *member = groups.member + groups.start[k];
        const int64_t count = groups.start[k + 1] - groups.start[k];
        CHECK(count >= 2 &&
              (k == 0 || member[0] > groups.member[groups.start[k - 1]]));
        for (int64_t t = 1; t < count; ++t)
            CHECK(cls[member[t]] == cls[member[0]] && member[t] > member[t - 1]);
        for (int64_t t = 0; t < count; ++t)
            CHECK(groups.pivot[groups.start[k] + t] ==
                  sp_parallel_pivot(&M, member[t]));
    }
    /* Perturbed lines found their own classes: line 50 with line 51. */
    CHECK(cls[51] == cls[50] && cls[50] == 50);
    sp_parallel_groups_free(&groups);
    sp_matrix_destroy(&M);
    return 0;
}

/* With marks, exactly the groups that hold a marked line, the same as without
 * marks and in the same order. */
static int groups_marked(void)
{
    static ManyLines g;
    many_lines(&g);
    const SpNumerics nm = sp_numerics_default();
    SpMatrix M;
    CHECK(sp_matrix_from_csr(&M, MANY_LINES, MANY_COLS, g.start, g.col, g.val) ==
          SP_OK);
    int32_t lines[MANY_LINES];
    uint8_t marked[MANY_LINES];
    for (int32_t i = 0; i < MANY_LINES; ++i)
    {
        lines[i] = i;
        marked[i] = i % 7 == 3;
    }
    SpParallelGroups all, some;
    CHECK(sp_parallel_groups(&M, g.extra, lines, MANY_LINES, NULL, &nm, &all) ==
          SP_OK);
    CHECK(sp_parallel_groups(&M, g.extra, lines, MANY_LINES, marked, &nm, &some) ==
          SP_OK);
    int64_t s = 0;
    for (int64_t k = 0; k < all.count; ++k)
    {
        const int32_t *member = all.member + all.start[k];
        const int64_t count = all.start[k + 1] - all.start[k];
        bool held = false;
        for (int64_t t = 0; t < count; ++t) held = held || marked[member[t]];
        if (!held) continue;
        CHECK(s < some.count && some.start[s + 1] - some.start[s] == count);
        for (int64_t t = 0; t < count; ++t)
            CHECK(some.member[some.start[s] + t] == member[t]);
        ++s;
    }
    CHECK(s == some.count && s > 0 && s < all.count);
    sp_parallel_groups_free(&all);
    sp_parallel_groups_free(&some);
    sp_matrix_destroy(&M);
    return 0;
}

/* The order of the entries of a line changes neither its hash nor its group: the
 * groups of the lines with every other line reversed, or rotated, in storage are
 * those of the sorted lines. */
static int groups_entry_order(void)
{
    static ManyLines g;
    many_lines(&g);
    const SpNumerics nm = sp_numerics_default();
    SpMatrix sorted, shuffled;
    CHECK(sp_matrix_from_csr(&sorted, MANY_LINES, MANY_COLS, g.start, g.col,
                             g.val) == SP_OK);
    CHECK(sp_matrix_from_csr(&shuffled, MANY_LINES, MANY_COLS, g.start, g.col,
                             g.val) == SP_OK);
    int64_t moved = 0;
    for (int32_t i = 0; i < MANY_LINES; ++i)
    {
        int32_t *col = shuffled.col + shuffled.span[i].start;
        double *val = shuffled.val + shuffled.span[i].start;
        const int64_t len = sp_matrix_len(&shuffled, i);
        for (int64_t a = 0, b = len - 1; i % 2 == 1 && a < b; ++a, --b)
        {
            const int32_t c = col[a];
            const double v = val[a];
            col[a] = col[b], val[a] = val[b];
            col[b] = c, val[b] = v;
        }
        for (int64_t k = 1; i % 4 == 2 && k < len; ++k) /* rotate left by one */
        {
            const int32_t c = col[k - 1];
            const double v = val[k - 1];
            col[k - 1] = col[k], val[k - 1] = val[k];
            col[k] = c, val[k] = v;
        }
        moved += len > 1 && i % 4 != 0;
    }
    int32_t lines[MANY_LINES];
    for (int32_t i = 0; i < MANY_LINES; ++i) lines[i] = i;
    SpParallelGroups a, b;
    CHECK(sp_parallel_groups(&sorted, g.extra, lines, MANY_LINES, NULL, &nm, &a) ==
          SP_OK);
    CHECK(sp_parallel_groups(&shuffled, g.extra, lines, MANY_LINES, NULL, &nm, &b) ==
          SP_OK);
    CHECK(moved > 100 && a.count >= 30 && a.count == b.count);
    for (int64_t k = 0; k <= a.count; ++k) CHECK(a.start[k] == b.start[k]);
    for (int64_t k = 0; k < a.start[a.count]; ++k) CHECK(a.member[k] == b.member[k]);
    for (int32_t i = 0; i < MANY_LINES; ++i)
        CHECK(sp_parallel_pivot(&sorted, i) == sp_parallel_pivot(&shuffled, i));
    sp_parallel_groups_free(&a);
    sp_parallel_groups_free(&b);
    sp_matrix_destroy(&sorted);
    sp_matrix_destroy(&shuffled);
    return 0;
}

/* Being a multiple within tolerance is not transitive: (1, 1 + 1e-14) is a multiple
 * of (1, 1) and of (1, 1 + 2e-14), which are no multiples of each other. A line
 * still joins one group only, whichever order the three lines come in. */
static int groups_tolerance_chain(void)
{
    const double ends[][3] = {{0.0, 2e-14, 1e-14}, {0.0, 1e-14, 2e-14}};
    const int32_t expect[][2] = {{0, 2}, {0, 1}};
    const SpNumerics nm = sp_numerics_default();
    for (int k = 0; k < 2; ++k)
    {
        const int64_t start[] = {0, 2, 4, 6};
        const int32_t col[] = {0, 1, 0, 1, 0, 1};
        const double val[] = {1, 1 + ends[k][0], 1, 1 + ends[k][1],
                              1, 1 + ends[k][2]};
        const int32_t lines[] = {0, 1, 2};
        SpMatrix M;
        SpParallelGroups groups;
        CHECK(sp_matrix_from_csr(&M, 3, 2, start, col, val) == SP_OK);
        CHECK(sp_parallel_groups(&M, NULL, lines, 3, NULL, &nm, &groups) == SP_OK);
        CHECK(groups.count == 1 && groups.start[1] == 2);
        CHECK(groups.member[0] == expect[k][0] && groups.member[1] == expect[k][1]);
        sp_parallel_groups_free(&groups);
        sp_matrix_destroy(&M);
    }
    return 0;
}

/* ---- Through the public interface --------------------------------------- */

/* Options that leave the trivial rules and the parallel rules alone. */
static SpruceOptions *parallel_only(void)
{
    static const char *const others[] = {
        "rule_dual_fixing",           "rule_singleton_columns",
        "rule_doubleton_equations",   "rule_propagation",
        "rule_redundant_rows",        "relax_bounds",
        "remove_dependent_rows",      "rule_projection",
        "rule_doubleton_inequalities"};
    SpruceOptions *o = spruce_options_create(SPRUCE_PRESET_IPM);
    for (size_t k = 0; o && k < sizeof(others) / sizeof(others[0]); ++k)
        if (spruce_options_set(o, others[k], 0.0) != SPRUCE_OK)
        {
            spruce_options_free(o);
            return NULL;
        }
    return o;
}

/*   min -x0 - 2 x1 + x2
 *   row 0:  x0 + 2 x1 + x2 <= 4
 *   row 1: 2x0 + 4 x1 + 2x2 <= 6       (row 0 = 0.5 row 1: row 0 <= 3)
 *   row 2:  x0 + 2 x1 - x2 >= -2
 *   x0, x1 in [0, 2], x2 in [0, 5]. Column 1 = 2 column 0, cost -2 = 2 * -1. */
static int presolve_parallel(void)
{
    TestProblem t;
    const double A[] = {1, 2, 1, 2, 4, 2, 1, 2, -1};
    const double rl[] = {-INFINITY, -INFINITY, -2}, ru[] = {4, 6, INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {2, 2, 5}, c[] = {-1, -2, 1};
    test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
    SpruceOptions *o = parallel_only();
    SprucePresolver *p = NULL;
    CHECK(o && spruce_create(&t.p, o, &p) == SPRUCE_OK);
    spruce_options_free(o);
    CHECK(spruce_presolve(p) == SPRUCE_OK);
    const SpruceProblem *reduced = spruce_reduced(p);
    CHECK(reduced && reduced->n == 2 && reduced->A.rows == 2 && reduced->A.nnz == 4);
    CHECK(reduced->col_upper[0] == 6.0 && reduced->row_upper[0] == 3.0);
    /* Reduced: min -v + x2 s.t. v + x2 <= 3, v - x2 >= -2: v = 3, x2 = 0, y = (1,
     * 0), z = (0, -2). */
    const double xr[] = {3, 0}, yr[] = {1, 0}, zr[] = {0, -2};
    const SprucePointView view = {xr, yr, zr, NULL};
    double x[3], y[3], z[3];
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
    CHECK(x[0] == 0.0 && x[1] == 1.5 && y[0] == 0.0 && y[1] == 0.5);
    spruce_free(p);
    return 0;
}

/* Parallel rows that contradict each other: equalities with different sides, and
 * inequalities whose sides cross. */
static int presolve_infeasible(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 2, 2, 2};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    const double eq_lo[] = {1, 3}, eq_hi[] = {1, 3};
    const double in_lo[] = {5, -INFINITY}, in_hi[] = {INFINITY, 8};
    for (int k = 0; k < 2; ++k)
    {
        test_problem(&t, 2, 3, A, k ? in_lo : eq_lo, k ? in_hi : eq_hi, cl, cu, c);
        SprucePresolver *p = NULL;
        CHECK(spruce_create(&t.p, NULL, &p) == SPRUCE_OK);
        CHECK(spruce_presolve(p) == SPRUCE_INFEASIBLE && !spruce_reduced(p));
        spruce_free(p);
    }
    return 0;
}

/* ---- The index kept from run to run --------------------------------------- */

static bool test_row_eligible(const SpWorkspace *ws, int32_t i)
{
    return sp_ws_row_live(ws, i) && sp_ws_row_len(ws, i) > 0;
}

static bool test_column_eligible(const SpWorkspace *ws, int32_t j)
{
    return sp_ws_col_live(ws, j) && sp_ws_col_len(ws, j) > 0;
}

/* The same groups, each member with the pivot it has in M: the index's pivots of
 * lines it did not hash again are current. */
static bool same_groups(const SpMatrix *M, const SpParallelGroups *a,
                        const SpParallelGroups *b)
{
    if (a->count != b->count) return false;
    for (int64_t g = 0; g <= a->count && a->count > 0; ++g)
        if (a->start[g] != b->start[g]) return false;
    for (int64_t k = 0; a->count > 0 && k < a->start[a->count]; ++k)
        if (a->member[k] != b->member[k] || a->pivot[k] != b->pivot[k] ||
            a->pivot[k] != sp_parallel_pivot(M, a->member[k]))
            return false;
    return true;
}

static uint64_t next_state(uint64_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

/* The index kept in a state finds, run after run, the groups that hashing every
 * line finds, for rows and for columns with their costs: 400 rows of 60 columns,
 * drawn from three patterns at five offsets times 1, 2 or -1, then edited, a row
 * made a multiple of another or one entry changed, the edited rows and columns
 * being the candidates. Few candidates go through the index; on the first run, and
 * when they are many, every run of hashes is grouped. */
#define BIG_ROWS 400
#define BIG_COLS 60
static int index_incremental(void)
{
    static int64_t start[BIG_ROWS + 1];
    static int32_t col[BIG_ROWS * 4];
    static double val[BIG_ROWS * 4], rl[BIG_ROWS], ru[BIG_ROWS], cl[BIG_COLS],
        cu[BIG_COLS], c[BIG_COLS];
    const double pattern[3][4] = {{1, 2, 0.5, 1}, {3, 1, 1, -1}, {3, 0.5, 1, 1}};
    const double scale[3] = {1, 2, -1};
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    start[0] = 0;
    for (int32_t i = 0; i < BIG_ROWS; ++i)
    {
        const int p = (int) (next_state(&seed) % 3);
        const int32_t at = (int32_t) (next_state(&seed) % 5) * 12;
        const double times = scale[next_state(&seed) % 3];
        for (int32_t k = 0; k < 4; ++k)
        {
            col[4 * i + k] = at + 3 * k;
            val[4 * i + k] = times * pattern[p][k];
        }
        start[i + 1] = 4 * (i + 1);
        rl[i] = -INFINITY, ru[i] = 10;
    }
    for (int32_t j = 0; j < BIG_COLS; ++j)
        cl[j] = 0, cu[j] = 5, c[j] = (double) (j % 2);
    SpruceProblem problem = {0};
    problem.n = BIG_COLS;
    problem.A =
        (SpruceSparse) {BIG_ROWS, BIG_COLS, start[BIG_ROWS], start, col, val};
    problem.row_lower = rl, problem.row_upper = ru;
    problem.col_lower = cl, problem.col_upper = cu, problem.c = c;
    SpModel model;
    SpTape tape = {0};
    SpWorkspace *ws = NULL;
    const SpNumerics nm = sp_numerics_default();
    CHECK(sp_model_copy(&model, &problem) == SP_OK);
    CHECK(sp_ws_create(&ws, &model, &nm, &tape) == SP_OK);
    SpRuleState *rows_state = NULL, *cols_state = NULL;
    static int32_t all[BIG_ROWS];
    for (int32_t k = 0; k < BIG_ROWS; ++k) all[k] = k;
    int64_t found = 0;
    for (int round = 0; round < 300; ++round)
    {
        int32_t rows[BIG_COLS + 1], cols[BIG_COLS + 1];
        const int32_t *row_list = rows, *col_list = cols;
        int64_t n_rows = 0, n_cols = 0;
        if (round == 0 || round == 150)
        {
            row_list = col_list = all;
            n_rows = BIG_ROWS;
            n_cols = BIG_COLS;
        }
        else if (round % 2)
        {
            /* row i becomes a multiple of row k */
            const int32_t i = (int32_t) (next_state(&seed) % BIG_ROWS);
            const int32_t k = (int32_t) (next_state(&seed) % BIG_ROWS);
            const double times = scale[next_state(&seed) % 3];
            for (int32_t j = 0; j < BIG_COLS && i != k; ++j)
            {
                const double v = times * sp_ws_coef(ws, k, j);
                if (v == sp_ws_coef(ws, i, j)) continue;
                sp_ws_set_coef(ws, i, j, v);
                cols[n_cols++] = j;
            }
            rows[n_rows++] = i;
        }
        else
        {
            /* one entry changes */
            const int32_t i = (int32_t) (next_state(&seed) % BIG_ROWS);
            const int32_t j = (int32_t) (next_state(&seed) % BIG_COLS);
            sp_ws_set_coef(ws, i, j, (double) ((int) (next_state(&seed) % 5) - 2));
            rows[n_rows++] = i;
            cols[n_cols++] = j;
        }
        SpParallelGroups kept, fresh;
        CHECK(sp_parallel_find(ws, &ws->A, NULL, row_list, n_rows, test_row_eligible,
                               &rows_state, &kept) == SP_OK);
        CHECK(sp_parallel_find(ws, &ws->A, NULL, row_list, n_rows, test_row_eligible,
                               NULL, &fresh) == SP_OK);
        CHECK(same_groups(&ws->A, &kept, &fresh));
        found += kept.count;
        sp_parallel_groups_free(&kept);
        sp_parallel_groups_free(&fresh);
        CHECK(sp_parallel_find(ws, &ws->AT, ws->c, col_list, n_cols,
                               test_column_eligible, &cols_state, &kept) == SP_OK);
        CHECK(sp_parallel_find(ws, &ws->AT, ws->c, col_list, n_cols,
                               test_column_eligible, NULL, &fresh) == SP_OK);
        CHECK(same_groups(&ws->AT, &kept, &fresh));
        sp_parallel_groups_free(&kept);
        sp_parallel_groups_free(&fresh);
    }
    CHECK(found > 100);
    rows_state->release(rows_state);
    cols_state->release(cols_state);
    sp_ws_destroy(ws);
    sp_tape_free(&tape);
    sp_model_free(&model);
    return 0;
}

/* No index without an eligible candidate: a run handed none finds no group and
 * makes no state; the next, handed an eligible line, makes the index as a first
 * run does and finds the groups hashing every line finds. rows_candidates' rows,
 * 1 and 3 multiples of 0 and 2. */
static int index_lazy(void)
{
    Fixture f;
    const double A[] = {1, 1, 3, 3, 1, -1, -2, 2};
    const double rl[] = {-INFINITY, -INFINITY, -1, -1};
    const double ru[] = {4, 6, INFINITY, INFINITY};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {1, 1};
    test_problem(&f.t, 4, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    SpRuleState *state = NULL;
    SpParallelGroups kept, fresh;
    CHECK(sp_parallel_find(f.ws, &f.ws->A, NULL, NULL, 0, test_row_eligible, &state,
                           &kept) == SP_OK);
    CHECK(kept.count == 0 && state == NULL);
    const int32_t third[] = {2};
    CHECK(sp_parallel_find(f.ws, &f.ws->A, NULL, third, 1, test_row_eligible, &state,
                           &kept) == SP_OK);
    CHECK(sp_parallel_find(f.ws, &f.ws->A, NULL, third, 1, test_row_eligible, NULL,
                           &fresh) == SP_OK);
    CHECK(state != NULL && kept.count == 1 && same_groups(&f.ws->A, &kept, &fresh));
    sp_parallel_groups_free(&kept);
    sp_parallel_groups_free(&fresh);
    state->release(state);
    close_fixture(&f);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(rows_positive_ratio, failures);
    RUN(rows_negative_ratio, failures);
    RUN(rows_equality_kept, failures);
    RUN(rows_both_sides, failures);
    RUN(rows_equalities, failures);
    RUN(rows_not_parallel, failures);
    RUN(rows_checked_at_commit, failures);
    RUN(rows_candidates, failures);
    RUN(rows_snapping, failures);
    RUN(rows_unsorted, failures);
    RUN(columns_unsorted, failures);
    RUN(groups_many_lines, failures);
    RUN(groups_marked, failures);
    RUN(groups_entry_order, failures);
    RUN(groups_tolerance_chain, failures);
    RUN(presolve_parallel, failures);
    RUN(presolve_infeasible, failures);
    RUN(index_incremental, failures);
    RUN(index_lazy, failures);
    return failures != 0;
}
