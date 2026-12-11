/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Snapshots of rows on the tape: the records that need a row while it is unchanged
 * share one snapshot, a change of the row makes the next record take a new one, a
 * record keeps its own copy of a row its primitive removes or rewrites, and recovery
 * reads each record's own. Every case is solved by hand on the reduced problem, and
 * the recovered point must satisfy the KKT conditions of the original problem. */

#include "primitives/primitives.h"
#include "recover/recover.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

typedef struct
{
    TestProblem t;
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
    double x[T_MAX], y[T_MAX], z[T_MAX];
} Fixture;

static int open_fixture(Fixture *f)
{
    const PfNumerics nm = pf_numerics_default();
    memset(&f->tape, 0, sizeof(f->tape));
    CHECK(pf_model_copy(&f->model, &f->t.p) == PF_OK);
    CHECK(pf_ws_create(&f->ws, &f->model, &nm, &f->tape) == PF_OK);
    return 0;
}

static void close_fixture(Fixture *f)
{
    pf_ws_destroy(f->ws);
    pf_tape_free(&f->tape);
    pf_model_free(&f->model);
}

/* Recovers a primal-dual point of the original problem from one of the current
 * workspace, given in reduced numbering, and returns its KKT violation. */
static double recover(Fixture *f, const double *x, const double *y, const double *z)
{
    PfModel reduced;
    int32_t *col_of, *row_of;
    if (pf_ws_emit(f->ws, &reduced, &col_of, &row_of) != PF_OK) return INFINITY;
    memset(f->x, 0, sizeof(f->x));
    memset(f->y, 0, sizeof(f->y));
    memset(f->z, 0, sizeof(f->z));
    for (int32_t k = 0; k < reduced.n; ++k)
    {
        f->x[col_of[k]] = x[k];
        f->z[col_of[k]] = z[k];
    }
    for (int32_t r = 0; r < reduced.m; ++r) f->y[row_of[r]] = y[r];
    PfRecoverState state = {PREFOS_PRIMAL_DUAL, 1e-9, f->x, f->y, f->z};
    const PfStatus status = pf_replay(&f->tape, &state, false);
    pf_derive_z(&f->model, PREFOS_PRIMAL_DUAL, f->x, f->y, NULL, f->z);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    return status == PF_OK ? test_kkt(&f->t.p, f->x, f->y, f->z) : INFINITY;
}

/* The snapshot that entry k of record r refers to. */
static PfLine line_of(const Fixture *f, int64_t r, int64_t k)
{
    const PfRecord record = pf_tape_record(&f->tape, r);
    return pf_record_line(&record, record.idx[k]);
}

/* The coefficient of column j in a snapshot, in whatever order it holds the row. */
static double coef_in(PfLine row, int32_t j)
{
    for (int64_t k = 0; k < row.len; ++k)
        if (row.idx[k] == j) return row.val[k];
    return 0.0;
}

/* Bound records keep the snapshot in entry 3. */
static int32_t snapshot_of_bound(const Fixture *f, int64_t r)
{
    return pf_tape_record(&f->tape, r).idx[3];
}

/* One row proves a bound on each of its columns; the records share its snapshot.
 *   min -3 x0 - x1 - x2 - x3  s.t.  x0 + x1 + x2 + x3 <= 4,  x in [0, 10].
 * Reduced: the bounds become [0, 4]; x = (4, 0, 0, 0) with y = 1 leaves z0 = 2 on
 * the bound of x0, which recovery moves to the row through the shared snapshot. */
static int shared_by_bounds(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1};
    const double rl[] = {-INFINITY}, ru[] = {4};
    const double cl[] = {0, 0, 0, 0}, cu[] = {10, 10, 10, 10};
    const double c[] = {-3, -1, -1, -1};
    test_problem(&f.t, 1, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(f.tape.cache == NULL && f.ws->changes.subscribers == 0);
    for (int32_t j = 0; j < 4; ++j)
        CHECK(pf_bound(f.ws, j, PF_UPPER, 4.0, 0) == PF_OK);
    CHECK(f.tape.count == 4 && f.tape.size == 16 && f.tape.snapshots.count == 1);
    CHECK(f.tape.cache != NULL && f.ws->changes.subscribers == 1);
    for (int64_t r = 0; r < 4; ++r) CHECK(snapshot_of_bound(&f, r) == 0);
    const PfLine row = line_of(&f, 0, 3);
    CHECK(row.len == 4 && f.tape.snapshots.size == 4);
    for (int32_t j = 0; j < 4; ++j) CHECK(coef_in(row, j) == 1.0);
    /* A relaxation needs no row and takes no snapshot. */
    CHECK(pf_bound(f.ws, 1, PF_UPPER, 10.0, 0) == PF_OK);
    CHECK(f.tape.count == 5 && pf_tape_record(&f.tape, 4).len == 3);
    CHECK(f.tape.snapshots.count == 1);
    const double x[] = {4, 0, 0, 0}, y[] = {1}, z[] = {2, 0, 0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 3.0 && f.z[0] == 0.0 && f.z[1] == -2.0);
    close_fixture(&f);
    return 0;
}

/* A row that changes between two records gets a new snapshot, and recovery reads
 * the snapshot of each record; with the stale one, z2 would miss the normal of
 * row 0 and the transfer of the bound of x2 would leave stationarity broken.
 *   row 0:  x0 + x1       <= 4
 *   row 1:       x1 - x2  =  0
 *   row 2:          - x2  <= -1
 *   min -2 x0 + x2,  x in [0, 10].
 * Row 0 proves x0 <= 4 (snapshot 0), row 2 proves x2 >= 1 (snapshot 1), and
 * x1 = x2 is substituted through row 1, which goes, its copy in the record, and
 * turns row 0 into x0 + x2 <= 4. Row 0 then proves x0 <= 3 from its new entries
 * (snapshot 2). Reduced: x0 + x2 <= 4, -x2 <= -1, x0 in [0, 3], x2 in [1, 10],
 * solved by x = (3, 1), y = 0, z = (2, -1). */
static int new_snapshot_after_change(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 0, 1, -1, 0, 0, -1};
    const double rl[] = {-INFINITY, 0, -INFINITY}, ru[] = {4, 0, -1};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {-2, 0, 1};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 4.0, 0) == PF_OK);
    CHECK(pf_bound(f.ws, 2, PF_LOWER, 1.0, 2) == PF_OK);
    CHECK(pf_substitute(f.ws, 1, 1, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.tape.snapshots.count == 2);
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 3.0, 0) == PF_OK);
    CHECK(f.tape.count == 4 && f.tape.snapshots.count == 3);
    CHECK(snapshot_of_bound(&f, 0) == 0 && snapshot_of_bound(&f, 3) == 2);
    const PfLine before = line_of(&f, 0, 3), after = line_of(&f, 3, 3);
    CHECK(before.len == 2 && coef_in(before, 0) == 1.0 && coef_in(before, 1) == 1.0);
    CHECK(after.len == 2 && coef_in(after, 0) == 1.0 && coef_in(after, 2) == 1.0);
    const double x[] = {3, 1}, y[] = {0, 0}, z[] = {2, -1};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[1] == 1.0 && f.y[0] == 2.0 && f.y[1] == -2.0 && f.y[2] == 3.0);
    close_fixture(&f);
    return 0;
}

/* A change of one row leaves the snapshots of the others in use.
 *   row 0:  x0 + x1           <= 4
 *   row 1:  x0      + x2 + x3 <= 6
 *   min -3 x0 - x1 - x3,  x0, x1 in [0, 10], x2 = 2, x3 in [1, 10].
 * Row 0 proves x1 <= 4 (snapshot 0), row 1 proves x3 <= 4 (snapshot 1). Fixing x2,
 * whose record copies its column, changes row 1 alone, to x0 + x3 <= 4: row 0 proves
 * x0 <= 4 with snapshot 0 again,
 * and row 1 proves x0 <= 3 with a new snapshot, 2. Reduced: x0 + x1 <= 4,
 * x0 + x3 <= 4, x0 in [0, 3], x1 in [0, 4], x3 in [1, 4], solved by x = (3, 1, 1),
 * y = (1, 1), z = (1, 0, 0). */
static int other_rows_keep_theirs(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 0, 1, 0, 1, 1};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {4, 6};
    const double cl[] = {0, 0, 2, 1}, cu[] = {10, 10, 2, 10}, c[] = {-3, -1, 0, -1};
    test_problem(&f.t, 2, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_bound(f.ws, 1, PF_UPPER, 4.0, 0) == PF_OK);
    CHECK(pf_bound(f.ws, 3, PF_UPPER, 4.0, 1) == PF_OK);
    CHECK(pf_fix(f.ws, 2, 2.0, PF_FIX_BOUNDS) == PF_OK);
    CHECK(f.tape.snapshots.count == 2);
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 4.0, 0) == PF_OK);
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 3.0, 1) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.tape.count == 5 && f.tape.snapshots.count == 3);
    CHECK(snapshot_of_bound(&f, 0) == 0 && snapshot_of_bound(&f, 1) == 1);
    CHECK(snapshot_of_bound(&f, 3) == 0 && snapshot_of_bound(&f, 4) == 2);
    CHECK(line_of(&f, 1, 3).len == 3 && coef_in(line_of(&f, 1, 3), 2) == 1.0);
    CHECK(line_of(&f, 4, 3).len == 2 && coef_in(line_of(&f, 4, 3), 2) == 0.0);
    const double x[] = {3, 1, 1}, y[] = {1, 1}, z[] = {1, 0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 1.0 && f.y[1] == 2.0 && f.z[2] == -2.0 && f.z[3] == -1.0);
    close_fixture(&f);
    return 0;
}

/* A row rewritten after it proved a bound: the substitution copies the row and the
 * column into its record, and the bound's snapshot keeps the row as it was.
 *   min -3 x0 - 2 x1 + x2  s.t.  x0 + x1 + x2 = 4,  x in [0, 10].
 * Row 0 proves x0 <= 4; x2, a singleton column, is substituted through it, and the
 * row stays as x0 + x1 in [-6, 4] with costs (-4, -3). Reduced: x = (4, 0), y = 3,
 * z = (1, 0): the normal of x0 lies on its tightened bound, and recovery moves it to
 * row 0 through the snapshot, which still holds x2. */
static int rewritten_row(void)
{
    Fixture f;
    const double A[] = {1, 1, 1};
    const double rl[] = {4}, ru[] = {4};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {-3, -2, 1};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 4.0, 0) == PF_OK);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.tape.count == 2 && f.tape.snapshots.count == 1);
    const PfRecord sub = pf_tape_record(&f.tape, 1);
    CHECK(sub.kind == PF_REC_SUBSTITUTE && sub.len == 10); /* header, x0 and x1 */
    CHECK(line_of(&f, 0, 3).len == 3 && coef_in(line_of(&f, 0, 3), 2) == 1.0);
    CHECK(f.ws->c[0] == -4.0 && f.ws->c[1] == -3.0 && f.ws->row_lo[0] == -6.0);
    const double x[] = {4, 0}, y[] = {3}, z[] = {1, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[2] == 0.0 && f.y[0] == 3.0 && f.z[0] == 0.0 && f.z[2] == -4.0);
    close_fixture(&f);
    return 0;
}

/* A row removed after it proved a bound: the column moved to infinity takes the row,
 * and its record copies it.
 *   min -x0  s.t.  x0 + x1 >= 2,  x0 in [0, 1],  x1 >= 0.
 * Row 0 proves x1 >= 1; nothing stops x1 upwards, so it goes with the row. Reduced:
 * x0 in [0, 1] alone, x0 = 1 with z0 = 1; recovery sets x1 = max(1, 2 - 1). */
static int removed_row(void)
{
    Fixture f;
    const double A[] = {1, 1};
    const double rl[] = {2}, ru[] = {INFINITY};
    const double cl[] = {0, 0}, cu[] = {1, INFINITY}, c[] = {-1, 0};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_bound(f.ws, 1, PF_LOWER, 1.0, 0) == PF_OK);
    CHECK(pf_fix_at_infinity(f.ws, 1, PF_UPPER) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 0 && f.ws->live_cols == 1);
    const PfRecord moved = pf_tape_record(&f.tape, 1);
    CHECK(moved.len == 5 && moved.idx[2] == 0 && moved.idx[3] == 1);
    CHECK(f.tape.snapshots.count == 1 && line_of(&f, 0, 3).len == 2);
    double y[1] = {0};
    const double x[] = {1}, z[] = {1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.x[1] == 1.0 && f.y[0] == 0.0);
    close_fixture(&f);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(shared_by_bounds, failures);
    RUN(new_snapshot_after_change, failures);
    RUN(other_rows_keep_theirs, failures);
    RUN(rewritten_row, failures);
    RUN(removed_row, failures);
    return failures != 0;
}
