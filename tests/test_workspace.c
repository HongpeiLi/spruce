/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "core/workspace.h"
#include "primitives/tape.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

/*   row 0:  x0 + 2 x1        <= 4
 *   row 1:  x0       -   x2  =  1
 *   row 2:       x1  + 3 x3  >= 2
 *   x0 in [0, 3], x1 in [0, inf), x2 free, x3 in [-1, 1]; Q couples x1 and x2. */
static void sample(TestProblem *t)
{
    const double A[] = {1, 2, 0, 0, 1, 0, -1, 0, 0, 1, 0, 3};
    const double row_lo[] = {-INFINITY, 1, 2}, row_hi[] = {4, 1, INFINITY};
    const double col_lo[] = {0, 0, -INFINITY, -1},
                 col_hi[] = {3, INFINITY, INFINITY, 1};
    const double c[] = {1, -1, 0, 2};
    test_problem(t, 3, 4, A, row_lo, row_hi, col_lo, col_hi, c);
    const double Q[] = {0, 0, 0, 0, 0, 2, 1, 0, 0, 1, 4, 0, 0, 0, 0, 0};
    test_quadratic(t, Q);
}

typedef struct
{
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
} Fixture;

static int open_fixture(Fixture *f, const PreFOSProblem *p)
{
    memset(f, 0, sizeof(*f));
    const PfNumerics nm = pf_numerics_default();
    CHECK(pf_model_copy(&f->model, p) == PF_OK);
    CHECK(pf_ws_create(&f->ws, &f->model, &nm, &f->tape) == PF_OK);
    return 0;
}

static void close_fixture(Fixture *f)
{
    pf_ws_destroy(f->ws);
    pf_tape_free(&f->tape);
    pf_model_free(&f->model);
}

static int construction(void)
{
    TestProblem t;
    Fixture f;
    sample(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    PfWorkspace *ws = f.ws;
    CHECK(pf_ws_check(ws));
    CHECK(ws->row_tag[1] & PF_ROW_EQ);
    CHECK((ws->row_tag[0] & PF_ROW_LOWER_INF) &&
          (ws->row_tag[2] & PF_ROW_UPPER_INF));
    /* Row 0 over x0 in [0, 3], x1 in [0, inf): min 0, max infinite through x1. */
    CHECK(pf_ws_min_activity(ws, 0) == 0.0 && pf_ws_max_activity(ws, 0) == INFINITY);
    CHECK(pf_ws_max_activity_without(ws, 0, 1, 2.0) == 3.0);
    /* x0: row 0 (upper side) blocks increases, row 1 (equality) both directions. */
    CHECK(ws->locks[0].up == 2 && ws->locks[0].down == 1);
    CHECK((ws->col_tag[1] & PF_COL_IN_Q) && (ws->col_tag[2] & PF_COL_IN_Q));
    CHECK(!(ws->col_tag[0] & PF_COL_IN_Q) && pf_col_linear(ws->col_tag[0]));
    CHECK(pf_matrix_get(&ws->Q, 2, 1) == 1.0 && pf_matrix_get(&ws->Q, 1, 2) == 1.0);
    close_fixture(&f);
    return 0;
}

static int maintenance(void)
{
    TestProblem t;
    Fixture f;
    sample(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    PfWorkspace *ws = f.ws;
    pf_ws_set_bound(ws, 1, PF_UPPER, 5.0);
    CHECK(pf_ws_check(ws) && pf_ws_max_activity(ws, 0) == 13.0);
    pf_ws_set_side(ws, 1, PF_LOWER, -INFINITY);
    CHECK(pf_ws_check(ws) && !(ws->row_tag[1] & PF_ROW_EQ) &&
          ws->locks[0].down == 0);
    pf_ws_set_coef(ws, 2, 0, 4.0);
    CHECK(pf_ws_check(ws) && pf_ws_row_len(ws, 2) == 3 && pf_ws_col_len(ws, 0) == 3);
    pf_ws_set_coef(ws, 2, 0, 0.0);
    CHECK(pf_ws_check(ws) && pf_ws_row_len(ws, 2) == 2);
    const int32_t rows[] = {1, 1};
    pf_ws_remove_rows(ws, rows, 2);
    CHECK(pf_ws_check(ws) && ws->live_rows == 2 && pf_ws_col_len(ws, 2) == 0);
    const int32_t cols[] = {2};
    pf_ws_remove_cols(ws, cols, 1, PF_COL_FIXED);
    CHECK(pf_ws_check(ws) && ws->live_cols == 3);
    CHECK(pf_matrix_len(&ws->Q, 1) == 1 &&
          (ws->col_tag[1] & PF_COL_IN_Q)); /* Q11 remains */
    PfModel reduced;
    int32_t *col_of, *row_of;
    CHECK(pf_ws_emit(ws, &reduced, &col_of, &row_of) == PF_OK);
    CHECK(reduced.n == 3 && reduced.m == 2 && col_of[2] == 3 && row_of[1] == 2);
    CHECK(reduced.Q.nnz == 1 && reduced.Q.col[0] == 1 && reduced.Q.val[0] == 2.0);
    CHECK(reduced.A.nnz == 4 && reduced.A.row_start[1] == 2);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    close_fixture(&f);
    return 0;
}

static int combine_rows(void)
{
    TestProblem t;
    Fixture f;
    sample(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    PfWorkspace *ws = f.ws;
    /* row 0 - row 1 eliminates x0: 2 x1 + x2. */
    pf_ws_combine_rows(ws, 0, -1.0, 1, 0);
    CHECK(pf_ws_check(ws) && pf_ws_row_len(ws, 0) == 2);
    CHECK(pf_matrix_get(&ws->A, 0, 1) == 2.0 && pf_matrix_get(&ws->A, 0, 2) == 1.0);
    CHECK(pf_ws_col_len(ws, 0) == 1 && pf_ws_col_len(ws, 2) == 2);
    /* row 2 - 0.5 row 0 cancels x1 to rounding residue and adds x2. */
    pf_ws_combine_rows(ws, 2, -0.5, 0, -1);
    CHECK(pf_ws_check(ws) && pf_matrix_get(&ws->A, 2, 1) == 0.0);
    CHECK(pf_matrix_get(&ws->A, 2, 2) == -0.5 && pf_matrix_get(&ws->A, 2, 3) == 3.0);
    close_fixture(&f);
    return 0;
}

static int change_stream(void)
{
    TestProblem t;
    Fixture f;
    sample(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    PfWorkspace *ws = f.ws;
    const int64_t cursor = pf_changes_end(&ws->changes);
    pf_ws_set_bound(ws, 0, PF_LOWER, 1.0);
    pf_ws_set_bound(ws, 0, PF_UPPER, 2.0);
    PfIntVec rows = {0}, cols = {0};
    CHECK(pf_changes_collect(&ws->changes, cursor, PF_CHANGE(PF_COL_BOUNDS), &rows,
                             &cols, ws->mark_row, ws->mark_col) == PF_OK);
    CHECK(rows.count == 0 && cols.count == 1 && cols.data[0] == 0);
    cols.count = 0;
    CHECK(pf_changes_collect(&ws->changes, cursor, PF_CHANGE(PF_ROW_ACTIVITY), &rows,
                             &cols, ws->mark_row, ws->mark_col) == PF_OK);
    CHECK(rows.count == 2 && cols.count == 0); /* rows 0 and 1, each once */
    pf_changes_truncate(&ws->changes, pf_changes_end(&ws->changes));
    CHECK(ws->changes.count == 0);
    pf_int_free(&rows);
    pf_int_free(&cols);
    close_fixture(&f);
    return 0;
}

static int model_validation(void)
{
    TestProblem t;
    PfModel model;
    sample(&t);
    /* A nonnegative cone becomes zero lower bounds. */
    const int32_t members[] = {2};
    const PreFOSCone nonnegative = {PREFOS_NONNEGATIVE, 1, 0, 0.0, members};
    t.p.n_cones = 1;
    t.p.cones = &nonnegative;
    CHECK(pf_model_copy(&model, &t.p) == PF_OK);
    CHECK(model.n_cones == 0 && model.col_lo[2] == 0.0);
    pf_model_free(&model);
    /* A second-order cone needs free columns. */
    const int32_t soc_members[] = {0, 2};
    const PreFOSCone soc = {PREFOS_SOC, 2, 0, 0.0, soc_members};
    t.p.cones = &soc;
    CHECK(pf_model_copy(&model, &t.p) == PF_INVALID);
    t.p.n_cones = 0;
    /* Q must be an upper triangle. */
    sample(&t);
    const double lower[] = {0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 4, 0, 0, 0, 0, 0};
    test_csr(4, 4, lower, t.q_start, t.q_col, t.q_val);
    t.p.Q.nnz = t.q_start[4];
    CHECK(pf_model_copy(&model, &t.p) == PF_INVALID);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(construction, failures);
    RUN(maintenance, failures);
    RUN(combine_rows, failures);
    RUN(change_stream, failures);
    RUN(model_validation, failures);
    return failures != 0;
}
