/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "core/maintain.h"
#include "core/workspace.h"
#include "primitives/tape.h"
#include "schedule/rule.h"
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
    SpModel model;
    SpTape tape;
    SpWorkspace *ws;
} Fixture;

static int open_fixture(Fixture *f, const SpruceProblem *p)
{
    memset(f, 0, sizeof(*f));
    const SpNumerics nm = sp_numerics_default();
    CHECK(sp_model_copy(&f->model, p) == SP_OK);
    CHECK(sp_ws_create(&f->ws, &f->model, &nm, &f->tape) == SP_OK);
    return 0;
}

static void close_fixture(Fixture *f)
{
    sp_ws_destroy(f->ws);
    sp_tape_free(&f->tape);
    sp_model_free(&f->model);
}

/* Whether the activities of the creation pass are those of sp_activity_exact, to
 * the bit. */
static bool activities_exact(const SpWorkspace *ws)
{
    for (int32_t i = 0; i < ws->m; ++i)
    {
        const SpActivity exact = sp_activity_exact(ws, i), have = ws->act[i];
        if (memcmp(&exact.min, &have.min, sizeof(double)) != 0 ||
            memcmp(&exact.max, &have.max, sizeof(double)) != 0 ||
            exact.inf_min != have.inf_min || exact.inf_max != have.inf_max)
            return false;
    }
    return true;
}

/* Emitted before any reduction, the workspace gives its model back. */
static int emits_model(const SpWorkspace *ws, const SpModel *model)
{
    SpModel same;
    int32_t *col_of, *row_of;
    CHECK(sp_ws_emit(ws, &same, &col_of, &row_of) == SP_OK);
    const SpCsr *A = &model->A, *Q = &model->Q;
    CHECK(same.n == model->n && same.m == model->m && same.A.nnz == A->nnz &&
          same.Q.nnz == Q->nnz && same.Q.rows == Q->rows);
    CHECK(!memcmp(same.A.row_start, A->row_start,
                  (size_t) (A->rows + 1) * sizeof(int64_t)) &&
          !memcmp(same.A.col, A->col, (size_t) A->nnz * sizeof(int32_t)) &&
          !memcmp(same.A.val, A->val, (size_t) A->nnz * sizeof(double)));
    CHECK(Q->rows == 0 ||
          (!memcmp(same.Q.row_start, Q->row_start,
                   (size_t) (Q->rows + 1) * sizeof(int64_t)) &&
           !memcmp(same.Q.col, Q->col, (size_t) Q->nnz * sizeof(int32_t)) &&
           !memcmp(same.Q.val, Q->val, (size_t) Q->nnz * sizeof(double))));
    for (int32_t j = 0; j < model->n; ++j)
        CHECK(col_of[j] == j && same.col_lo[j] == model->col_lo[j] &&
              same.col_hi[j] == model->col_hi[j] && same.c[j] == model->c[j]);
    for (int32_t i = 0; i < model->m; ++i)
        CHECK(row_of[i] == i && same.row_lo[i] == model->row_lo[i] &&
              same.row_hi[i] == model->row_hi[i]);
    sp_model_free(&same);
    free(col_of);
    free(row_of);
    return 0;
}

static int construction(void)
{
    TestProblem t;
    Fixture f;
    sample(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    SpWorkspace *ws = f.ws;
    CHECK(sp_ws_check(ws));
    CHECK(ws->row_tag[1] & SP_ROW_EQ);
    CHECK((ws->row_tag[0] & SP_ROW_LOWER_INF) &&
          (ws->row_tag[2] & SP_ROW_UPPER_INF));
    /* Row 0 over x0 in [0, 3], x1 in [0, inf): min 0, max infinite through x1. */
    CHECK(sp_ws_min_activity(ws, 0) == 0.0 && sp_ws_max_activity(ws, 0) == INFINITY);
    CHECK(sp_ws_max_activity_without(ws, 0, 1, 2.0) == 3.0);
    /* x0: row 0 (upper side) blocks increases, row 1 (equality) both directions. */
    CHECK(ws->locks[0].up == 2 && ws->locks[0].down == 1);
    CHECK((ws->col_tag[1] & SP_COL_IN_Q) && (ws->col_tag[2] & SP_COL_IN_Q));
    CHECK(!(ws->col_tag[0] & SP_COL_IN_Q) && sp_col_linear(ws->col_tag[0]));
    CHECK(sp_ws_quad(ws, 2, 1) == 1.0 && sp_ws_quad(ws, 1, 2) == 1.0);
    CHECK(activities_exact(ws) && emits_model(ws, &f.model) == 0);
    close_fixture(&f);
    /* Sums that round, and infinite and huge bounds on either side. */
    const double A[] = {0.1, 0.2, -0.3, 1e-3, 1e5, -0.7, 0, 3, 1.0 / 3, 0, 0.7, -1};
    const double row_lo[] = {-INFINITY, 1, -2}, row_hi[] = {4, 1, INFINITY};
    const double col_lo[] = {-1.5, -INFINITY, -1e9, 0.1},
                 col_hi[] = {2.25, 7, 0.3, 1e9};
    const double c[] = {1, 0, -1, 0};
    test_problem(&t, 3, 4, A, row_lo, row_hi, col_lo, col_hi, c);
    CHECK(open_fixture(&f, &t.p) == 0);
    CHECK(sp_ws_check(f.ws) && activities_exact(f.ws));
    CHECK(f.ws->act[0].inf_min == 1 && f.ws->act[0].inf_max == 2);
    CHECK(emits_model(f.ws, &f.model) == 0);
    close_fixture(&f);
    return 0;
}

static int maintenance(void)
{
    TestProblem t;
    Fixture f;
    sample(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    SpWorkspace *ws = f.ws;
    sp_ws_set_bound(ws, 1, SP_UPPER, 5.0);
    CHECK(sp_ws_check(ws) && sp_ws_max_activity(ws, 0) == 13.0);
    sp_ws_set_side(ws, 1, SP_LOWER, -INFINITY);
    CHECK(sp_ws_check(ws) && !(ws->row_tag[1] & SP_ROW_EQ) &&
          ws->locks[0].down == 0);
    sp_ws_set_coef(ws, 2, 0, 4.0);
    CHECK(sp_ws_check(ws) && sp_ws_row_len(ws, 2) == 3 && sp_ws_col_len(ws, 0) == 3);
    sp_ws_set_coef(ws, 2, 0, 0.0);
    CHECK(sp_ws_check(ws) && sp_ws_row_len(ws, 2) == 2);
    sp_ws_remove_row(ws, 1);
    sp_ws_remove_row(ws, 1); /* removing a removed line changes nothing */
    CHECK(sp_ws_check(ws) && ws->live_rows == 2 && sp_ws_col_len(ws, 2) == 0);
    sp_ws_remove_col(ws, 2, SP_COL_FIXED);
    sp_ws_remove_col(ws, 2, SP_COL_FIXED);
    CHECK(sp_ws_check(ws) && ws->live_cols == 3);
    CHECK(sp_matrix_len(&ws->Q, 1) == 1 &&
          (ws->col_tag[1] & SP_COL_IN_Q)); /* Q11 remains */
    SpModel reduced;
    int32_t *col_of, *row_of;
    CHECK(sp_ws_emit(ws, &reduced, &col_of, &row_of) == SP_OK);
    CHECK(reduced.n == 3 && reduced.m == 2 && col_of[2] == 3 && row_of[1] == 2);
    CHECK(reduced.Q.nnz == 1 && reduced.Q.col[0] == 1 && reduced.Q.val[0] == 2.0);
    CHECK(reduced.A.nnz == 4 && reduced.A.row_start[1] == 2);
    sp_model_free(&reduced);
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
    SpWorkspace *ws = f.ws;
    /* row 0 - row 1 eliminates x0: 2 x1 + x2. */
    sp_ws_combine_rows(ws, 0, -1.0, 1, 0);
    CHECK(sp_ws_check(ws) && sp_ws_row_len(ws, 0) == 2);
    CHECK(sp_ws_coef(ws, 0, 1) == 2.0 && sp_ws_coef(ws, 0, 2) == 1.0);
    CHECK(sp_ws_col_len(ws, 0) == 1 && sp_ws_col_len(ws, 2) == 2);
    /* row 2 - 0.5 row 0 cancels x1 to rounding residue and adds x2. */
    sp_ws_combine_rows(ws, 2, -0.5, 0, -1);
    CHECK(sp_ws_check(ws) && sp_ws_coef(ws, 2, 1) == 0.0);
    CHECK(sp_ws_coef(ws, 2, 2) == -0.5 && sp_ws_coef(ws, 2, 3) == 3.0);
    close_fixture(&f);
    return 0;
}

/* ---- Combining rows ----------------------------------------------------- */

/* Row i holds exactly the entries (cols[k], vals[k]), in any order, compared bit for
 * bit. */
static bool row_is(const SpWorkspace *ws, int32_t i, int64_t len,
                   const int32_t *cols, const double *vals)
{
    if (sp_ws_row_len(ws, i) != len) return false;
    for (int64_t k = 0; k < len; ++k)
        if (sp_ws_coef(ws, i, cols[k]) != vals[k]) return false;
    return true;
}

/* The activity of row i against an exact recomputation: the same infinite
 * contributions, and finite parts within `tol` relative to their size. */
static bool activity_close(const SpWorkspace *ws, int32_t i, double tol)
{
    const SpActivity have = ws->act[i], exact = sp_activity_exact(ws, i);
    const double size = 1.0 + fabs(exact.min) + fabs(exact.max);
    return have.inf_min == exact.inf_min && have.inf_max == exact.inf_max &&
           fabs(have.min - exact.min) <= tol * size &&
           fabs(have.max - exact.max) <= tol * size;
}

/* The locks recomputed from the rows of A. */
static bool locks_recomputed(const SpWorkspace *ws)
{
    for (int32_t j = 0; j < ws->n; ++j)
    {
        SpLocks want = {0, 0};
        for (int32_t i = 0; i < ws->m; ++i)
        {
            const double a = sp_ws_coef(ws, i, j);
            if (a != 0.0) sp_lock_update(&want, a, ws->row_tag[i], +1);
        }
        if (want.up != ws->locks[j].up || want.down != ws->locks[j].down)
            return false;
    }
    return true;
}

/* Subscribes to each kind of change alone, subscriber k to kind k, and then to the
 * kinds of each rule. */
static void subscribe(SpWorkspace *ws)
{
    for (int32_t kind = 0; kind < SP_CHANGE_KINDS; ++kind)
        sp_changes_subscribe(&ws->changes, SP_CHANGE(kind));
    int32_t n_rules;
    const SpRule *const *rules = sp_rules(&n_rules);
    for (int32_t r = 0; r < n_rules; ++r)
        sp_changes_subscribe(&ws->changes, sp_rule_watches(rules[r]));
}

static bool same_ids(const SpIntVec *v, const int32_t *ids, int64_t count)
{
    return v->count == count &&
           (count == 0 ||
            memcmp(v->data, ids, (size_t) count * sizeof(int32_t)) == 0);
}

/* What the subscribers to single kinds receive from a combination into row
 * `target` whose changed columns are `changed`, in the order of the source's
 * entries, of which the first `structural` gained or lost their entry: the target
 * and these columns in the kinds they changed in, and nothing else. */
static bool combine_events(SpWorkspace *ws, int32_t target, const int32_t *changed,
                           int count, int structural)
{
    bool ok = true;
    for (int32_t kind = 0; kind < SP_CHANGE_KINDS; ++kind)
    {
        SpIntVec rows = {0}, cols = {0};
        sp_changes_take(&ws->changes, kind, &rows, &cols);
        const bool row =
            kind == SP_ROW_SIZE || kind == SP_ROW_COEFS || kind == SP_ROW_ACTIVITY;
        ok = ok && same_ids(&rows, &target, row ? 1 : 0) &&
             same_ids(&cols, changed,
                      kind == SP_COL_LOCKS  ? count
                      : kind == SP_COL_SIZE ? structural
                                            : 0);
        sp_int_free(&rows);
        sp_int_free(&cols);
    }
    return ok;
}

/*   row 0:  x0 + 2 x1 + 3 x2 + x4 - x5 + 3 x6 + 0.3 x7 + 4 x9 <= 10   (target)
 *   row 1:  x0 + 2 x8 = 3
 *   row 2:  2 x1 + 3 x2 = 1
 *   row 3:  x3 - x6 - 0.1 x7 in [-1, 1]
 *   row 4:  0.5 x5 >= 0
 * Bounds of every kind: finite, infinite on either side, free, and huge (x5). */
static void short_sources(TestProblem *t)
{
    double A[5 * 10] = {0};
    const int32_t cols0[] = {0, 1, 2, 4, 5, 6, 7, 9};
    const double vals0[] = {1, 2, 3, 1, -1, 3, 0.3, 4};
    for (int k = 0; k < 8; ++k) A[cols0[k]] = vals0[k];
    A[10 + 0] = 1, A[10 + 8] = 2;
    A[20 + 1] = 2, A[20 + 2] = 3;
    A[30 + 3] = 1, A[30 + 6] = -1, A[30 + 7] = -0.1;
    A[40 + 5] = 0.5;
    const double row_lo[] = {-INFINITY, 3, 1, -1, 0},
                 row_hi[] = {10, 3, 1, 1, INFINITY};
    const double col_lo[] = {0, -1, 0, -INFINITY, -2, 0, 1, 0, -INFINITY, 0};
    const double col_hi[] = {1, 2, INFINITY, INFINITY, 0, 1e9, 3, 4, 5, 10};
    const double c[10] = {0};
    test_problem(t, 5, 10, A, row_lo, row_hi, col_lo, col_hi, c);
}

/* Checks after a combination into row 0, with the updates of its activity so far:
 * one per changed entry. */
static int after_short(const SpWorkspace *ws, int32_t updates)
{
    CHECK(sp_ws_check(ws) && ws->failed == SP_OK);
    CHECK(activity_close(ws, 0, 1e-12) && ws->act[0].updates == updates);
    CHECK(locks_recomputed(ws));
    return 0;
}

/* Combinations into row 0 that find its entries through the shorter line (by_map
 * false) or through a position map. */
static int combine_short_by(bool by_map)
{
    TestProblem t;
    Fixture f;
    short_sources(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    SpWorkspace *ws = f.ws;
    subscribe(ws);
    /* Row 0 - row 1: x0 goes and x8, which row 0 lacks, comes in. The other columns
     * of row 0 are not reported. */
    sp_ws_combine_with(ws, 0, -1.0, 1, 0, by_map);
    const int32_t c1[] = {1, 2, 4, 5, 6, 7, 8, 9};
    const double v1[] = {2, 3, 1, -1, 3, 0.3, -2, 4};
    CHECK(row_is(ws, 0, 8, c1, v1) && after_short(ws, 2) == 0);
    CHECK(sp_ws_col_len(ws, 0) == 1 && sp_ws_col_len(ws, 8) == 2);
    const int32_t changed1[] = {0, 8};
    CHECK(combine_events(ws, 0, changed1, 2, 2));
    /* Infinite contributions: x5 (huge upper bound, negative coefficient) to the
     * minimum, x2 and x8 (no lower bound, negative coefficient) to the maximum. */
    CHECK(ws->act[0].inf_min == 1 && ws->act[0].inf_max == 2);
    /* Row 0 - row 2: row 0 holds both columns; x1 goes and x2 cancels exactly. */
    sp_ws_combine_with(ws, 0, -1.0, 2, 1, by_map);
    const int32_t c2[] = {4, 5, 6, 7, 8, 9};
    const double v2[] = {1, -1, 3, 0.3, -2, 4};
    CHECK(row_is(ws, 0, 6, c2, v2) && after_short(ws, 4) == 0);
    CHECK(sp_ws_col_len(ws, 1) == 1 && sp_ws_col_len(ws, 2) == 1);
    const int32_t changed2[] = {1, 2};
    CHECK(combine_events(ws, 0, changed2, 2, 2));
    /* Row 0 + 3 row 3: x6 goes, 0.3 - 3 * 0.1 is rounding residue and goes too,
     * and the free column x3 comes in. */
    CHECK(0.3 + 3.0 * -0.1 != 0.0);
    sp_ws_combine_with(ws, 0, 3.0, 3, 6, by_map);
    const int32_t c3[] = {3, 4, 5, 8, 9};
    const double v3[] = {3, 1, -1, -2, 4};
    CHECK(row_is(ws, 0, 5, c3, v3) && after_short(ws, 7) == 0);
    CHECK(sp_ws_col_len(ws, 3) == 2 && sp_ws_col_len(ws, 6) == 1 &&
          sp_ws_col_len(ws, 7) == 1);
    const int32_t changed3[] = {3, 6, 7};
    CHECK(combine_events(ws, 0, changed3, 3, 3));
    CHECK(ws->act[0].inf_min == 2 && ws->act[0].inf_max == 2); /* x3 is free */
    /* Row 0 + 2 row 4: x5 cancels, and x9 goes although row 4 lacks it: it comes
     * after the source's columns. */
    sp_ws_combine_with(ws, 0, 2.0, 4, 9, by_map);
    const int32_t c4[] = {3, 4, 8};
    const double v4[] = {3, 1, -2};
    CHECK(row_is(ws, 0, 3, c4, v4) && after_short(ws, 9) == 0);
    CHECK(sp_ws_col_len(ws, 5) == 1 && sp_ws_col_len(ws, 9) == 0);
    const int32_t changed4[] = {5, 9};
    CHECK(combine_events(ws, 0, changed4, 2, 2));
    /* Row 0 + 0.5 row 1, nothing eliminated: x0 comes back and x8 is updated in
     * place, which changes no size. */
    sp_ws_combine_with(ws, 0, 0.5, 1, -1, by_map);
    const int32_t c5[] = {0, 3, 4, 8};
    const double v5[] = {0.5, 3, 1, -1};
    CHECK(row_is(ws, 0, 4, c5, v5) && after_short(ws, 11) == 0);
    const int32_t changed5[] = {0, 8};
    CHECK(combine_events(ws, 0, changed5, 2, 1));
    close_fixture(&f);
    return 0;
}

static int combine_short(void)
{
    CHECK(combine_short_by(false) == 0 && combine_short_by(true) == 0);
    return 0;
}

/* sp_ws_combine_rows picks a way by cost: a short source into a long target finds
 * each entry through its column; a long source into a short target scatters it.
 * Either way the activity is updated, once per changed entry, and recomputed
 * exactly after as many updates as the row has entries. */
static int combine_dispatch(void)
{
    TestProblem t;
    Fixture f;
    short_sources(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    SpWorkspace *ws = f.ws;
    sp_ws_combine_rows(ws, 0, -1.0, 1, 0);
    CHECK(sp_ws_check(ws) && ws->act[0].updates == 2);
    /* Row 1 (x0 + 2 x8) receives the eight entries of row 0. */
    sp_ws_combine_rows(ws, 1, 1.0, 0, -1);
    CHECK(sp_ws_check(ws) && ws->act[1].updates == 8 && sp_ws_row_len(ws, 1) == 8);
    CHECK(sp_ws_coef(ws, 1, 0) == 1.0 && sp_ws_coef(ws, 1, 8) == 0.0);
    close_fixture(&f);
    return 0;
}

/* ---- Both ways of combining agree --------------------------------------- */

/* The same entries in two matrices, bit for bit. */
static bool same_matrix(const SpMatrix *a, const SpMatrix *b)
{
    if (a->rows != b->rows || a->nnz != b->nnz) return false;
    for (int32_t i = 0; i < a->rows; ++i)
    {
        const size_t len = (size_t) sp_matrix_len(a, i);
        if (sp_matrix_len(b, i) != (int64_t) len) return false;
        if (len > 0 && (memcmp(sp_matrix_cols(a, i), sp_matrix_cols(b, i),
                               len * sizeof(int32_t)) != 0 ||
                        memcmp(sp_matrix_vals(a, i), sp_matrix_vals(b, i),
                               len * sizeof(double)) != 0))
            return false;
    }
    return true;
}

/* Takes what subscriber s received in both workspaces: the same lines in the same
 * order. */
static bool same_received(SpWorkspace *a, SpWorkspace *b, int32_t s)
{
    SpIntVec rows_a = {0}, cols_a = {0}, rows_b = {0}, cols_b = {0};
    sp_changes_take(&a->changes, s, &rows_a, &cols_a);
    sp_changes_take(&b->changes, s, &rows_b, &cols_b);
    const bool same = same_ids(&rows_a, rows_b.data, rows_b.count) &&
                      same_ids(&cols_a, cols_b.data, cols_b.count);
    sp_int_free(&rows_a);
    sp_int_free(&cols_a);
    sp_int_free(&rows_b);
    sp_int_free(&cols_b);
    return same;
}

/* Two workspaces that went through the same combinations, one through the shorter
 * lines and one through position maps: the same A and A', entry for entry and in
 * the same places, the same locks and lines for every subscriber, and the same
 * activities, close to an exact recomputation. */
static bool same_state(SpWorkspace *entry, SpWorkspace *merge)
{
    if (entry->failed != SP_OK || merge->failed != SP_OK ||
        !same_matrix(&entry->A, &merge->A) || !same_matrix(&entry->AT, &merge->AT))
        return false;
    for (int32_t j = 0; j < entry->n; ++j)
        if (entry->locks[j].up != merge->locks[j].up ||
            entry->locks[j].down != merge->locks[j].down)
            return false;
    if (entry->changes.subscribers != merge->changes.subscribers) return false;
    for (int32_t s = 0; s < entry->changes.subscribers; ++s)
        if (!same_received(entry, merge, s)) return false;
    for (int32_t i = 0; i < entry->m; ++i)
    {
        /* field by field: the struct's padding is whatever the copies left */
        const SpActivity x = entry->act[i], y = merge->act[i];
        if (memcmp(&x.min, &y.min, sizeof(double)) != 0 ||
            memcmp(&x.max, &y.max, sizeof(double)) != 0 || x.inf_min != y.inf_min ||
            x.inf_max != y.inf_max || x.updates != y.updates ||
            !activity_close(entry, i, 1e-9))
            return false;
    }
    return true;
}

static uint64_t next_random(uint64_t *state)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return *state * 2685821657736338717ull;
}

static int32_t random_below(uint64_t *state, int32_t bound)
{
    return (int32_t) (next_random(state) % (uint64_t) bound);
}

/* Coefficients that cancel exactly (integers, halves) or to rounding residue
 * (0.1, 0.3, 0.7). */
static double random_value(uint64_t *state)
{
    static const double table[] = {1,   -1,   2,   -2,   3,   -0.5, 0.25,
                                   0.1, -0.1, 0.3, -0.3, 0.7, 1.5,  -4};
    const int32_t count = (int32_t) (sizeof(table) / sizeof(table[0]));
    const int32_t k = random_below(state, count + 2);
    if (k < count) return table[k];
    return (k == count ? 1.0 : -1.0) *
           (0.05 + (double) random_below(state, 1000) / 200);
}

enum
{
    RP_ROWS = 40,
    RP_COLS = 30
};

/* A random problem: rows of 1 to 16 entries, sides and bounds of every kind,
 * including huge bounds. */
typedef struct
{
    int64_t start[RP_ROWS + 1];
    int32_t col[RP_ROWS * RP_COLS];
    double val[RP_ROWS * RP_COLS];
    double row_lo[RP_ROWS], row_hi[RP_ROWS], col_lo[RP_COLS], col_hi[RP_COLS],
        c[RP_COLS];
    SpruceProblem p;
} RandomProblem;

static void random_problem(RandomProblem *r, uint64_t *state)
{
    memset(r, 0, sizeof(*r));
    for (int32_t i = 0; i < RP_ROWS; ++i)
    {
        const int32_t len = 1 + random_below(state, i % 4 == 0 ? 16 : 4);
        uint8_t used[RP_COLS] = {0};
        r->start[i + 1] = r->start[i];
        for (int32_t k = 0; k < len; ++k)
        {
            const int32_t j = random_below(state, RP_COLS);
            if (used[j]) continue;
            used[j] = 1;
            r->col[r->start[i + 1]] = j;
            r->val[r->start[i + 1]++] = random_value(state);
        }
        const double b = (double) random_below(state, 11) - 5.0;
        const int32_t kind = random_below(state, 5);
        r->row_lo[i] = kind == 1 || kind == 4 ? -INFINITY : b;
        r->row_hi[i] = kind == 2 || kind == 4 ? INFINITY : kind == 3 ? b + 2.0 : b;
    }
    for (int32_t j = 0; j < RP_COLS; ++j)
    {
        const double lo = -(double) random_below(state, 4);
        const double hi = (double) random_below(state, 5) + 0.5;
        const int32_t kind = random_below(state, 6);
        r->col_lo[j] = kind == 1 || kind == 3 ? -INFINITY : kind == 4 ? -1e9 : lo;
        r->col_hi[j] = kind == 2 || kind == 3 ? INFINITY : kind == 5 ? 1e9 : hi;
    }
    r->p.n = RP_COLS;
    r->p.A = (SpruceSparse) {RP_ROWS,  RP_COLS, r->start[RP_ROWS],
                             r->start, r->col,  r->val};
    r->p.row_lower = r->row_lo;
    r->p.row_upper = r->row_hi;
    r->p.col_lower = r->col_lo;
    r->p.col_upper = r->col_hi;
    r->p.c = r->c;
}

typedef struct
{
    int32_t target, source, eliminate;
    double scale;
} Combination;

/* A random combination, in one of four forms: a substitution (the source's column
 * eliminated from a target that holds it), a cancellation without elimination, a
 * plain sum, and the elimination of a column the source lacks. Ratios are kept
 * small so that coefficients stay at the scale of the input. */
static Combination random_combination(const SpWorkspace *ws, uint64_t *state)
{
    static const double scales[] = {1, -1, 2, -2, 0.5, -0.5, 3};
    Combination c = {random_below(state, ws->m), random_below(state, ws->m), -1,
                     scales[random_below(state, 7)]};
    while (c.source == c.target) c.source = random_below(state, ws->m);
    const int32_t form = random_below(state, 4);
    const int64_t ls = sp_ws_row_len(ws, c.source);
    if ((form == 0 || form == 1) && ls > 0)
    {
        const int32_t k = random_below(state, (int32_t) ls);
        const int32_t j = sp_matrix_cols(&ws->A, c.source)[k];
        const double a = sp_matrix_vals(&ws->A, c.source)[k];
        const int64_t lj = sp_ws_col_len(ws, j);
        const int32_t i =
            sp_matrix_cols(&ws->AT, j)[random_below(state, (int32_t) lj)];
        const double ratio = -sp_ws_coef(ws, i, j) / a;
        if (i != c.source && fabs(ratio) <= 4.0)
        {
            c.target = i;
            c.scale = ratio;
            c.eliminate = form == 0 ? j : -1;
        }
    }
    else if (form == 3 && sp_ws_row_len(ws, c.target) > 0)
    {
        const int32_t j = sp_matrix_cols(&ws->A, c.target)[0];
        if (sp_ws_coef(ws, c.source, j) == 0.0) c.eliminate = j;
    }
    return c;
}

/* Random combinations (fixed seed) applied to two copies of a random problem, one
 * through the shorter lines and one through position maps, must leave them in the
 * same state, with every entry and its twin in place. */
static int combine_paths_agree(void)
{
    uint64_t state = 0x9e3779b97f4a7c15ull;
    RandomProblem r;
    random_problem(&r, &state);
    Fixture entry, merge;
    CHECK(open_fixture(&entry, &r.p) == 0 && open_fixture(&merge, &r.p) == 0);
    SpWorkspace *a = entry.ws, *b = merge.ws;
    subscribe(a);
    subscribe(b);
    CHECK(same_state(a, b));
    int64_t moves = 0, repacks = 0, fills = 0, cancellations = 0;
    for (int step = 0; step < 600; ++step)
    {
        const Combination c = random_combination(a, &state);
        const int64_t start = a->A.span[c.target].start, capacity = a->A.capacity;
        /* Cancellations to count: shared columns whose combination is zero. */
        for (int64_t k = 0; k < sp_ws_row_len(a, c.source); ++k)
        {
            const int32_t j = sp_matrix_cols(&a->A, c.source)[k];
            const double old = sp_ws_coef(a, c.target, j);
            cancellations +=
                j != c.eliminate && old != 0.0 &&
                sp_combine(old, c.scale, sp_matrix_vals(&a->A, c.source)[k],
                           &a->nm) == 0.0;
            fills += old == 0.0 && j != c.eliminate;
        }
        sp_ws_combine_with(a, c.target, c.scale, c.source, c.eliminate, false);
        sp_ws_combine_with(b, c.target, c.scale, c.source, c.eliminate, true);
        moves += a->A.span[c.target].start != start;
        repacks += a->A.capacity != capacity;
        CHECK(same_state(a, b));
        CHECK(sp_ws_check(a) && sp_ws_check(b));
        CHECK(c.eliminate < 0 || sp_ws_coef(a, c.target, c.eliminate) == 0.0);
    }
    /* The combinations went through every case. */
    CHECK(moves > 0 && repacks > 0 && fills > 0 && cancellations > 0);
    close_fixture(&entry);
    close_fixture(&merge);
    return 0;
}

/* Rows that combinations left unsorted are emitted sorted, with their entries. */
static int emission_sorted(void)
{
    uint64_t state = 0x6a09e667f3bcc909ull;
    RandomProblem r;
    random_problem(&r, &state);
    Fixture f;
    CHECK(open_fixture(&f, &r.p) == 0);
    SpWorkspace *ws = f.ws;
    for (int step = 0; step < 200; ++step)
    {
        const Combination c = random_combination(ws, &state);
        sp_ws_combine_rows(ws, c.target, c.scale, c.source, c.eliminate);
    }
    CHECK(sp_ws_check(ws));
    int64_t unsorted = 0;
    for (int32_t i = 0; i < ws->m; ++i)
        for (int64_t k = 1; k < sp_ws_row_len(ws, i); ++k)
            unsorted +=
                sp_matrix_cols(&ws->A, i)[k - 1] > sp_matrix_cols(&ws->A, i)[k];
    SpModel reduced;
    int32_t *col_of, *row_of;
    CHECK(unsorted > 0 && sp_ws_emit(ws, &reduced, &col_of, &row_of) == SP_OK);
    CHECK(reduced.m == ws->m && reduced.n == ws->n && reduced.A.nnz == ws->A.nnz);
    for (int32_t i = 0; i < reduced.m; ++i)
        for (int64_t k = reduced.A.row_start[i]; k < reduced.A.row_start[i + 1]; ++k)
            CHECK((k == reduced.A.row_start[i] ||
                   reduced.A.col[k - 1] < reduced.A.col[k]) &&
                  reduced.A.val[k] ==
                      sp_ws_coef(ws, row_of[i], col_of[reduced.A.col[k]]));
    sp_model_free(&reduced);
    free(col_of);
    free(row_of);
    close_fixture(&f);
    return 0;
}

/* ---- Removing lines ----------------------------------------------------- */

/* The workspace holds exactly the entries of problem p that lie in live rows and
 * columns, bit for bit. */
static bool live_entries(const SpWorkspace *ws, const SpruceProblem *p)
{
    int64_t live = 0;
    for (int32_t i = 0; i < p->A.rows; ++i)
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
        {
            const int32_t j = p->A.col[k];
            const bool kept = sp_ws_row_live(ws, i) && sp_ws_col_live(ws, j);
            if (kept != (sp_ws_coef(ws, i, j) == p->A.val[k])) return false;
            live += kept;
        }
    return live == ws->A.nnz;
}

/* Rows and columns of a random problem removed one at a time, in random order, until
 * none is left: after each removal the workspace holds the entries of the live lines
 * in A and A', and activities and locks that agree with them. Removing a removed
 * line changes nothing. */
static int remove_lines(void)
{
    uint64_t state = 0x2545f4914f6cdd1dull;
    RandomProblem r;
    random_problem(&r, &state);
    Fixture f;
    CHECK(open_fixture(&f, &r.p) == 0);
    SpWorkspace *ws = f.ws;
    int64_t repeats = 0;
    while (ws->live_rows > 0 || ws->live_cols > 0)
    {
        const int32_t rows = ws->live_rows, cols = ws->live_cols;
        if (random_below(&state, 2))
        {
            const int32_t i = random_below(&state, ws->m);
            const bool live = sp_ws_row_live(ws, i);
            sp_ws_remove_row(ws, i);
            CHECK(!sp_ws_row_live(ws, i) && sp_ws_row_len(ws, i) == 0);
            CHECK(ws->live_rows == rows - live && ws->live_cols == cols);
            repeats += !live;
        }
        else
        {
            const int32_t j = random_below(&state, ws->n);
            const bool live = sp_ws_col_live(ws, j);
            sp_ws_remove_col(ws, j, SP_COL_FIXED);
            CHECK(!sp_ws_col_live(ws, j) && sp_ws_col_len(ws, j) == 0);
            CHECK(ws->live_cols == cols - live && ws->live_rows == rows);
            repeats += !live;
        }
        CHECK(sp_ws_check(ws) && live_entries(ws, &r.p));
    }
    CHECK(repeats > 0 && ws->A.nnz == 0 && ws->AT.nnz == 0);
    close_fixture(&f);
    return 0;
}

/* A column removed from Q takes its terms along. Q couples x0 with x1, which keeps
 * its diagonal term, and with x2, which is left without terms and becomes linear. */
static int remove_quadratic(void)
{
    TestProblem t;
    Fixture f;
    const double A[] = {1, 1, 1};
    const double row_lo[] = {-INFINITY}, row_hi[] = {3};
    const double col_lo[] = {0, 0, 0}, col_hi[] = {1, 1, 1}, c[] = {0, 0, 0};
    test_problem(&t, 1, 3, A, row_lo, row_hi, col_lo, col_hi, c);
    const double Q[] = {0, 1, 3, 1, 2, 0, 3, 0, 0};
    test_quadratic(&t, Q);
    CHECK(open_fixture(&f, &t.p) == 0);
    SpWorkspace *ws = f.ws;
    CHECK(ws->Q.nnz == 5 && !sp_col_linear(ws->col_tag[2]));
    sp_ws_remove_col(ws, 0, SP_COL_FIXED);
    CHECK(sp_ws_check(ws) && ws->Q.nnz == 1 && sp_ws_quad(ws, 1, 1) == 2.0);
    CHECK((ws->col_tag[1] & SP_COL_IN_Q) && sp_col_linear(ws->col_tag[2]));
    close_fixture(&f);
    return 0;
}

/* A column that leaves Q leaves its partners' rows unsorted; the upper triangle is
 * emitted sorted. Q is dense, 4 x 4, and column 1 goes. */
static int quadratic_emission(void)
{
    TestProblem t;
    Fixture f;
    const double A[] = {1, 1, 1, 1};
    const double row_lo[] = {-INFINITY}, row_hi[] = {3};
    const double col_lo[] = {0, 0, 0, 0}, col_hi[] = {1, 1, 1, 1},
                 c[] = {0, 0, 0, 0};
    test_problem(&t, 1, 4, A, row_lo, row_hi, col_lo, col_hi, c);
    const double Q[] = {1, 2, 3, 4, 2, 5, 6, 7, 3, 6, 8, 9, 4, 7, 9, 10};
    test_quadratic(&t, Q);
    CHECK(open_fixture(&f, &t.p) == 0);
    SpWorkspace *ws = f.ws;
    sp_ws_remove_col(ws, 1, SP_COL_FIXED);
    /* (0, 3) took the place of (0, 1) in row 0 of Q. */
    CHECK(sp_ws_check(ws) && ws->Q.nnz == 9 && sp_matrix_cols(&ws->Q, 0)[1] == 3);
    SpModel reduced;
    int32_t *col_of, *row_of;
    CHECK(sp_ws_emit(ws, &reduced, &col_of, &row_of) == SP_OK);
    /* Columns 0, 2, 3 become 0, 1, 2: the upper triangle of
     * [[1, 3, 4], [3, 8, 9], [4, 9, 10]]. */
    const int32_t cols[] = {0, 1, 2, 1, 2, 2};
    const double vals[] = {1, 3, 4, 8, 9, 10};
    CHECK(reduced.Q.nnz == 6 && reduced.Q.row_start[1] == 3 &&
          reduced.Q.row_start[2] == 5 && reduced.Q.row_start[3] == 6);
    for (int k = 0; k < 6; ++k)
        CHECK(reduced.Q.col[k] == cols[k] && reduced.Q.val[k] == vals[k]);
    sp_model_free(&reduced);
    free(col_of);
    free(row_of);
    close_fixture(&f);
    return 0;
}

/* The storage of A is repacked by an insertion halfway through a combination, which
 * moves the source row: the rest of it must be read from its new place. Growing a
 * spare row first leaves less and less free storage, until the combination itself
 * runs out. */
static int combine_repack(void)
{
    /* Row 0 (x0) receives the eight other entries of row 1; row 2 is spare. */
    double A[3 * 12] = {0};
    A[0] = 1.0;
    for (int j = 0; j < 9; ++j) A[12 + j] = j + 1.0;
    A[24 + 11] = 1.0;
    const double row_lo[] = {-INFINITY, 1, 0}, row_hi[] = {1, 1, INFINITY};
    double col_lo[12], col_hi[12], c[12] = {0};
    for (int j = 0; j < 12; ++j) col_lo[j] = -1.0, col_hi[j] = j;
    TestProblem t;
    test_problem(&t, 3, 12, A, row_lo, row_hi, col_lo, col_hi, c);
    bool repacked = false;
    for (int64_t spare = 2; spare < 256 && !repacked; ++spare)
    {
        Fixture entry, merge;
        CHECK(open_fixture(&entry, &t.p) == 0 && open_fixture(&merge, &t.p) == 0);
        subscribe(entry.ws);
        subscribe(merge.ws);
        const int64_t before = entry.ws->A.capacity;
        CHECK(sp_matrix_reserve(&entry.ws->A, 2, spare) == SP_OK &&
              sp_matrix_reserve(&merge.ws->A, 2, spare) == SP_OK);
        const int64_t capacity = entry.ws->A.capacity;
        if (capacity == before)
        {
            sp_ws_combine_with(entry.ws, 0, -1.0, 1, 0, false);
            sp_ws_combine_with(merge.ws, 0, -1.0, 1, 0, true);
            repacked = entry.ws->A.capacity != capacity;
            CHECK(same_state(entry.ws, merge.ws) && sp_ws_check(entry.ws));
            CHECK(sp_ws_row_len(entry.ws, 0) == 8 &&
                  sp_ws_row_len(entry.ws, 1) == 9);
        }
        close_fixture(&entry);
        close_fixture(&merge);
    }
    CHECK(repacked);
    return 0;
}

/* A subscriber receives the lines that changed in the kinds it watches since it
 * subscribed or last took them, each once, in the order of their first change. */
static int subscriptions(void)
{
    TestProblem t;
    Fixture f;
    sample(&t);
    CHECK(open_fixture(&f, &t.p) == 0);
    SpWorkspace *ws = f.ws;
    sp_ws_set_bound(ws, 1, SP_UPPER, 5.0); /* before any subscriber */
    const int32_t bounds =
        sp_changes_subscribe(&ws->changes, SP_CHANGE(SP_COL_BOUNDS));
    const int32_t activity =
        sp_changes_subscribe(&ws->changes, SP_CHANGE(SP_ROW_ACTIVITY));
    sp_ws_set_bound(ws, 0, SP_LOWER, 1.0); /* x0 is in rows 0 and 1, x3 in row 2 */
    sp_ws_set_bound(ws, 3, SP_UPPER, 0.5);
    sp_ws_set_bound(ws, 0, SP_UPPER, 2.0);
    SpIntVec rows = {0}, cols = {0};
    sp_changes_take(&ws->changes, bounds, &rows, &cols);
    const int32_t first[] = {0, 3};
    CHECK(same_ids(&rows, NULL, 0) && same_ids(&cols, first, 2));
    sp_changes_take(&ws->changes, activity, &rows, &cols);
    const int32_t touched[] = {0, 1, 2};
    CHECK(same_ids(&rows, touched, 3) && same_ids(&cols, NULL, 0));
    /* Taken lines are pending again from their next change. */
    sp_changes_take(&ws->changes, bounds, &rows, &cols);
    CHECK(same_ids(&rows, NULL, 0) && same_ids(&cols, NULL, 0));
    sp_ws_set_bound(ws, 3, SP_LOWER, 0.25);
    sp_ws_set_bound(ws, 0, SP_LOWER, 1.5);
    sp_changes_take(&ws->changes, bounds, &rows, &cols);
    const int32_t again[] = {3, 0};
    CHECK(same_ids(&cols, again, 2));
    /* An ended subscription gathers nothing more; what it had pending stays, and the
     * other subscribers are served as before. */
    sp_changes_take(&ws->changes, activity, &rows, &cols);
    sp_ws_set_bound(ws, 3, SP_LOWER, 0.3); /* row 2 */
    sp_changes_unsubscribe(&ws->changes, activity);
    sp_ws_set_bound(ws, 0, SP_LOWER, 1.75); /* rows 0 and 1 */
    sp_changes_take(&ws->changes, activity, &rows, &cols);
    const int32_t ended[] = {2};
    CHECK(same_ids(&rows, ended, 1) && same_ids(&cols, NULL, 0));
    CHECK(ws->changes.watching[SP_ROW_ACTIVITY] == 0);
    sp_changes_take(&ws->changes, bounds, &rows, &cols);
    CHECK(same_ids(&cols, again, 2));
    /* A generated row beyond the rows covered so far is covered when it changes. */
    const int32_t sizes = sp_changes_subscribe(&ws->changes, SP_CHANGE(SP_ROW_SIZE));
    sp_changes_emit(&ws->changes, SP_ROW_SIZE, 5000);
    sp_changes_emit(&ws->changes, SP_ROW_SIZE, 1);
    sp_changes_emit(&ws->changes, SP_ROW_SIZE, 5000);
    sp_changes_take(&ws->changes, sizes, &rows, &cols);
    const int32_t generated[] = {5000, 1};
    CHECK(same_ids(&rows, generated, 2) && !ws->changes.failed);
    sp_int_free(&rows);
    sp_int_free(&cols);
    close_fixture(&f);
    /* Every bit of the masks works, and one more subscriber is refused. */
    SpChanges changes = {0};
    for (int32_t s = 0; s < SP_MAX_SUBSCRIBERS; ++s)
        CHECK(sp_changes_subscribe(&changes, SP_CHANGE(SP_COL_SIZE)) == s);
    CHECK(sp_changes_subscribe(&changes, SP_CHANGE(SP_COL_SIZE)) == -1);
    sp_changes_emit(&changes, SP_COL_SIZE, 7);
    sp_changes_emit(&changes, SP_COL_SIZE, 7);
    const int32_t seven[] = {7};
    for (int32_t s = 0; s < SP_MAX_SUBSCRIBERS; ++s)
    {
        sp_changes_take(&changes, s, &rows, &cols);
        CHECK(same_ids(&rows, NULL, 0) && same_ids(&cols, seven, 1));
    }
    sp_int_free(&rows);
    sp_int_free(&cols);
    sp_changes_free(&changes);
    return 0;
}

/* An activity is recomputed exactly after as many incremental updates as its row has
 * entries, and at least nm.activity_refresh, so that a dense row touched by every
 * column costs a constant per update. Row 0 holds 200 columns, row 1 two of them. */
static int refresh_interval(void)
{
    enum
    {
        N = 200
    };
    static int64_t start[3];
    static int32_t col[N + 2];
    static double val[N + 2], col_lo[N], col_hi[N], c[N];
    const double row_lo[] = {-INFINITY, -INFINITY}, row_hi[] = {1e3, 1e3};
    for (int32_t j = 0; j < N; ++j)
    {
        col[j] = j, val[j] = 1.0 + 0.001 * j;
        col_lo[j] = 0.0, col_hi[j] = 1.0, c[j] = 0.0;
    }
    col[N] = 0, col[N + 1] = 1, val[N] = val[N + 1] = 1.0;
    start[1] = N, start[2] = N + 2;
    SpruceProblem p;
    memset(&p, 0, sizeof(p));
    p.n = N;
    p.A = (SpruceSparse) {2, N, N + 2, start, col, val};
    p.row_lower = row_lo, p.row_upper = row_hi;
    p.col_lower = col_lo, p.col_upper = col_hi, p.c = c;
    Fixture f;
    CHECK(open_fixture(&f, &p) == 0);
    SpWorkspace *ws = f.ws;
    for (int32_t j = 0; j < N - 1; ++j) sp_ws_set_bound(ws, j, SP_UPPER, 0.5);
    CHECK(ws->act[0].updates == N - 1 && activity_close(ws, 0, 1e-12));
    sp_ws_set_bound(ws, N - 1, SP_UPPER, 0.5);
    CHECK(ws->act[0].updates == 0 && activity_close(ws, 0, 0.0));
    /* Row 1 has had two updates, from x0 and x1; 62 more recompute it. */
    for (int32_t k = 0; k < ws->nm.activity_refresh - 3; ++k)
        sp_ws_set_bound(ws, 1, SP_UPPER, k % 2 ? 0.5 : 0.25);
    CHECK(ws->act[1].updates == ws->nm.activity_refresh - 1 &&
          activity_close(ws, 1, 1e-12));
    sp_ws_set_bound(ws, 1, SP_UPPER, 0.75);
    CHECK(ws->act[1].updates == 0 && sp_ws_check(ws));
    close_fixture(&f);
    return 0;
}

static int model_validation(void)
{
    TestProblem t;
    SpModel model;
    sample(&t);
    /* A nonnegative cone becomes zero lower bounds. */
    const int32_t members[] = {2};
    const SpruceCone nonnegative = {SPRUCE_NONNEGATIVE, 1, 0, 0.0, members};
    t.p.n_cones = 1;
    t.p.cones = &nonnegative;
    CHECK(sp_model_copy(&model, &t.p) == SP_OK);
    CHECK(model.n_cones == 0 && model.col_lo[2] == 0.0);
    sp_model_free(&model);
    /* A second-order cone needs free columns. */
    const int32_t soc_members[] = {0, 2};
    const SpruceCone soc = {SPRUCE_SOC, 2, 0, 0.0, soc_members};
    t.p.cones = &soc;
    CHECK(sp_model_copy(&model, &t.p) == SP_INVALID);
    t.p.n_cones = 0;
    /* Q must be an upper triangle. */
    sample(&t);
    const double lower[] = {0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 4, 0, 0, 0, 0, 0};
    test_csr(4, 4, lower, t.q_start, t.q_col, t.q_val);
    t.p.Q.nnz = t.q_start[4];
    CHECK(sp_model_copy(&model, &t.p) == SP_INVALID);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(construction, failures);
    RUN(maintenance, failures);
    RUN(remove_lines, failures);
    RUN(remove_quadratic, failures);
    RUN(combine_rows, failures);
    RUN(combine_short, failures);
    RUN(combine_dispatch, failures);
    RUN(combine_paths_agree, failures);
    RUN(combine_repack, failures);
    RUN(emission_sorted, failures);
    RUN(quadratic_emission, failures);
    RUN(subscriptions, failures);
    RUN(refresh_interval, failures);
    RUN(model_validation, failures);
    return failures != 0;
}
