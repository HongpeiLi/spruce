/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The write path of a substitution (design §6.1, §6.5, §7): combinations planned
 * and then written, the room of the lines they add to reserved once, and the update
 * of Q reserved from its count. Each is compared, line for line and in the order of
 * the entries, with the same changes made entry by entry (sp_matrix_insert, which
 * reserves one entry at a time), as the path before it made them. */

#include "core/maintain.h"
#include "core/workspace.h"
#include "primitives/primitives.h"
#include "primitives/substitute.h"
#include "primitives/tape.h"
#include "recover/recover.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

/* ---- Helpers ------------------------------------------------------------ */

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

/* Values that cancel exactly (integers, halves) or to rounding residue (0.1, 0.2,
 * 0.3). */
static double random_value(uint64_t *state)
{
    static const double table[] = {1,   -1,  2,    -2,  3,   -0.5,
                                   0.5, 0.1, -0.2, 0.3, 1.5, -4};
    return table[random_below(state, (int32_t) (sizeof(table) / sizeof(table[0])))];
}

/* Both matrices are valid storage, and their entries pair one to one. */
static bool pair_valid(const SpMatrix *M, const SpMatrix *T)
{
    return sp_matrix_check(M) && sp_matrix_check(T) && sp_matrix_twins(M, T) &&
           sp_matrix_twins(T, M);
}

/* The same lines, entry for entry in the same order, wherever they are stored. */
static bool same_lines(const SpMatrix *a, const SpMatrix *b)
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

static bool all_unset(const int32_t *map, int64_t count)
{
    for (int64_t k = 0; k < count; ++k)
        if (map[k] != -1) return false;
    return true;
}

/* ---- Combinations ------------------------------------------------------- */

enum
{
    PC_ROWS = 40,
    PC_COLS = 30,
    PC_STEPS = 1500,
    PC_TARGETS = 8
};

/* A random pair M (PC_ROWS x PC_COLS, rows of 1 to 12 entries) and T = M', twice:
 * one for the planned path, one for the reference. */
static int random_pairs(uint64_t *state, SpMatrix *M, SpMatrix *T, SpMatrix *M2,
                        SpMatrix *T2)
{
    int64_t start[PC_ROWS + 1] = {0};
    int32_t col[PC_ROWS * PC_COLS];
    double val[PC_ROWS * PC_COLS];
    for (int32_t i = 0; i < PC_ROWS; ++i)
    {
        bool used[PC_COLS] = {false};
        const int32_t len = 1 + random_below(state, i % 5 == 0 ? 12 : 4);
        start[i + 1] = start[i];
        for (int32_t k = 0; k < len; ++k)
        {
            const int32_t j = random_below(state, PC_COLS);
            if (used[j]) continue;
            used[j] = true;
            col[start[i + 1]] = j;
            val[start[i + 1]++] = random_value(state);
        }
    }
    CHECK(sp_matrix_from_csr(M, PC_ROWS, PC_COLS, start, col, val) == SP_OK &&
          sp_matrix_transpose(M, T) == SP_OK);
    CHECK(sp_matrix_from_csr(M2, PC_ROWS, PC_COLS, start, col, val) == SP_OK &&
          sp_matrix_transpose(M2, T2) == SP_OK);
    return 0;
}

/* The combination target += scale * source made entry by entry, as before plans:
 * the source's entries in order but `skip`, each found, combined (sp_combine) and
 * updated, removed or inserted; then `zero` removed if the source lacked it or
 * skipped it. Returns the change of the target's length. */
static int64_t entry_by_entry(SpMatrix *M, SpMatrix *T, int32_t target, double scale,
                              const SpSource *s, const SpNumerics *nm)
{
    const int64_t before = sp_matrix_len(M, target);
    bool zeroed = false;
    for (int64_t q = 0; q < s->len; ++q)
    {
        const int32_t c = s->cols[q];
        if (c == s->skip) continue;
        const int64_t p = sp_matrix_find(M, T, target, c);
        const double old = p >= 0 ? M->val[p] : 0.0;
        zeroed = zeroed || c == s->zero;
        const double value =
            c == s->zero ? 0.0 : sp_combine(old, scale, s->vals[q], nm);
        if (value == old) continue;
        if (value == 0.0)
            sp_matrix_remove(M, T, target, p);
        else if (p >= 0)
            sp_matrix_update(M, T, p, value);
        else if (sp_matrix_insert(M, T, target, c, value) != SP_OK)
            return INT64_MIN;
    }
    if (s->zero >= 0 && !zeroed)
    {
        const int64_t p = sp_matrix_find(M, T, target, s->zero);
        if (p >= 0) sp_matrix_remove(M, T, target, p);
    }
    return sp_matrix_len(M, target) - before;
}

typedef struct
{
    int64_t gains, removals, cancellations, crowded, moved, grown, finds;
} Seen;

/* One random plan of combinations of a source row into up to PC_TARGETS other
 * rows, in one of four forms: a substitution of A (x_j at its place in the source,
 * the targets the other rows of x_j, scales that cancel it), one of G (x_j skipped
 * in the source and removed after it), one of R (x_j skipped and kept), and plain
 * sums, some with a column the source lacks removed. Planned and written on (M, T),
 * entry by entry on (M2, T2): the lines must agree, entry for entry and in order. */
static int one_plan(uint64_t *state, SpMatrix *M, SpMatrix *T, SpMatrix *M2,
                    SpMatrix *T2, SpCombinationPlan *plan, int32_t *map, Seen *seen)
{
    const SpNumerics nm = sp_numerics_default();
    const int32_t source = random_below(state, PC_ROWS);
    const int64_t ls = sp_matrix_len(M, source);
    if (ls == 0) return 0;
    /* The source is read from a copy: the writes may move the row. */
    int32_t cols[PC_COLS];
    double vals[PC_COLS];
    memcpy(cols, sp_matrix_cols(M, source), (size_t) ls * sizeof(int32_t));
    memcpy(vals, sp_matrix_vals(M, source), (size_t) ls * sizeof(double));
    const int32_t form = random_below(state, 4);
    const int32_t at = random_below(state, (int32_t) ls), j = cols[at];
    SpSource s = {cols, vals, ls, -1, -1};
    if (form == 0) s.zero = j;
    if (form == 1) s.skip = s.zero = j;
    if (form == 2) s.skip = j;
    if (form == 3 && random_below(state, 2) == 0)
        s.zero = random_below(state, PC_COLS); /* perhaps absent from the source */
    int32_t targets[PC_TARGETS];
    double scales[PC_TARGETS];
    int32_t n = 0;
    if (form != 3)
    {
        /* the other rows of x_j, the scales those of a substitution */
        const int32_t *rows = sp_matrix_cols(T, j);
        const double *a = sp_matrix_vals(T, j);
        for (int64_t p = 0; p < sp_matrix_len(T, j) && n < PC_TARGETS; ++p)
            if (rows[p] != source)
            {
                targets[n] = rows[p];
                scales[n++] = -a[p] / vals[at];
            }
    }
    else
    {
        bool taken[PC_ROWS] = {false};
        taken[source] = true;
        const int32_t want = 1 + random_below(state, PC_TARGETS);
        for (int32_t k = 0; k < 4 * want && n < want; ++k)
        {
            const int32_t r = random_below(state, PC_ROWS);
            if (taken[r]) continue;
            taken[r] = true;
            targets[n] = r;
            scales[n++] = random_value(state);
        }
    }
    /* Planned: every target from the matrices as they are, then written. The
     * source goes into the map for the first pass over a target: a plan without
     * targets, or whose targets are all found through the shorter lines, writes
     * nothing to the map. */
    sp_combination_begin(plan, &s, map);
    if (n == 0)
    {
        sp_combination_end(plan);
        CHECK(plan->n_rows == 0 && plan->n_edits == 0 && plan->cross.count == 0);
        CHECK(sp_combination_reserve(T, plan) == SP_OK);
        return 0;
    }
    int64_t fills[PC_TARGETS];
    bool passes = false;
    for (int32_t k = 0; k < n; ++k)
    {
        const int way = random_below(state, 3) - 1;
        passes = passes || way != 0;
        CHECK(sp_combination_plan(plan, M, T, targets[k], scales[k], way, &nm, NULL,
                                  &fills[k]) == SP_OK);
        CHECK(passes || all_unset(map, PC_ROWS > PC_COLS ? PC_ROWS : PC_COLS));
    }
    seen->finds += !passes;
    sp_combination_end(plan);
    CHECK(all_unset(map, PC_ROWS > PC_COLS ? PC_ROWS : PC_COLS));
    for (int64_t k = 0; k < plan->cross.count; ++k)
        seen->crowded += plan->more.data[k] >= 2;
    int64_t starts[PC_COLS];
    for (int32_t c = 0; c < PC_COLS; ++c) starts[c] = T->span[c].start;
    const int64_t capacity = T->capacity;
    CHECK(sp_combination_reserve(T, plan) == SP_OK);
    seen->grown += T->capacity != capacity;
    /* The reserve is the only move of a line of T. */
    for (int32_t c = 0; c < PC_COLS; ++c)
    {
        seen->moved += T->span[c].start != starts[c];
        starts[c] = T->span[c].start;
    }
    for (int32_t k = 0; k < n; ++k)
    {
        const int64_t before = sp_matrix_len(M, targets[k]);
        const SpPlannedRow row = plan->rows[k];
        for (int64_t e = 0; e < row.count; ++e)
        {
            const SpEdit edit = plan->edits[row.first + e];
            seen->gains += edit.old == 0.0;
            seen->removals += edit.value == 0.0;
            seen->cancellations += edit.value == 0.0 && edit.col != s.zero;
        }
        CHECK(row.row == targets[k]);
        CHECK(sp_combination_write(M, T, plan, k, map) == SP_OK);
        CHECK(sp_matrix_len(M, targets[k]) - before == fills[k]);
    }
    CHECK(all_unset(map, PC_ROWS > PC_COLS ? PC_ROWS : PC_COLS));
    for (int32_t c = 0; c < PC_COLS; ++c) CHECK(T->span[c].start == starts[c]);
    /* Entry by entry, target after target. */
    for (int32_t k = 0; k < n; ++k)
        CHECK(entry_by_entry(M2, T2, targets[k], scales[k], &s, &nm) == fills[k]);
    CHECK(pair_valid(M, T) && same_lines(M, M2) && same_lines(T, T2));
    return 0;
}

/* Random plans, each compared with the entry-by-entry path. The plans went through
 * every case: entries gained, removed and cancelled, lines of T gaining several
 * entries in one plan and moving, storage that grew (laid out again: below). */
static int planned_combinations(void)
{
    uint64_t state = 0x2545f4914f6cdd1dull;
    SpMatrix M, T, M2, T2;
    CHECK(random_pairs(&state, &M, &T, &M2, &T2) == 0);
    int32_t map[PC_ROWS > PC_COLS ? PC_ROWS : PC_COLS];
    for (int32_t k = 0; k < (int32_t) (sizeof(map) / sizeof(map[0])); ++k)
        map[k] = -1;
    SpCombinationPlan plan = {0};
    Seen seen = {0};
    /* A plan without targets (the substitution of a singleton column) reads nothing
     * of its source and leaves nothing to write. */
    const SpSource none = {sp_matrix_cols(&M, 0), sp_matrix_vals(&M, 0),
                           sp_matrix_len(&M, 0), -1, -1};
    sp_combination_begin(&plan, &none, map);
    sp_combination_end(&plan);
    CHECK(!plan.measured && !plan.scattered && plan.n_rows == 0 &&
          plan.cross.count == 0);
    CHECK(all_unset(map, PC_ROWS > PC_COLS ? PC_ROWS : PC_COLS));
    CHECK(sp_combination_reserve(&T, &plan) == SP_OK);
    for (int step = 0; step < PC_STEPS; ++step)
    {
        CHECK(one_plan(&state, &M, &T, &M2, &T2, &plan, map, &seen) == 0);
        /* now and then a dense row, so that rows and columns keep growing */
        if (step % 50 == 49)
        {
            const int32_t i = random_below(&state, PC_ROWS);
            for (int32_t c = 0; c < PC_COLS; ++c)
                if (sp_matrix_find(&M, &T, i, c) < 0)
                {
                    const double v = random_value(&state);
                    CHECK(sp_matrix_insert(&M, &T, i, c, v) == SP_OK &&
                          sp_matrix_insert(&M2, &T2, i, c, v) == SP_OK);
                }
        }
    }
    if (getenv("SP_TEST_VERBOSE"))
        printf(
            "  gains %lld removals %lld cancellations %lld crowded %lld moved %lld "
            "grown %lld finds only %lld\n",
            (long long) seen.gains, (long long) seen.removals,
            (long long) seen.cancellations, (long long) seen.crowded,
            (long long) seen.moved, (long long) seen.grown, (long long) seen.finds);
    CHECK(seen.gains > 0 && seen.removals > 0 && seen.cancellations > 0 &&
          seen.crowded > 0 && seen.moved > 0 && seen.grown > 0 && seen.finds > 0);
    sp_combination_free(&plan);
    sp_matrix_destroy(&M);
    sp_matrix_destroy(&T);
    sp_matrix_destroy(&M2);
    sp_matrix_destroy(&T2);
    return 0;
}

/* ---- Reserving lines ---------------------------------------------------- */

/* sp_matrix_reserve_lines gives every listed line the room it is asked for at
 * once: appending the entries then moves no line and grows no storage, and the
 * lines keep their entries in order. Both ways the storage makes room are taken:
 * growing it, and, once lines that moved have left more room behind than the lines
 * hold, laying it out again. */
static int reserve_lines(void)
{
    uint64_t state = 0x9e3779b97f4a7c15ull;
    SpMatrix M, T, M2, T2;
    CHECK(random_pairs(&state, &M, &T, &M2, &T2) == 0);
    bool grew = false, relaid = false;
    for (int round = 0; round < 200 && !(grew && relaid); ++round)
    {
        /* Lines that move leave room behind; sometimes many of them. */
        const int32_t movers = round % 3 == 0 ? PC_ROWS : 2;
        for (int32_t k = 0; k < movers; ++k)
        {
            const int32_t i = random_below(&state, PC_ROWS);
            CHECK(sp_matrix_reserve(&M, i, M.span[i].limit - M.span[i].start + 1) ==
                  SP_OK);
        }
        int32_t lines[PC_COLS], more[PC_COLS];
        int64_t count = 0;
        bool listed[PC_ROWS] = {false};
        for (int32_t k = 0; k < 6; ++k)
        {
            const int32_t i = random_below(&state, PC_ROWS);
            if (listed[i]) continue;
            listed[i] = true;
            lines[count] = i;
            more[count++] = random_below(&state, 3) * (1 + random_below(&state, 10));
        }
        const int64_t capacity = M.capacity, used = M.used;
        CHECK(sp_matrix_reserve_lines(&M, count, lines, more) == SP_OK);
        grew = grew || (M.capacity > capacity && M.used >= used);
        relaid = relaid || M.used < used;
        for (int64_t k = 0; k < count; ++k)
            CHECK(M.span[lines[k]].limit - M.span[lines[k]].start >=
                  sp_matrix_len(&M, lines[k]) + more[k]);
        int64_t starts[PC_ROWS];
        for (int32_t i = 0; i < PC_ROWS; ++i) starts[i] = M.span[i].start;
        const int64_t reserved = M.capacity;
        /* The rows take what they reserved: entries in new columns of T, which get
         * the room of each first. */
        for (int64_t k = 0; k < count; ++k)
        {
            int32_t added = 0;
            for (int32_t c = 0; c < PC_COLS && added < more[k]; ++c)
            {
                if (sp_matrix_find(&M, &T, lines[k], c) >= 0) continue;
                CHECK(sp_matrix_reserve(&T, c, sp_matrix_len(&T, c) + 1) == SP_OK);
                sp_matrix_append(&M, &T, lines[k], c, 1.0 + c);
                CHECK(sp_matrix_insert(&M2, &T2, lines[k], c, 1.0 + c) == SP_OK);
                ++added;
            }
        }
        for (int32_t i = 0; i < PC_ROWS; ++i) CHECK(M.span[i].start == starts[i]);
        CHECK(M.capacity == reserved);
        CHECK(pair_valid(&M, &T) && same_lines(&M, &M2) && same_lines(&T, &T2));
        /* Keep the rows short: clear the fullest. */
        for (int32_t i = 0; i < PC_ROWS; ++i)
            if (sp_matrix_len(&M, i) > PC_COLS / 2)
            {
                while (sp_matrix_len(&M, i) > 2)
                {
                    sp_matrix_remove(&M, &T, i, M.span[i].end - 1);
                    sp_matrix_remove(&M2, &T2, i, M2.span[i].end - 1);
                }
            }
        CHECK(pair_valid(&M, &T) && same_lines(&M, &M2));
    }
    CHECK(grew && relaid);
    sp_matrix_destroy(&M);
    sp_matrix_destroy(&T);
    sp_matrix_destroy(&M2);
    sp_matrix_destroy(&T2);
    return 0;
}

/* ---- Q ------------------------------------------------------------------ */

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

/* Pair (k, l) of the update of Q entry by entry: the entry changes by t1 + t2 + t3,
 * is removed when the sum cancels, inserted when new (sp_matrix_insert). */
static void reference_pair(SpMatrix *Q, int32_t k, int32_t l, double t1, double t2,
                           double t3, const SpNumerics *nm)
{
    if (t1 == 0.0 && t2 == 0.0 && t3 == 0.0) return;
    const int64_t p = sp_matrix_find(Q, Q, k, l);
    const double old = p >= 0 ? Q->val[p] : 0.0;
    SpAcc acc = sp_acc(old);
    sp_acc_add(&acc, t1);
    sp_acc_add(&acc, t2);
    sp_acc_add(&acc, t3);
    const double value = sp_acc_value(&acc, nm);
    if (value == old) return;
    if (value == 0.0)
        sp_matrix_remove(Q, Q, k, p);
    else if (p >= 0)
        sp_matrix_update(Q, Q, p, value);
    else
        sp_matrix_insert(Q, Q, k, l, value);
}

/* Q += e q' + q e' + q_jj e e' entry by entry, the pairs of the walk of quadratic.c
 * in its order: for each column k of e, the columns of e from k on (only those with
 * an entry of q when neither q_jj nor q_k contributes), then the columns of q that
 * e lacks. */
static void reference_quad(SpMatrix *Q, const SpSubstitution *u,
                           const SpNumerics *nm)
{
    double qe[T_MAX];
    int32_t eq[T_MAX], only[T_MAX];
    int64_t n_eq = 0, n_only = 0;
    for (int64_t t = 0; t < u->ne; ++t)
    {
        qe[t] = 0.0;
        for (int64_t s = 0; s < u->nq && u->col_e[t] != u->j; ++s)
            if (u->col_q[s] == u->col_e[t])
            {
                qe[t] = u->q[s];
                eq[n_eq++] = (int32_t) t;
            }
    }
    for (int64_t s = 0; s < u->nq; ++s)
    {
        bool in_e = u->col_q[s] == u->j;
        for (int64_t t = 0; t < u->ne; ++t)
            in_e = in_e || u->col_e[t] == u->col_q[s];
        if (!in_e) only[n_only++] = (int32_t) s;
    }
    for (int64_t t = 0; t < u->ne; ++t)
    {
        const int32_t k = u->col_e[t];
        if (k == u->j) continue;
        const double ek = -u->a[t] / u->pivot, qk = qe[t];
        if (u->qjj != 0.0 || qk != 0.0)
            for (int64_t s = t; s < u->ne; ++s)
            {
                if (u->col_e[s] == u->j) continue;
                const double el = -u->a[s] / u->pivot;
                reference_pair(Q, k, u->col_e[s], ek * qe[s], qk * el,
                               u->qjj * ek * el, nm);
            }
        else
            for (int64_t r = 0; r < n_eq; ++r)
                if (eq[r] > t)
                    reference_pair(Q, k, u->col_e[eq[r]], ek * qe[eq[r]], 0.0, 0.0,
                                   nm);
        for (int64_t r = 0; r < n_only; ++r)
            reference_pair(Q, k, u->col_q[only[r]], ek * u->q[only[r]], 0.0, 0.0,
                           nm);
    }
}

/* The entries of the upper triangle of Q, the diagonal included. */
static int64_t upper_entries(const SpMatrix *Q)
{
    int64_t count = 0;
    for (int32_t k = 0; k < Q->rows; ++k)
        for (int64_t p = 0; p < sp_matrix_len(Q, k); ++p)
            count += sp_matrix_cols(Q, k)[p] >= k;
    return count;
}

/* A random problem of 10 columns and 5 rows whose Q = F'F, F of 6 sparse rows,
 * has rows that the update fills, some entries that cancel, and a diagonal. */
static void quadratic_problem(TestProblem *t, uint64_t *state)
{
    enum
    {
        M = 5,
        N = 10,
        F_ROWS = 6
    };
    static const double values[] = {1, -1, 2, -2, 0.5, 3};
    double A[M * N] = {0}, F[F_ROWS * N] = {0}, Q[N * N] = {0};
    for (int k = 0; k < M * N; ++k)
        if (random_below(state, 3) == 0) A[k] = values[random_below(state, 6)];
    for (int k = 0; k < F_ROWS * N; ++k)
        if (random_below(state, 4) == 0) F[k] = values[random_below(state, 6)];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int r = 0; r < F_ROWS; ++r)
                Q[i * N + j] += F[r * N + i] * F[r * N + j];
    double rl[M], ru[M], cl[N], cu[N], c[N] = {0};
    for (int i = 0; i < M; ++i) rl[i] = ru[i] = (double) random_below(state, 5);
    for (int j = 0; j < N; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    test_problem(t, M, N, A, rl, ru, cl, cu, c);
    test_quadratic(t, Q);
}

/* The update of Q, its rows reserved from the count of the precondition
 * (counted) or from a count of its own, leaves the rows of Q as the update entry by
 * entry does, in the same order; rows gain several entries in one update and move,
 * and the count is the change. */
static int quadratic_update(void)
{
    uint64_t state = 0xbf58476d1ce4e5b9ull;
    const SpNumerics nm = sp_numerics_default();
    int64_t updates = 0, crowded = 0, moved = 0;
    for (int seed = 0; seed < 60; ++seed)
    {
        TestProblem t;
        quadratic_problem(&t, &state);
        for (int32_t row = 0; row < t.p.A.rows; ++row)
            for (int64_t p = t.p.A.row_start[row]; p < t.p.A.row_start[row + 1]; ++p)
            {
                const int32_t j = t.p.A.col[p];
                Fixture a, b, c;
                CHECK(open_fixture(&a, &t.p) == 0 && open_fixture(&b, &t.p) == 0 &&
                      open_fixture(&c, &t.p) == 0);
                /* The substitution from copies: the update moves the lines. */
                const SpSubstitution live =
                    sp_live_substitution(a.ws, j, row, t.p.A.val[p]);
                int32_t col_e[T_MAX], col_q[T_MAX];
                double e[T_MAX], q[T_MAX];
                memcpy(col_e, live.col_e, (size_t) live.ne * sizeof(int32_t));
                memcpy(e, live.a, (size_t) live.ne * sizeof(double));
                memcpy(col_q, live.col_q, (size_t) live.nq * sizeof(int32_t));
                memcpy(q, live.q, (size_t) live.nq * sizeof(double));
                SpSubstitution u = live;
                u.col_e = col_e;
                u.a = e;
                u.col_q = col_q;
                u.q = q;
                const int64_t upper = upper_entries(&a.ws->Q);
                const int64_t fill = sp_ws_quad_fill(a.ws, &u, INT64_MAX);
                for (int64_t k = 0; k < a.ws->quad.grow.count; ++k)
                    crowded += a.ws->quad.more.data[k] >= 2;
                int64_t starts[T_MAX];
                for (int32_t k = 0; k < t.p.n; ++k)
                    starts[k] = a.ws->Q.span[k].start;
                sp_ws_update_quad(a.ws, &u, true);
                sp_ws_update_quad(b.ws, &u, false);
                reference_quad(&c.ws->Q, &u, &nm);
                for (int32_t k = 0; k < t.p.n; ++k)
                    moved += a.ws->Q.span[k].start != starts[k];
                CHECK(!a.ws->failed && !b.ws->failed);
                CHECK(sp_matrix_check(&a.ws->Q) &&
                      sp_matrix_twins(&a.ws->Q, &a.ws->Q));
                CHECK(same_lines(&a.ws->Q, &c.ws->Q) &&
                      same_lines(&b.ws->Q, &c.ws->Q));
                CHECK(upper_entries(&a.ws->Q) - upper == fill);
                CHECK(all_unset(a.ws->scatter, a.ws->scatter_lines));
                ++updates;
                close_fixture(&a);
                close_fixture(&b);
                close_fixture(&c);
            }
    }
    if (getenv("SP_TEST_VERBOSE"))
        printf("  updates %lld crowded %lld moved %lld\n", (long long) updates,
               (long long) crowded, (long long) moved);
    CHECK(updates > 100 && crowded > 0 && moved > 0);
    return 0;
}

/* ---- Substitutions -------------------------------------------------------- */

enum
{
    SP_ROWS = 30,
    SP_COLS = 24
};

/* A random problem of equality rows of 2 to 10 entries over columns of every kind
 * of bounds, satisfied by a planted point x_star within the bounds. */
typedef struct
{
    int64_t start[SP_ROWS + 1];
    int32_t col[SP_ROWS * SP_COLS];
    double val[SP_ROWS * SP_COLS];
    double row_lo[SP_ROWS], row_hi[SP_ROWS], col_lo[SP_COLS], col_hi[SP_COLS],
        c[SP_COLS], x_star[SP_COLS];
    SpruceProblem p;
} LinearProblem;

static void linear_problem(LinearProblem *r, uint64_t *state)
{
    memset(r, 0, sizeof(*r));
    for (int32_t j = 0; j < SP_COLS; ++j)
    {
        const int32_t kind = random_below(state, 3);
        r->col_lo[j] = kind == 0 ? -INFINITY : -(double) random_below(state, 4);
        r->col_hi[j] = kind == 0 ? INFINITY : (double) random_below(state, 4) + 1.0;
        r->x_star[j] = kind == 0 ? random_value(state)
                                 : r->col_lo[j] + (r->col_hi[j] - r->col_lo[j]) *
                                                      random_below(state, 5) / 4.0;
        r->c[j] = (double) random_below(state, 5) - 2.0;
    }
    for (int32_t i = 0; i < SP_ROWS; ++i)
    {
        bool used[SP_COLS] = {false};
        const int32_t len = 2 + random_below(state, i % 3 == 0 ? 9 : 3);
        r->start[i + 1] = r->start[i];
        double b = 0.0;
        for (int32_t k = 0; k < len; ++k)
        {
            const int32_t j = random_below(state, SP_COLS);
            if (used[j]) continue;
            used[j] = true;
            r->col[r->start[i + 1]] = j;
            r->val[r->start[i + 1]] = random_value(state);
            b += r->val[r->start[i + 1]++] * r->x_star[j];
        }
        r->row_lo[i] = r->row_hi[i] = b;
    }
    r->p.n = SP_COLS;
    r->p.A = (SpruceSparse){SP_ROWS,  SP_COLS, r->start[SP_ROWS],
                            r->start, r->col,  r->val};
    r->p.row_lower = r->row_lo;
    r->p.row_upper = r->row_hi;
    r->p.col_lower = r->col_lo;
    r->p.col_upper = r->col_hi;
    r->p.c = r->c;
}

/* What a substitution of x_j through `row` does to the storage of A, made the way
 * the path before plans made it: each other row of x_j, in the order of its column,
 * combined with the row entry by entry (sp_ws_set_coef inserts one entry at a
 * time), x_j cancelled at its place; then the row, if it went, and the column. */
static void substitute_entry_by_entry(SpWorkspace *ws, int32_t j, int32_t row,
                                      bool row_goes)
{
    const SpNumerics *nm = &ws->nm;
    int32_t cols[SP_COLS], rows[SP_ROWS];
    double vals[SP_COLS], a[SP_ROWS];
    const int64_t len = sp_ws_row_len(ws, row), count = sp_ws_col_len(ws, j);
    memcpy(cols, sp_matrix_cols(&ws->A, row), (size_t) len * sizeof(int32_t));
    memcpy(vals, sp_matrix_vals(&ws->A, row), (size_t) len * sizeof(double));
    memcpy(rows, sp_matrix_cols(&ws->AT, j), (size_t) count * sizeof(int32_t));
    memcpy(a, sp_matrix_vals(&ws->AT, j), (size_t) count * sizeof(double));
    double pivot = 0.0;
    for (int64_t q = 0; q < len; ++q)
        if (cols[q] == j) pivot = vals[q];
    for (int64_t p = 0; p < count; ++p)
    {
        if (rows[p] == row) continue;
        const double scale = -a[p] / pivot;
        for (int64_t q = 0; q < len; ++q)
        {
            const double old = sp_ws_coef(ws, rows[p], cols[q]);
            const double value =
                cols[q] == j ? 0.0 : sp_combine(old, scale, vals[q], nm);
            if (value != old) sp_ws_set_coef(ws, rows[p], cols[q], value);
        }
    }
    if (row_goes) sp_ws_remove_row(ws, row);
    sp_ws_remove_col(ws, j, SP_COL_SUBSTITUTED);
}

/* Chains of substitutions and eliminations on random problems leave A and A' as
 * the path entry by entry does, every line in the same order, and the workspace
 * valid. The records, each made before its writes, take the planted point back:
 * replayed from x_star on the columns that remain, they give x_star on those
 * substituted, which the rows they came from determine. */
static int substitution_chains(void)
{
    uint64_t state = 0x94d049bb133111ebull;
    int64_t accepted = 0, kept = 0;
    for (int seed = 0; seed < 40; ++seed)
    {
        LinearProblem r;
        linear_problem(&r, &state);
        Fixture a, b;
        CHECK(open_fixture(&a, &r.p) == 0 && open_fixture(&b, &r.p) == 0);
        for (int attempt = 0; attempt < 200; ++attempt)
        {
            const int32_t row = random_below(&state, SP_ROWS);
            if (!sp_ws_row_live(a.ws, row) || sp_ws_row_len(a.ws, row) < 2) continue;
            const int32_t j = sp_matrix_cols(
                &a.ws->A,
                row)[random_below(&state, (int32_t) sp_ws_row_len(a.ws, row))];
            const bool eliminate = random_below(&state, 2) == 0;
            const SpStatus status = eliminate
                                        ? sp_eliminate(a.ws, j, row, INT32_MAX)
                                        : sp_substitute(a.ws, j, row, INT32_MAX);
            CHECK(status == SP_OK || status == SP_REJECTED);
            CHECK(sp_ws_check(a.ws));
            if (status != SP_OK) continue;
            ++accepted;
            const bool row_goes = !sp_ws_row_live(a.ws, row);
            kept += !row_goes;
            substitute_entry_by_entry(b.ws, j, row, row_goes);
            CHECK(same_lines(&a.ws->A, &b.ws->A) &&
                  same_lines(&a.ws->AT, &b.ws->AT));
        }
        double x[SP_COLS], y[SP_ROWS] = {0}, z[SP_COLS] = {0};
        for (int32_t j = 0; j < SP_COLS; ++j)
            x[j] = sp_ws_col_live(a.ws, j) ? r.x_star[j] : NAN;
        SpRecoverState rs = {SPRUCE_PRIMAL, 1e-9, x, y, z, NULL, NULL, false, false};
        CHECK(sp_replay(&a.tape, &rs, false) == SP_OK && !rs.failed);
        for (int32_t j = 0; j < SP_COLS; ++j)
            CHECK(fabs(x[j] - r.x_star[j]) <= 1e-9 * (1.0 + fabs(r.x_star[j])));
        close_fixture(&a);
        close_fixture(&b);
    }
    if (getenv("SP_TEST_VERBOSE"))
        printf("  accepted %lld kept %lld\n", (long long) accepted,
               (long long) kept);
    CHECK(accepted > 200 && kept > 0);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(planned_combinations, failures);
    RUN(reserve_lines, failures);
    RUN(quadratic_update, failures);
    RUN(substitution_chains, failures);
    return failures != 0;
}
