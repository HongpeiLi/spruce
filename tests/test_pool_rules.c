/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The rules' scans on a pool propose what they propose without one, in the same
 * order, at every thread count from 1 to 8 and with the loops cut as finely as the
 * workers allow: elimination (its screen, its counts made ahead and the sort of its
 * pairs), elimination with fill, propagation (its candidates and its waves), and
 * parallel rows and columns (their hashes and their index), run once on problems
 * whose rows and columns repeat, whose equalities hold free and bounded columns of a
 * Hessian, with and without direct cones; and whole presolves on such problems, an
 * infeasible one among them, whose tapes and reduced problems are compared. */

#include "core/model.h"
#include "core/workspace.h"
#include "pool_fixture.h"
#include "primitives/primitives.h"
#include "primitives/tape.h"
#include "schedule/schedule.h"
#include "test.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

extern const SpRule sp_rule_elimination, sp_rule_elimination_with_fill,
    sp_rule_propagation, sp_rule_parallel_rows, sp_rule_parallel_columns;

/* ---- Problems ----------------------------------------------------------- */

#define R_ROWS 240
#define R_COLS 320
#define R_AFFINE 6

/* Multiples of 1/16, so that scaled copies stay exact. */
static double nonzero(uint64_t *state)
{
    const double v = (double) (1 + below(state, 64)) / 16.0;
    return below(state, 2) ? v : -v;
}

typedef struct
{
    double dense[R_ROWS * R_COLS];
    int64_t start[R_ROWS + 1], q_start[R_COLS + 1], g_start[R_AFFINE + 1];
    int32_t col[R_ROWS * R_COLS], q_col[2 * R_COLS], g_col[R_AFFINE * R_COLS];
    double val[R_ROWS * R_COLS], q_val[2 * R_COLS], g_val[R_AFFINE * R_COLS];
    double row_lo[R_ROWS], row_hi[R_ROWS], col_lo[R_COLS], col_hi[R_COLS];
    double c[R_COLS], h[R_AFFINE];
    int32_t soc[4];
    SpruceCone cones[1], affine[1];
    SpruceProblem p;
} Problem;

/* Rows of three to seven entries along a band, most of them equalities, a twelfth
 * of them multiples of the row before and a fifteenth of the columns multiples of
 * the column before (their costs too); a third of the columns free, a third boxed,
 * the rest one-sided; with `quadratic`, a diagonal Hessian on every fourth column
 * and a few entries off it; with `conic`, a direct second-order cone on four free
 * columns and an affine one of R_AFFINE rows of G; with `infeasible`, no costs and
 * a row that its columns' bounds cannot meet. */
static void make_problem(Problem *t, uint64_t seed, bool quadratic, bool conic,
                         bool infeasible)
{
    memset(t, 0, sizeof(*t));
    uint64_t state = seed;
    for (int32_t i = 0; i < R_ROWS; ++i)
    {
        const int64_t len = 3 + below(&state, 5);
        const int32_t at = (int32_t) ((int64_t) i * R_COLS / R_ROWS);
        for (int64_t k = 0; k < len; ++k)
        {
            const int32_t j = (int32_t) ((at + below(&state, 12)) % R_COLS);
            t->dense[i * R_COLS + j] = nonzero(&state);
        }
        if (i % 12 == 11)
        {
            const double times = below(&state, 2) ? 2.0 : -0.5;
            for (int32_t j = 0; j < R_COLS; ++j)
                t->dense[i * R_COLS + j] = times * t->dense[(i - 1) * R_COLS + j];
        }
    }
    for (int32_t j = 0; j < R_COLS; ++j)
    {
        const int64_t kind = below(&state, 3);
        const double v = nonzero(&state);
        t->col_lo[j] = kind == 0 ? -INFINITY : v - 4.0;
        t->col_hi[j] = kind == 0 || (kind == 2 && j % 2) ? INFINITY : v + 4.0;
        t->c[j] = below(&state, 4) ? nonzero(&state) : 0.0;
        if (j % 15 == 14)
        {
            const double times = below(&state, 2) ? 4.0 : -1.0;
            for (int32_t i = 0; i < R_ROWS; ++i)
                t->dense[i * R_COLS + j] = times * t->dense[i * R_COLS + j - 1];
            t->c[j] = times * t->c[j - 1];
        }
    }
    t->start[0] = 0;
    for (int32_t i = 0; i < R_ROWS; ++i)
    {
        t->start[i + 1] = t->start[i];
        double activity = 0.0;
        for (int32_t j = 0; j < R_COLS; ++j)
        {
            const double a = t->dense[i * R_COLS + j];
            if (a == 0.0) continue;
            t->col[t->start[i + 1]] = j;
            t->val[t->start[i + 1]++] = a;
            activity += a * (sp_finite(t->col_lo[j]) ? t->col_lo[j] : 0.0);
        }
        const int64_t kind = below(&state, 10);
        t->row_lo[i] = kind < 7 ? activity : kind == 7 ? -INFINITY : activity - 3.0;
        t->row_hi[i] = kind < 7 ? activity : kind == 8 ? INFINITY : activity + 3.0;
    }
    /* a column that no row holds both ways is boxed: no ray to find */
    for (int32_t j = 0; j < R_COLS; ++j)
    {
        bool held = false;
        for (int32_t i = 0; i < R_ROWS && !held; ++i)
            held = t->dense[i * R_COLS + j] != 0.0 && sp_finite(t->row_lo[i]) &&
                   sp_finite(t->row_hi[i]);
        if (held) continue;
        t->col_lo[j] = sp_finite(t->col_lo[j]) ? t->col_lo[j] : -2.0;
        t->col_hi[j] = sp_finite(t->col_hi[j]) ? t->col_hi[j] : t->col_lo[j] + 6.0;
    }
    if (infeasible)
    {
        /* no cost, and row 100 needs more than its boxed columns can give */
        memset(t->c, 0, sizeof(t->c));
        double most = 0.0;
        for (int64_t k = t->start[100]; k < t->start[101]; ++k)
        {
            const int32_t j = t->col[k];
            t->col_lo[j] = -1.0;
            t->col_hi[j] = 1.0;
            most += fabs(t->val[k]);
        }
        t->row_lo[100] = most + 10.0;
        t->row_hi[100] = INFINITY;
    }
    SpruceProblem *p = &t->p;
    p->n = R_COLS;
    p->A =
        (SpruceSparse) {R_ROWS, R_COLS, t->start[R_ROWS], t->start, t->col, t->val};
    p->row_lower = t->row_lo;
    p->row_upper = t->row_hi;
    p->col_lower = t->col_lo;
    p->col_upper = t->col_hi;
    p->c = t->c;
    if (quadratic)
    {
        t->q_start[0] = 0;
        for (int32_t j = 0; j < R_COLS; ++j)
        {
            t->q_start[j + 1] = t->q_start[j];
            if (j % 4 == 0)
            {
                t->q_col[t->q_start[j + 1]] = j;
                t->q_val[t->q_start[j + 1]++] = 1.0 + (double) below(&state, 4);
            }
            if (j % 28 == 0 && j + 3 < R_COLS)
            {
                t->q_col[t->q_start[j + 1]] = j + 3;
                t->q_val[t->q_start[j + 1]++] = 0.25;
            }
        }
        p->Q = (SpruceSparse) {R_COLS,     R_COLS,   t->q_start[R_COLS],
                               t->q_start, t->q_col, t->q_val};
    }
    if (conic)
    {
        for (int32_t k = 0; k < 4; ++k)
        {
            t->soc[k] = 40 + 6 * k;
            t->col_lo[t->soc[k]] = -INFINITY;
            t->col_hi[t->soc[k]] = INFINITY;
        }
        t->cones[0] = (SpruceCone) {SPRUCE_SOC, 4, 0, 0.0, t->soc};
        p->n_cones = 1;
        p->cones = t->cones;
        t->g_start[0] = 0;
        for (int32_t r = 0; r < R_AFFINE; ++r)
        {
            t->g_start[r + 1] = t->g_start[r];
            for (int32_t k = 0; k < 3; ++k)
            {
                t->g_col[t->g_start[r + 1]] = 100 + 9 * r + 3 * k;
                t->g_val[t->g_start[r + 1]++] = nonzero(&state);
            }
            t->h[r] = r == 0 ? 10.0 : nonzero(&state);
        }
        t->affine[0] = (SpruceCone) {SPRUCE_SOC, R_AFFINE, 0, 0.0, NULL};
        p->G = (SpruceSparse) {R_AFFINE,   R_COLS,   t->g_start[R_AFFINE],
                               t->g_start, t->g_col, t->g_val};
        p->h = t->h;
        p->n_affine = 1;
        p->affine = t->affine;
    }
}

/* ---- Plans -------------------------------------------------------------- */

static bool same_doubles(double a, double b)
{
    return memcmp(&a, &b, sizeof(a)) == 0;
}

/* The same plans, step for step, and the same payload, bit for bit. */
static bool same_plans(const SpPlans *a, const SpPlans *b)
{
    if (a->failed != b->failed || a->n_plans != b->n_plans ||
        a->n_steps != b->n_steps || a->payload_idx.count != b->payload_idx.count ||
        a->payload_val.count != b->payload_val.count)
        return false;
    for (int64_t k = 0; k < a->n_plans; ++k)
        if (a->plans[k].first != b->plans[k].first ||
            a->plans[k].count != b->plans[k].count)
            return false;
    for (int64_t k = 0; k < a->n_steps; ++k)
    {
        const SpStep *x = &a->steps[k], *y = &b->steps[k];
        if (x->kind != y->kind || x->a != y->a || x->b != y->b || x->c != y->c ||
            !same_doubles(x->x, y->x) || !same_doubles(x->y, y->y) ||
            x->data != y->data)
            return false;
    }
    return (a->payload_idx.count == 0 ||
            memcmp(a->payload_idx.data, b->payload_idx.data,
                   (size_t) a->payload_idx.count * sizeof(int32_t)) == 0) &&
           (a->payload_val.count == 0 ||
            memcmp(a->payload_val.data, b->payload_val.data,
                   (size_t) a->payload_val.count * sizeof(double)) == 0);
}

/* A workspace of the problem, on the pool, and a rule run on it twice: a first run
 * handed every live line, its plans committed as the schedule commits them, then a
 * run handed every other live line, its plans kept in *plans. */
typedef struct
{
    SpModel model;
    SpTape tape;
    SpWorkspace *ws;
    SpOptions options;
    uint8_t *memo;
    SpRuleState *state;
    int32_t rows[R_ROWS + R_AFFINE], cols[R_COLS], cones[4];
} Run;

static SpStatus run_rule(Run *r, const SpRule *rule, bool first, int32_t every,
                         SpPlans *plans)
{
    int64_t n_rows = 0, n_cols = 0;
    for (int32_t i = 0; i < r->ws->m; i += every)
        if (sp_ws_row_live(r->ws, i)) r->rows[n_rows++] = i;
    for (int32_t j = 0; j < r->ws->n; j += every)
        if (sp_ws_col_live(r->ws, j)) r->cols[n_cols++] = j;
    int64_t n_cones = 0;
    for (int32_t k = 0; first && k < r->ws->cones.count && k < 4; ++k)
        if (r->ws->cones.cone[k].live) r->cones[n_cones++] = k;
    sp_plans_clear(plans);
    const SpContext ctx = {r->ws,
                           &r->options,
                           r->rows,
                           r->cols,
                           n_rows,
                           n_cols,
                           plans,
                           r->rows,
                           r->cols,
                           first ? 0 : n_rows,
                           first ? 0 : n_cols,
                           sp_rule_alters(rule) ? &r->memo : NULL,
                           &r->state,
                           r->cones,
                           NULL,
                           NULL,
                           n_cones,
                           0,
                           0,
                           first};
    rule->find(&ctx);
    return plans->failed ? SP_NO_MEMORY : SP_OK;
}

static SpStatus commit(Run *r, const SpPlans *plans)
{
    for (int64_t p = 0; p < plans->n_plans; ++p)
        for (int64_t s = 0; s < plans->plans[p].count; ++s)
        {
            const SpStatus status =
                sp_step_apply(r->ws, plans, plans->plans[p].first + s);
            if (status == SP_REJECTED) break;
            if (status != SP_OK) return status;
        }
    return SP_OK;
}

/* The plans of a rule's two runs on the problem, with a pool or without (NULL). */
static int rule_plans(const Problem *t, SprucePreset preset, const SpRule *rule,
                      SpPool *pool, SpPlans *first, SpPlans *second)
{
    static Run r;
    memset(&r, 0, sizeof(r));
    sp_options_preset(&r.options, preset);
    const SpNumerics nm = sp_options_numerics(&r.options);
    CHECK(sp_model_copy(&r.model, &t->p) == SP_OK);
    CHECK(sp_ws_create_on(&r.ws, &r.model, &nm, &r.tape, pool) == SP_OK);
    CHECK(sp_restrict_orthants(r.ws) == SP_OK);
    CHECK(run_rule(&r, rule, true, 1, first) == SP_OK);
    const SpStatus committed = commit(&r, first);
    CHECK(committed == SP_OK || committed == SP_INFEASIBLE ||
          committed == SP_UNBOUNDED);
    if (committed == SP_OK) CHECK(run_rule(&r, rule, false, 2, second) == SP_OK);
    if (r.state) r.state->release(r.state);
    free(r.memo);
    sp_ws_destroy(r.ws);
    sp_tape_free(&r.tape);
    sp_model_free(&r.model);
    return 0;
}

/* Each rule's plans on a pool are its plans without one, in both presets, for
 * problems with and without a Hessian and direct cones. */
static int plans(void)
{
    const SpRule *rules[] = {&sp_rule_elimination, &sp_rule_elimination_with_fill,
                             &sp_rule_propagation, &sp_rule_parallel_rows,
                             &sp_rule_parallel_columns};
    static Problem t;
    int64_t proposed = 0;
    for (int variant = 0; variant < 4; ++variant)
    {
        make_problem(&t, 0x2545f4914f6cdd1dull + (uint64_t) variant,
                     variant % 2 == 1, variant == 3, false);
        for (int preset = 0; preset < 2; ++preset)
            for (size_t k = 0; k < sizeof(rules) / sizeof(rules[0]); ++k)
            {
                SpOptions options;
                sp_options_preset(&options, (SprucePreset) preset);
                if (!rules[k]->enabled(&options)) continue;
                SpPlans first = {0}, second = {0};
                CHECK(rule_plans(&t, (SprucePreset) preset, rules[k], NULL, &first,
                                 &second) == 0);
                proposed += first.n_plans + second.n_plans;
                for (int config = 0; config < CONFIGS; ++config)
                {
                    SpPool *pool;
                    CHECK(open_config(&pool, config) == SP_OK);
                    SpPlans on_first = {0}, on_second = {0};
                    CHECK(rule_plans(&t, (SprucePreset) preset, rules[k], pool,
                                     &on_first, &on_second) == 0);
                    if (!same_plans(&first, &on_first) ||
                        !same_plans(&second, &on_second))
                    {
                        fprintf(stderr, "  %s, variant %d, preset %d, config %d\n",
                                rules[k]->name, variant, preset, config);
                        CHECK(false);
                    }
                    sp_plans_free(&on_first);
                    sp_plans_free(&on_second);
                    sp_pool_destroy(pool);
                }
                sp_plans_free(&first);
                sp_plans_free(&second);
            }
    }
    CHECK(proposed > 200);
    return 0;
}

/* Runs of elimination that commit nothing, each handed every live line, so that
 * the same free pivots are chosen run after run, bound rows never get their turn,
 * and the waiting pairs and the pairs for the run with fill outgrow their lists,
 * which a parallel screen and a serial one trim at different times: the plans of
 * every run are the same. */
#define REPEATS 12

static int repeated_plans(const Problem *t, SprucePreset preset, SpPool *pool,
                          SpPlans *plans)
{
    static Run r;
    memset(&r, 0, sizeof(r));
    sp_options_preset(&r.options, preset);
    const SpNumerics nm = sp_options_numerics(&r.options);
    CHECK(sp_model_copy(&r.model, &t->p) == SP_OK);
    CHECK(sp_ws_create_on(&r.ws, &r.model, &nm, &r.tape, pool) == SP_OK);
    for (int k = 0; k < REPEATS; ++k)
        CHECK(run_rule(&r, &sp_rule_elimination, k == 0, 1, &plans[k]) == SP_OK);
    if (r.state) r.state->release(r.state);
    free(r.memo);
    sp_ws_destroy(r.ws);
    sp_tape_free(&r.tape);
    sp_model_free(&r.model);
    return 0;
}

static int repeats(void)
{
    static Problem t;
    make_problem(&t, 0x6a09e667f3bcc909ull, true, false, false);
    for (int preset = 0; preset < 2; ++preset)
    {
        SpPlans serial[REPEATS] = {{0}}, run[REPEATS] = {{0}};
        CHECK(repeated_plans(&t, (SprucePreset) preset, NULL, serial) == 0);
        CHECK(serial[REPEATS - 1].n_plans > 0);
        for (int config = 0; config < CONFIGS; ++config)
        {
            SpPool *pool;
            CHECK(open_config(&pool, config) == SP_OK);
            CHECK(repeated_plans(&t, (SprucePreset) preset, pool, run) == 0);
            for (int k = 0; k < REPEATS; ++k)
            {
                CHECK(same_plans(&serial[k], &run[k]));
                sp_plans_free(&run[k]);
            }
            sp_pool_destroy(pool);
        }
        for (int k = 0; k < REPEATS; ++k) sp_plans_free(&serial[k]);
    }
    return 0;
}

/* Equality rows of free and of boxed columns, six of each, spread so that every
 * elimination adds entries: no free pivot passes, and bound rows get their turn in
 * the same run. */
#define REFUSED_ROWS 48

static void make_refused(Problem *t)
{
    memset(t, 0, sizeof(*t));
    uint64_t state = 0xbb67ae8584caa73bull;
    for (int32_t i = 0; i < REFUSED_ROWS; ++i)
    {
        t->start[i + 1] = t->start[i];
        for (int32_t k = 0; k < 12; ++k)
        {
            /* distinct columns: steps of 1, 5, 11, 18, 24 and 37 modulo 48 */
            static const int32_t step[6] = {1, 5, 11, 18, 24, 37};
            const int32_t at = (i + step[k % 6]) % REFUSED_ROWS;
            t->col[t->start[i + 1]] = k < 6 ? at : REFUSED_ROWS + at;
            t->val[t->start[i + 1]++] = below(&state, 2) ? 1.0 : -1.0;
        }
    }
    for (int32_t j = 0; j < 2 * REFUSED_ROWS; ++j)
    {
        t->col_lo[j] = j < REFUSED_ROWS ? -INFINITY : 0.0;
        t->col_hi[j] = j < REFUSED_ROWS ? INFINITY : 1.0;
        t->c[j] = nonzero(&state);
    }
    SpruceProblem *p = &t->p;
    p->n = 2 * REFUSED_ROWS;
    p->A = (SpruceSparse) {REFUSED_ROWS, p->n,   t->start[REFUSED_ROWS],
                           t->start,     t->col, t->val};
    p->row_lower = t->row_lo;
    p->row_upper = t->row_hi;
    p->col_lower = t->col_lo;
    p->col_upper = t->col_hi;
    p->c = t->c;
}

/* A run whose free pivots are all refused lets every row be tried again by the bound
 * rows (reset_tries): a parallel screen flags a row only for its pairs, so that the
 * row's flag is clear in between, and the row is listed again; the list holds each
 * row once all the same, within its room (a build with an address sanitizer sees a
 * list that does not). */
static int refused(void)
{
    static Problem t;
    make_refused(&t);
    for (int preset = 0; preset < 2; ++preset)
    {
        SpPlans first = {0}, second = {0};
        CHECK(rule_plans(&t, (SprucePreset) preset, &sp_rule_elimination, NULL,
                         &first, &second) == 0);
        for (int config = 0; config < CONFIGS; ++config)
        {
            SpPool *pool;
            CHECK(open_config(&pool, config) == SP_OK);
            SpPlans on_first = {0}, on_second = {0};
            CHECK(rule_plans(&t, (SprucePreset) preset, &sp_rule_elimination, pool,
                             &on_first, &on_second) == 0);
            CHECK(same_plans(&first, &on_first) && same_plans(&second, &on_second));
            sp_plans_free(&on_first);
            sp_plans_free(&on_second);
            sp_pool_destroy(pool);
        }
        sp_plans_free(&first);
        sp_plans_free(&second);
    }
    return 0;
}

/* ---- Presolves ---------------------------------------------------------- */

static bool same_tape(const SpTape *a, const SpTape *b)
{
    return a->count == b->count && a->size == b->size &&
           same_bytes(a->kind, b->kind, a->count, 1) &&
           same_bytes(a->start, b->start, a->count > 0 ? a->count + 1 : 0,
                      sizeof(int64_t)) &&
           same_bytes(a->idx, b->idx, a->size, sizeof(int32_t)) &&
           same_bytes(a->val, b->val, a->size, sizeof(double)) &&
           a->snapshots.count == b->snapshots.count &&
           a->snapshots.size == b->snapshots.size &&
           same_bytes(a->snapshots.idx, b->snapshots.idx, a->snapshots.size,
                      sizeof(int32_t)) &&
           same_bytes(a->snapshots.val, b->snapshots.val, a->snapshots.size,
                      sizeof(double));
}

/* A presolve of the problem through the schedule, with a pool or without (NULL):
 * its status, tape and reduced problem. */
typedef struct
{
    SpModel model, reduced;
    SpTape tape;
    SpStatus status;
    int32_t *col_of, *row_of;
} Presolve;

static int presolve_on(const Problem *t, SprucePreset preset, SpPool *pool,
                       Presolve *out)
{
    memset(out, 0, sizeof(*out));
    SpOptions options;
    sp_options_preset(&options, preset);
    const SpNumerics nm = sp_options_numerics(&options);
    CHECK(sp_model_copy(&out->model, &t->p) == SP_OK);
    SpWorkspace *ws = NULL;
    CHECK(sp_ws_create_on(&ws, &out->model, &nm, &out->tape, pool) == SP_OK);
    out->status = sp_restrict_orthants(ws);
    SpScheduleStats stats = {0};
    if (out->status == SP_OK) out->status = sp_schedule(ws, &options, 0, &stats);
    if (out->status == SP_OK)
        CHECK(sp_ws_emit(ws, &out->reduced, &out->col_of, &out->row_of) == SP_OK);
    sp_schedule_stats_free(&stats);
    sp_ws_destroy(ws);
    return 0;
}

static void presolve_free(Presolve *p)
{
    if (p->status == SP_OK) sp_model_free(&p->reduced);
    free(p->col_of);
    free(p->row_of);
    sp_tape_free(&p->tape);
    sp_model_free(&p->model);
}

/* Whole presolves on a pool write the tape and the reduced problem of the serial
 * presolve, bit for bit, in both presets: every run of every rule, after the first
 * runs too, with candidates as the schedule hands them. */
static int presolves(void)
{
    static Problem t;
    int64_t records = 0;
    for (int variant = 0; variant < 5; ++variant)
    {
        make_problem(&t, 0x9e3779b97f4a7c15ull + (uint64_t) variant,
                     variant % 2 == 1, variant == 3, variant == 4);
        for (int preset = 0; preset < 2; ++preset)
        {
            static Presolve serial, run;
            CHECK(presolve_on(&t, (SprucePreset) preset, NULL, &serial) == 0);
            if (variant == 4) CHECK(serial.status == SP_INFEASIBLE);
            records += serial.tape.count;
            for (int config = 0; config < CONFIGS; ++config)
            {
                SpPool *pool;
                CHECK(open_config(&pool, config) == SP_OK);
                CHECK(presolve_on(&t, (SprucePreset) preset, pool, &run) == 0);
                CHECK(run.status == serial.status &&
                      same_tape(&serial.tape, &run.tape));
                if (serial.status == SP_OK)
                {
                    const SpModel *a = &serial.reduced, *b = &run.reduced;
                    CHECK(a->n == b->n && a->m == b->m && same_csr(&a->A, &b->A) &&
                          same_csr(&a->Q, &b->Q) && same_csr(&a->G, &b->G) &&
                          same_bytes(a->row_lo, b->row_lo, a->m, 8) &&
                          same_bytes(a->row_hi, b->row_hi, a->m, 8) &&
                          same_bytes(a->col_lo, b->col_lo, a->n, 8) &&
                          same_bytes(a->col_hi, b->col_hi, a->n, 8) &&
                          same_bytes(a->c, b->c, a->n, 8) &&
                          same_bytes(&a->c0, &b->c0, 1, 8) &&
                          same_bytes(serial.col_of, run.col_of, a->n, 4) &&
                          same_bytes(serial.row_of, run.row_of, a->m, 4));
                }
                presolve_free(&run);
                sp_pool_destroy(pool);
            }
            presolve_free(&serial);
        }
    }
    CHECK(records > 500);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(plans, failures);
    RUN(repeats, failures);
    RUN(refused, failures);
    RUN(presolves, failures);
    return failures ? 1 : 0;
}
