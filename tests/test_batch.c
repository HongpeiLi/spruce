/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The batch stage (batch/batch.h). What a pass does at once must be a sequence of
 * steps that the primitives accept one after the other on a workspace, and leave the
 * same problem; points of what it leaves, and of what the workspace stage leaves
 * after it, must go back to solutions of the input; and every engine run must give
 * the same bits. Hand problems show each rule once. */

#include "api/stage.h"
#include "batch/batch.h"
#include "batch/rounds.h"
#include "certificates.h"
#include "planted_lp.h"
#include "pool_fixture.h"
#include "primitives/items.h"
#include "recover/recover.h"
#include "test.h"
#include "tiny_lp.h"

#include <stdlib.h>

/* ---- Options ------------------------------------------------------------ */

static const char *const batch_rules[] = {
#define SP_BATCH_RULE(name, option) "rule_" #option,
    SP_BATCH_RULES(SP_BATCH_RULE)
#undef SP_BATCH_RULE
};

/* The preset with rule k of the stage on when bit k of `on` is set. */
static SpOptions options_with(SprucePreset preset, uint32_t on)
{
    SpOptions values = {0};
    SpruceOptions *o = spruce_options_create(preset);
    if (!o) return values;
    for (int k = 0; k < SP_BATCH_RULE_COUNT; ++k)
        spruce_options_set(o, batch_rules[k], on >> k & 1u);
    values = o->values;
    spruce_options_free(o);
    return values;
}

#define EVERY_RULE ((1u << SP_BATCH_RULE_COUNT) - 1)

static uint32_t rule(int which)
{
    return 1u << which;
}

/* ---- A batch is a sequence ---------------------------------------------- */

typedef struct
{
    SpBatch batch;
    SpTape batch_tape;
    SpModel input;
    SpWorkspace *ws;
    SpTape tape;
    /* Rows that left the workspace before they leave the batch: with a column whose
     * bounds they gave to the one other column of theirs, where the batch holds a
     * row of one entry; or because of such a bound, which the batch takes later. */
    bool early[T_MAX];
    int64_t records, steps, compared;
} Replay;

/* The problem as the last pass over the rows left it, by the numbers of the input.
 */
typedef struct
{
    bool row[T_MAX], col[T_MAX];
    int64_t len[T_MAX]; /* of each row */
    double row_lo[T_MAX], row_hi[T_MAX], col_lo[T_MAX], col_hi[T_MAX], c[T_MAX], c0;
} Seen;

static bool look(SpBatch *b, Seen *seen)
{
    SpStage stage = {0};
    SpModel left;
    memset(seen, 0, sizeof(*seen));
    if (sp_batch_leave(b, &stage, &left) != SP_OK) return false;
    for (int32_t r = 0; r < left.m; ++r)
    {
        const int32_t i = stage.row_of[r];
        seen->row[i] = true;
        seen->len[i] = left.A.row_start[r + 1] - left.A.row_start[r];
        seen->row_lo[i] = left.row_lo[r], seen->row_hi[i] = left.row_hi[r];
    }
    for (int32_t k = 0; k < left.n; ++k)
    {
        const int32_t j = stage.col_of[k];
        seen->col[j] = true;
        seen->col_lo[j] = left.col_lo[k], seen->col_hi[j] = left.col_hi[k];
        seen->c[j] = left.c[k];
    }
    seen->c0 = left.c0;
    sp_model_free(&left);
    sp_stage_free(&stage);
    return true;
}

static bool near(double a, double b)
{
    return a == b || fabs(a - b) <= 1e-9 * fmax(1.0, fabs(a));
}

/* Drops the rows, and relaxes the sides, that the batch no longer has. */
static int replay_rows(Replay *r, const Seen *seen)
{
    SpWorkspace *ws = r->ws;
    for (int32_t i = 0; i < ws->m; ++i)
    {
        if (!sp_ws_row_live(ws, i))
        {
            CHECK(!seen->row[i] || r->early[i]);
            continue;
        }
        if (!seen->row[i])
        {
            const SpDropReason why =
                sp_ws_row_len(ws, i) == 0 ? SP_DROP_EMPTY : SP_DROP_REDUNDANT;
            CHECK(sp_drop_row(ws, i, why, NULL) == SP_OK);
            ++r->steps;
            continue;
        }
        if (isinf(seen->row_lo[i]) && isfinite(ws->row_lo[i]))
            CHECK(sp_side(ws, i, SP_LOWER, -INFINITY, -1, 0.0) == SP_OK);
        if (isinf(seen->row_hi[i]) && isfinite(ws->row_hi[i]))
            CHECK(sp_side(ws, i, SP_UPPER, INFINITY, -1, 0.0) == SP_OK);
    }
    return 0;
}

/* A column given up: the substitution, then what its row's sides no longer say. */
static int replay_given(Replay *r, const int32_t *idx)
{
    SpWorkspace *ws = r->ws;
    const int32_t j = idx[0], i = idx[1];
    CHECK(sp_substitute(ws, j, i, 0) == SP_OK);
    if (sp_ws_row_live(ws, i)) sp_drop_row(ws, i, SP_DROP_REDUNDANT, NULL);
    r->early[i] = !sp_ws_row_live(ws, i);
    if (!r->early[i] && !(ws->row_tag[i] & SP_ROW_EQ))
    {
        if (isfinite(ws->row_lo[i])) sp_side(ws, i, SP_LOWER, -INFINITY, -1, 0.0);
        if (isfinite(ws->row_hi[i])) sp_side(ws, i, SP_UPPER, INFINITY, -1, 0.0);
    }
    return 0;
}

/* A bound: the workspace may hold as tight a one already, which a row that left it
 * early gave with its column. */
static int replay_bound(Replay *r, const int32_t *idx, const double *val)
{
    SpWorkspace *ws = r->ws;
    const int32_t j = idx[0], i = idx[2];
    const SpSide side = (SpSide) idx[1];
    const double now = side == SP_UPPER ? ws->col_hi[j] : ws->col_lo[j];
    const bool held = side == SP_UPPER ? now <= val[0] : now >= val[0];
    if (r->early[i])
        CHECK(held || near(now, val[0]));
    else
        CHECK(val[2] == sp_ws_coef(ws, i, j) &&
              (held || sp_bound(ws, j, side, val[0], i) == SP_OK));
    return 0;
}

static int replay_fixing(Replay *r, const int32_t *idx, const double *val)
{
    SpWorkspace *ws = r->ws;
    const int32_t j = idx[0];
    const bool closed = sp_closed(ws->col_lo[j], ws->col_hi[j], &ws->nm);
    const SpFixReason why = closed                      ? SP_FIX_BOUNDS
                            : sp_ws_col_len(ws, j) == 0 ? SP_FIX_EMPTY
                                                        : SP_FIX_DUAL;
    CHECK(near(ws->c[j], val[1]));
    CHECK(!closed || near(ws->col_lo[j], val[0]));
    CHECK(sp_fix(ws, j, closed ? ws->col_lo[j] : val[0], why) == SP_OK);
    return 0;
}

/* The steps that the batch recorded since the last call, in their order. */
static int replay_records(Replay *r)
{
    for (; r->records < r->batch_tape.count; ++r->records)
    {
        const SpRecord record = sp_tape_record(&r->batch_tape, r->records);
        const int size = record.kind == SP_REC_FIX_MANY     ? SP_FIX_ITEM
                         : record.kind == SP_REC_BOUND_MANY ? SP_BOUND_ITEM
                                                            : SP_SUBSTITUTE_ITEM;
        CHECK(record.len > 0 && record.len % size == 0);
        int32_t last = -1;
        for (int64_t at = 0; at < record.len; at += size)
        {
            const int32_t *idx = record.idx + at;
            const double *val = record.val + at;
            const int32_t line = idx[record.kind == SP_REC_SUBSTITUTE_MANY ? 1 : 0];
            CHECK(line >= last && line < r->ws->m + r->ws->n);
            last = line;
            CHECK((record.kind == SP_REC_FIX_MANY     ? replay_fixing(r, idx, val)
                   : record.kind == SP_REC_BOUND_MANY ? replay_bound(r, idx, val)
                                                      : replay_given(r, idx)) == 0);
            CHECK(sp_ws_check(r->ws));
            ++r->steps;
        }
    }
    return 0;
}

/* What the two hold is one problem, but for the rows that left the workspace early,
 * and the bounds and sides that depend on them. */
static int compare(Replay *r, const Seen *seen)
{
    const SpWorkspace *ws = r->ws;
    bool pending = false;
    for (int32_t i = 0; i < ws->m; ++i)
        pending = pending || (r->early[i] && seen->row[i]);
    for (int32_t i = 0; i < ws->m; ++i)
    {
        if (r->early[i] && seen->row[i]) continue;
        CHECK(sp_ws_row_live(ws, i) == seen->row[i]);
        if (!seen->row[i]) continue;
        CHECK(sp_ws_row_len(ws, i) == seen->len[i]);
        CHECK(pending || (near(ws->row_lo[i], seen->row_lo[i]) &&
                          near(ws->row_hi[i], seen->row_hi[i])));
    }
    r->compared += !pending;
    CHECK(near(ws->c0, seen->c0));
    for (int32_t j = 0; j < ws->n; ++j)
    {
        CHECK(sp_ws_col_live(ws, j) == seen->col[j]);
        if (!seen->col[j]) continue;
        CHECK(near(ws->c[j], seen->c[j]));
        if (pending) continue;
        CHECK(near(ws->col_lo[j], seen->col_lo[j]) &&
              near(ws->col_hi[j], seen->col_hi[j]));
    }
    return 0;
}

static int replay_rounds(Replay *r, int rounds)
{
    for (int k = 0; k < rounds; ++k)
    {
        Seen seen;
        const SpStatus status = sp_batch_rows(&r->batch);
        CHECK(status == SP_OK);
        CHECK(look(&r->batch, &seen));
        CHECK(replay_rows(r, &seen) == 0);
        CHECK(compare(r, &seen) == 0);
        CHECK(sp_batch_cols(&r->batch) == SP_OK);
        CHECK(replay_records(r) == 0);
    }
    return 0;
}

static int batch_is_a_sequence(void)
{
    uint64_t s = 20270102;
    int64_t steps = 0, compared = 0;
    int reduced = 0;
    for (int k = 0; k < 2000; ++k)
    {
        TestProblem t;
        double optimum;
        planted_lp(&t, &s, &optimum);
        const SpOptions options = options_with(
            k % 2 ? SPRUCE_PRESET_IPM : SPRUCE_PRESET_FIRST_ORDER,
            k % 4 ? EVERY_RULE : (uint32_t) planted_random(&s) & EVERY_RULE);
        const SpNumerics nm = sp_options_numerics(&options);
        Replay r = {0};
        int failed = sp_model_copy(&r.input, &t.p) != SP_OK ||
                     sp_ws_create(&r.ws, &r.input, &nm, &r.tape) != SP_OK ||
                     sp_batch_open(&r.batch, &r.input, &options, NULL,
                                   &r.batch_tape) != SP_OK;
        failed = failed || replay_rounds(&r, 6);
        steps += r.steps;
        compared += r.compared;
        reduced += r.steps > 0;
        sp_batch_close(&r.batch);
        sp_ws_destroy(r.ws);
        sp_tape_free(&r.tape);
        sp_tape_free(&r.batch_tape);
        sp_model_free(&r.input);
        if (failed) fprintf(stderr, "  program %d\n", k);
        CHECK(!failed);
    }
    printf("     %lld steps, %d programs reduced, %lld problems compared in full\n",
           (long long) steps, reduced, (long long) compared);
    CHECK(steps > 10000 && reduced > 1500 && compared > 8000);
    return 0;
}

/* ---- The way back ------------------------------------------------------- */

typedef struct
{
    SpModel input, between, left;
    SpStage stage[2];
    int32_t stages;
    SpruceProblem view;
} Chain;

/* The batch stage, then, with `both`, the workspace stage on what it left. */
static SpStatus open_chain(Chain *c, const SpruceProblem *p, const SpOptions *first,
                           const SpOptions *second)
{
    memset(c, 0, sizeof(*c));
    SpBatchStats stats;
    SpStatus status = sp_model_copy(&c->input, p);
    if (status == SP_OK)
        status = sp_batch_run(&c->stage[0], &c->input, first, NULL, &stats,
                              second ? &c->between : &c->left);
    if (status != SP_OK) return status;
    c->stages = 1;
    if (second)
    {
        SpScheduleStats schedule = {0};
        status = sp_stage_run(&c->stage[1], &c->between, NULL, second,
                              first->expose_new_bounds == second->expose_new_bounds
                                  ? sp_batch_settled(&stats)
                                  : 0,
                              NULL, &schedule, &c->left);
        sp_schedule_stats_free(&schedule);
        c->stages = 2;
    }
    SpruceCone cones[1];
    if (status == SP_OK) sp_model_view(&c->left, &c->view, cones);
    return status;
}

static void close_chain(Chain *c)
{
    sp_stage_free(&c->stage[0]);
    sp_stage_free(&c->stage[1]);
    sp_model_free(&c->input);
    sp_model_free(&c->between);
    sp_model_free(&c->left);
}

static SpruceStatus recover_chain(const Chain *c, SpruceRecovery kind,
                                  const SprucePointView *in, SpPoint *out)
{
    const SpruceRequest request = {kind, false, 1e-9};
    const SpruceStatus status =
        sp_stages_recover(c->stage, c->stages, &request, in, out);
    double work[2 * T_MAX];
    if (status == SPRUCE_OK && (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_FARKAS))
        sp_return_z(&c->input, kind, 1e-9, out->x, out->y, NULL, out->z, work);
    return status;
}

static int round_trip(const TestProblem *t, const Chain *c, double optimum,
                      int *solved)
{
    double x[TINY_COLS + 1], y[T_MAX + 1], z[TINY_COLS + 1];
    if (!tiny_solve(&c->view, x, y, z)) return 0;
    CHECK(fabs(objective(&c->view, x) - optimum) <= 1e-8);
    const SprucePointView in = {x, y, z, NULL}, primal = {x, NULL, NULL, NULL};
    SpPoint out;
    CHECK(recover_chain(c, SPRUCE_PRIMAL_DUAL, &in, &out) == SPRUCE_OK);
    const double kkt = test_kkt(&t->p, out.x, out.y, out.z);
    const double gap = fabs(objective(&t->p, out.x) - optimum);
    sp_point_free(&out);
    CHECK(kkt <= 1e-8 && gap <= 1e-8);
    CHECK(recover_chain(c, SPRUCE_PRIMAL, &primal, &out) == SPRUCE_OK);
    const bool feasible = tiny_feasible(&t->p, out.x);
    const double value = objective(&t->p, out.x);
    sp_point_free(&out);
    CHECK(feasible && fabs(value - optimum) <= 1e-8);
    ++*solved;
    return 0;
}

/* The batch stage alone, and with the workspace stage after it. A program in which
 * the stage finds nothing says so. */
static int points_go_back(void)
{
    uint64_t s = 20270103;
    int alone = 0, both = 0, nothing = 0;
    for (int k = 0; k < 3000; ++k)
    {
        TestProblem t;
        double optimum;
        planted_lp(&t, &s, &optimum);
        const SprucePreset preset =
            k % 2 ? SPRUCE_PRESET_IPM : SPRUCE_PRESET_FIRST_ORDER;
        const SpOptions first = options_with(
            preset, k % 4 ? EVERY_RULE : (uint32_t) planted_random(&s) & EVERY_RULE);
        const SpOptions second = options_with(
            preset, k % 3 ? EVERY_RULE : (uint32_t) planted_random(&s) & EVERY_RULE);
        for (int stages = 1; stages <= 2; ++stages)
        {
            Chain c;
            const SpStatus status =
                open_chain(&c, &t.p, &first, stages == 2 ? &second : NULL);
            int failed = status != SP_OK && status != SP_REJECTED;
            nothing += status == SP_REJECTED;
            if (status == SP_OK)
                failed = round_trip(&t, &c, optimum, stages == 2 ? &both : &alone);
            close_chain(&c);
            if (failed)
                fprintf(stderr, "  program %d, %d stages, status %d\n", k, stages,
                        (int) status);
            CHECK(!failed);
        }
    }
    printf("     %d solved after the batch stage, %d after both, %d with nothing\n",
           alone, both, nothing);
    CHECK(alone > 1000 && both > 2000 && nothing > 0);
    return 0;
}

/* Runs a rule on every line of a workspace and commits what it proposes; the number
 * of steps that the primitives accept, or -1. */
static int64_t steps_of(const SpModel *model, const SpOptions *options,
                        const SpRule *r)
{
    const SpNumerics nm = sp_options_numerics(options);
    int32_t rows[T_MAX + 1], cols[T_MAX + 1];
    for (int32_t i = 0; i < model->m; ++i) rows[i] = i;
    for (int32_t j = 0; j < model->n; ++j) cols[j] = j;
    SpTape tape = {0};
    SpWorkspace *ws = NULL;
    SpPlans plans = {0};
    int64_t steps = -1;
    if (sp_ws_create(&ws, model, &nm, &tape) == SP_OK)
    {
        const SpContext ctx = {ws, options, rows, cols, model->m, model->n, &plans};
        r->find(&ctx);
        steps = 0;
        for (int64_t p = 0; p < plans.n_plans; ++p)
            for (int64_t s = 0; s < plans.plans[p].count; ++s)
            {
                if (sp_step_apply(ws, &plans, plans.plans[p].first + s) ==
                    SP_REJECTED)
                    break;
                ++steps;
            }
    }
    sp_plans_free(&plans);
    sp_ws_destroy(ws);
    sp_tape_free(&tape);
    return steps;
}

/* A rule that the stage says is settled finds nothing in what it left. */
static int settled_rules_find_nothing(void)
{
    uint64_t s = 20270105;
    int32_t count;
    const SpRule *const *rules = sp_rules(&count);
    int settled = 0, open = 0;
    for (int k = 0; k < 2000; ++k)
    {
        TestProblem t;
        double optimum;
        planted_lp(&t, &s, &optimum);
        const SpOptions options = options_with(
            k % 2 ? SPRUCE_PRESET_IPM : SPRUCE_PRESET_FIRST_ORDER, EVERY_RULE);
        SpModel input, left;
        SpStage stage = {0};
        SpBatchStats stats;
        CHECK(sp_model_copy(&input, &t.p) == SP_OK);
        const SpStatus status =
            sp_batch_run(&stage, &input, &options, NULL, &stats, &left);
        const uint64_t bits = sp_batch_settled(&stats);
        int64_t steps = status == SP_OK || status == SP_REJECTED ? 0 : -1;
        for (int32_t r = 0; r < count && steps == 0; ++r)
            if (bits >> r & 1u)
            {
                steps =
                    steps_of(status == SP_OK ? &left : &input, &options, rules[r]);
                if (steps != 0)
                    fprintf(stderr, "  program %d: %s\n", k, rules[r]->name);
                ++settled;
            }
            else
                open += strcmp(rules[r]->name, "dual_fixing") == 0;
        sp_stage_free(&stage);
        sp_model_free(&left);
        sp_model_free(&input);
        CHECK(steps == 0);
    }
    printf("     %d rules settled, dual fixing open %d times\n", settled, open);
    CHECK(settled > 15000 && open > 10);
    return 0;
}

/* ---- Hand problems ------------------------------------------------------ */

/* x0 in two rows, x1 and x2 each in one: row 0, x0 + 2 x1 = 4, gives up x1 >= 0 with
 * the price 3/2 and becomes x0 <= 4; row 1, x0 + x2 <= 5, x2 >= 0 with cost 1, loses
 * x2 at 0 by its cost; x0, with the cost 1 - 3/2, goes up to the bound that what is
 * left of row 0 gives it. */
static int prices_and_bounds(void)
{
    const double inf = INFINITY;
    const double A[] = {1, 2, 0, 1, 0, 1};
    const double rl[] = {4, -inf}, ru[] = {4, 5};
    const double cl[] = {0, 0, 0}, cu[] = {inf, inf, inf}, c[] = {1, 3, 1};
    TestProblem t;
    test_problem(&t, 2, 3, A, rl, ru, cl, cu, c);
    const SpOptions options = options_with(SPRUCE_PRESET_IPM, EVERY_RULE);
    Chain chain;
    CHECK(open_chain(&chain, &t.p, &options, NULL) == SP_OK);
    CHECK(chain.view.n == 0 && chain.view.A.rows == 0 && chain.view.c0 == 4.0);
    CHECK(chain.stage[0].records[SP_REC_SUBSTITUTE_MANY] == 1);
    const SprucePointView in = {NULL, NULL, NULL, NULL};
    SpPoint out;
    CHECK(recover_chain(&chain, SPRUCE_PRIMAL_DUAL, &in, &out) == SPRUCE_OK);
    CHECK(out.x[0] == 4 && out.x[1] == 0 && out.x[2] == 0);
    CHECK(test_kkt(&t.p, out.x, out.y, out.z) < 1e-12);
    sp_point_free(&out);
    close_chain(&chain);
    return 0;
}

/* x0 <= 1 and x1 <= 1 by rows of one entry, which a certificate must use: x0 + x1 +
 * x2 - x3 >= 5 with x2 <= x3 is infeasible. The stage takes the bounds, and the
 * reduced certificate, y = -1 on the long row and 1 on the last, goes back to the
 * rows that gave them. */
static int certificates_go_back(void)
{
    const double inf = INFINITY;
    const double A[] = {2, 0, 0, 0, 0, -1, 0, 0, 1, 1, 1, -1, 0, 0, 1, -1};
    const double rl[] = {-inf, -1, 5, -inf}, ru[] = {2, inf, inf, 0};
    const double cl[] = {0, 0, -inf, -inf}, cu[] = {inf, inf, inf, inf};
    const double c[] = {0, 0, 0, 0};
    TestProblem t;
    test_problem(&t, 4, 4, A, rl, ru, cl, cu, c);
    const SpOptions options =
        options_with(SPRUCE_PRESET_IPM, rule(SP_BATCH_SINGLETON_ROWS));
    Chain chain;
    CHECK(open_chain(&chain, &t.p, &options, NULL) == SP_OK);
    CHECK(chain.view.n == 4 && chain.view.A.rows == 2);
    CHECK(chain.view.col_upper[0] == 1 && chain.view.col_upper[1] == 1);
    const double y[] = {-1, 1}, z[] = {1, 1, 0, 0};
    CHECK(test_farkas_residual(&chain.view, y, z) == 0.0);
    const SprucePointView in = {NULL, y, z, NULL};
    SpPoint out;
    CHECK(recover_chain(&chain, SPRUCE_FARKAS, &in, &out) == SPRUCE_OK);
    CHECK(out.y[0] == 0.5 && out.y[1] == -1 && out.z[0] == 0 && out.z[1] == 0);
    CHECK(test_farkas_residual(&t.p, out.y, out.z) == 0.0);
    CHECK(test_support(&t.p, out.y, out.z) < 0.0);
    sp_point_free(&out);
    close_chain(&chain);
    return 0;
}

/* min -x0 with x0 - x1 <= 2, x0 - x2 = 1 for the free x2, and x3 fixed at 7: a ray
 * along x0 and x1 of what is left takes x2 along and x3 not. */
static int rays_go_back(void)
{
    const double inf = INFINITY;
    const double A[] = {1, -1, 0, 1, 1, 0, -1, 0};
    const double rl[] = {-inf, 1}, ru[] = {2, 1};
    const double cl[] = {0, 0, -inf, 7}, cu[] = {inf, inf, inf, 7};
    const double c[] = {-1, 0, 0, 0};
    TestProblem t;
    test_problem(&t, 2, 4, A, rl, ru, cl, cu, c);
    const SpOptions options =
        options_with(SPRUCE_PRESET_IPM, rule(SP_BATCH_SINGLETON_COLUMNS) |
                                            rule(SP_BATCH_FIXED_COLUMNS));
    Chain chain;
    CHECK(open_chain(&chain, &t.p, &options, NULL) == SP_OK);
    CHECK(chain.view.n == 2 && chain.view.A.rows == 1);
    CHECK(chain.view.row_upper[0] == -5);
    const double d[] = {1, 1};
    double slope;
    CHECK(test_ray(&chain.view, d, &slope) == 0.0 && slope == -1.0);
    const SprucePointView in = {d, NULL, NULL, NULL};
    SpPoint out;
    CHECK(recover_chain(&chain, SPRUCE_RAY, &in, &out) == SPRUCE_OK);
    CHECK(out.x[0] == 1 && out.x[1] == 1 && out.x[2] == 1 && out.x[3] == 0);
    sp_point_free(&out);
    close_chain(&chain);
    return 0;
}

static SpStatus run_on(const TestProblem *t, uint32_t on)
{
    const SpOptions options = options_with(SPRUCE_PRESET_FIRST_ORDER, on);
    Chain chain;
    const SpStatus status = open_chain(&chain, &t->p, &options, NULL);
    close_chain(&chain);
    return status;
}

/* Proofs end the stage; rules that are off find nothing. */
static int proofs_and_nothing(void)
{
    const double inf = INFINITY;
    TestProblem t;
    {
        /* x0 + x1 >= 3 over [0, 1]^2 */
        const double A[] = {1, 1}, rl[] = {3}, ru[] = {inf}, cl[] = {0, 0};
        const double cu[] = {1, 1}, c[] = {1, 1};
        test_problem(&t, 1, 2, A, rl, ru, cl, cu, c);
        CHECK(run_on(&t, EVERY_RULE) == SP_INFEASIBLE);
        CHECK(run_on(&t, 0) == SP_REJECTED);
    }
    {
        /* min -x0 with x0 - x1 >= 0: nothing stops x0 */
        const double A[] = {1, -1}, rl[] = {0}, ru[] = {inf}, cl[] = {0, 0};
        const double cu[] = {inf, 1}, c[] = {-1, 0};
        test_problem(&t, 1, 2, A, rl, ru, cl, cu, c);
        CHECK(run_on(&t, rule(SP_BATCH_DUAL_FIXING)) == SP_UNBOUNDED);
    }
    {
        /* x0 + x1 + x2 = 1, x >= 0, each in a second row: nothing to do */
        const double A[] = {1, 1, 1, 1, 2, 3}, rl[] = {1, 1}, ru[] = {1, 2};
        const double cl[] = {0, 0, 0}, cu[] = {1, 1, 1}, c[] = {1, 2, 3};
        test_problem(&t, 2, 3, A, rl, ru, cl, cu, c);
        CHECK(run_on(&t, EVERY_RULE) == SP_OK ||
              run_on(&t, EVERY_RULE) == SP_REJECTED);
    }
    return 0;
}

/* The public presolver with the stage and without leaves problems of one optimum,
 * counts both stages, and recovers through both. */
static int presolver_runs_both(void)
{
    uint64_t s = 20270104;
    int two = 0;
    for (int k = 0; k < 500; ++k)
    {
        TestProblem t;
        double optimum;
        planted_lp(&t, &s, &optimum);
        SpruceOptions *options = spruce_options_create(
            k % 2 ? SPRUCE_PRESET_IPM : SPRUCE_PRESET_FIRST_ORDER);
        CHECK(options &&
              spruce_options_set(options, "batch_min_nonzeros", 0) == SPRUCE_OK);
        SprucePresolver *p;
        CHECK(spruce_create(&t.p, options, &p) == SPRUCE_OK);
        spruce_options_free(options);
        CHECK(spruce_presolve(p) == SPRUCE_OK);
        const SpruceProblem *r = spruce_reduced(p);
        const int32_t *cols, *rows;
        CHECK(spruce_reduced_indices(p, &cols, &rows) == SPRUCE_OK);
        for (int32_t j = 0; j < r->n; ++j) CHECK(cols[j] >= 0 && cols[j] < t.p.n);
        for (int32_t i = 0; i < r->A.rows; ++i) CHECK(rows[i] < t.p.A.rows);
        double many = 0.0, value;
        const char *const kinds[] = {"fix_many.records", "bound_many.records",
                                     "substitute_many.records"};
        for (int q = 0; q < 3; ++q)
        {
            CHECK(spruce_stat(p, kinds[q], &value) == SPRUCE_OK);
            many += value;
        }
        CHECK(spruce_stat(p, "records", &value) == SPRUCE_OK && value >= many);
        two += many > 0.0;
        double x[TINY_COLS + 1], y[T_MAX + 1], z[TINY_COLS + 1];
        if (tiny_solve(r, x, y, z))
        {
            double ox[PLANTED_COLS], oy[PLANTED_ROWS], oz[PLANTED_COLS];
            const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
            const SprucePointView in = {x, y, z, NULL};
            SprucePoint out = {ox, oy, oz, NULL};
            CHECK(fabs(objective(r, x) - optimum) <= 1e-8);
            CHECK(spruce_recover(p, &request, &in, &out) == SPRUCE_OK);
            CHECK(test_kkt(&t.p, ox, oy, oz) <= 1e-8);
        }
        spruce_free(p);
    }
    printf("     %d with records of both\n", two);
    CHECK(two > 400);
    return 0;
}

/* ---- The engine --------------------------------------------------------- */

/* A program with lines of every length, from none to all: column j holds about
 * three entries, two columns most rows, and two rows most columns. */
typedef struct
{
    int64_t *start;
    int32_t *col;
    double *val, *row_lo, *row_hi, *col_lo, *col_hi, *c;
    SpruceProblem p;
} Long;

static double uniform(uint64_t *s)
{
    return (double) below(s, 1 << 20) / (1 << 19) - 1.0;
}

static bool long_program(Long *l, int32_t m, int32_t n, uint64_t *s)
{
    memset(l, 0, sizeof(*l));
    const size_t rows = (size_t) m, cols = (size_t) n;
    l->start = calloc(rows + 1, sizeof(int64_t));
    l->col = malloc(rows * cols * sizeof(int32_t));
    l->val = malloc(rows * cols * sizeof(double));
    l->row_lo = malloc(rows * sizeof(double));
    l->row_hi = malloc(rows * sizeof(double));
    l->col_lo = malloc(cols * sizeof(double));
    l->col_hi = malloc(cols * sizeof(double));
    l->c = malloc(cols * sizeof(double));
    if (!l->start || !l->col || !l->val || !l->row_lo || !l->row_hi || !l->col_lo ||
        !l->col_hi || !l->c)
        return false;
    for (int32_t j = 0; j < n; ++j)
    {
        const int64_t kind = below(s, 6);
        l->col_lo[j] = kind == 0 ? -INFINITY : uniform(s) - 1.0;
        l->col_hi[j] = kind <= 1 ? INFINITY : 1.0 + uniform(s);
        l->c[j] = below(s, 3) == 0 ? 0.0 : uniform(s);
    }
    int64_t at = 0;
    for (int32_t i = 0; i < m; ++i)
    {
        const int64_t share = i < 2 ? 2 : m / 3 + 1;
        double least = 0.0, greatest = 0.0;
        for (int32_t j = 0; j < n; ++j)
        {
            if (below(s, j < 2 ? 2 : share) != 0) continue;
            l->col[at] = j;
            l->val[at] = uniform(s) + (below(s, 2) ? 1.5 : -1.5);
            const double a = l->val[at++];
            const double lo = fmax(l->col_lo[j], -3.0), hi = fmin(l->col_hi[j], 3.0);
            least += a > 0.0 ? a * lo : a * hi;
            greatest += a > 0.0 ? a * hi : a * lo;
        }
        l->start[i + 1] = at;
        const double middle = 0.5 * (least + greatest);
        const double width = (greatest - least) * (0.3 + 0.4 * uniform(s));
        const int64_t kind = below(s, 4);
        l->row_lo[i] = kind == 0 ? -INFINITY : middle - (kind == 1 ? 0.0 : width);
        l->row_hi[i] = kind == 1 ? middle : kind == 2 ? INFINITY : middle + width;
    }
    l->p.n = n;
    l->p.A = (SpruceSparse) {m, n, at, l->start, l->col, l->val};
    l->p.row_lower = l->row_lo, l->p.row_upper = l->row_hi;
    l->p.col_lower = l->col_lo, l->p.col_upper = l->col_hi;
    l->p.c = l->c;
    return true;
}

static void free_long(Long *l)
{
    free(l->start);
    free(l->col);
    free(l->val);
    free(l->row_lo);
    free(l->row_hi);
    free(l->col_lo);
    free(l->col_hi);
    free(l->c);
}

/* What is left, the maps and the tape, byte for byte. */
static bool same_result(const SpStage *a, const SpModel *p, const SpStage *b,
                        const SpModel *q)
{
    const SpTape *s = &a->tape, *t = &b->tape;
    return same_csr(&p->A, &q->A) &&
           same_bytes(p->row_lo, q->row_lo, p->m, sizeof(double)) &&
           same_bytes(p->row_hi, q->row_hi, p->m, sizeof(double)) &&
           same_bytes(p->col_lo, q->col_lo, p->n, sizeof(double)) &&
           same_bytes(p->col_hi, q->col_hi, p->n, sizeof(double)) &&
           same_bytes(p->c, q->c, p->n, sizeof(double)) && p->c0 == q->c0 &&
           same_bytes(a->col_of, b->col_of, p->n, sizeof(int32_t)) &&
           same_bytes(a->row_of, b->row_of, p->m, sizeof(int32_t)) &&
           s->count == t->count && s->size == t->size &&
           same_bytes(s->kind, t->kind, s->count, sizeof(uint8_t)) &&
           same_bytes(s->start, t->start, s->count, sizeof(int64_t)) &&
           same_bytes(s->idx, t->idx, s->size, sizeof(int32_t)) &&
           same_bytes(s->val, t->val, s->size, sizeof(double));
}

/* The same bits on the caller and on every pool, whose grain of one sweeps every
 * line of more than a piece apart, in blocks. */
static int same_on_every_pool(void)
{
    uint64_t s = 5;
    int64_t steps = 0;
    for (int k = 0; k < 6; ++k)
    {
        Long l;
        CHECK(long_program(&l, 300 + 100 * k, 2500 - 300 * k, &s));
        const SpOptions options = options_with(
            k % 2 ? SPRUCE_PRESET_IPM : SPRUCE_PRESET_FIRST_ORDER, EVERY_RULE);
        SpModel input, left;
        SpStage stage = {0};
        SpBatchStats stats;
        CHECK(sp_model_copy(&input, &l.p) == SP_OK);
        const SpStatus status =
            sp_batch_run(&stage, &input, &options, NULL, &stats, &left);
        for (int r = 0; r < SP_BATCH_RULE_COUNT; ++r) steps += stats.steps[r];
        for (int config = 1; config < CONFIGS; ++config)
        {
            SpPool *pool;
            SpModel other;
            SpStage on = {0};
            CHECK(open_config(&pool, config) == SP_OK);
            CHECK(sp_batch_run(&on, &input, &options, pool, &stats, &other) ==
                  status);
            CHECK(status != SP_OK || same_result(&stage, &left, &on, &other));
            sp_stage_free(&on);
            sp_model_free(&other);
            sp_pool_destroy(pool);
        }
        sp_stage_free(&stage);
        sp_model_free(&left);
        sp_model_free(&input);
        free_long(&l);
    }
    printf("     %lld steps\n", (long long) steps);
    CHECK(steps > 1000);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(batch_is_a_sequence, failures);
    RUN(points_go_back, failures);
    RUN(settled_rules_find_nothing, failures);
    RUN(prices_and_bounds, failures);
    RUN(certificates_go_back, failures);
    RUN(rays_go_back, failures);
    RUN(proofs_and_nothing, failures);
    RUN(presolver_runs_both, failures);
    RUN(same_on_every_pool, failures);
    return failures != 0;
}
