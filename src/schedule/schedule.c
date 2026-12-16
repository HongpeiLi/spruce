/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "schedule.h"
#include "core/clock.h"
#include "first_lines.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

/* A level makes progress when it removes this share of the nonzeros (PSLP's rule).
 */
#define PF_PROGRESS 0.05

typedef struct
{
    PfWorkspace *ws;
    const PfOptions *options;
    const PfRule *const *rules;
    int32_t n_rules;
    int32_t *owner;      /* per rule: the rule whose lines, memo and state it uses */
    int32_t *subscriber; /* per owner: its subscriber number; -1 before it runs */
    int32_t *altering;   /* per owner with a memo: the subscriber to them, or -1 */
    uint8_t **memo;      /* per owner with a memo: its memo once a rule made it */
    PfRuleState **state; /* per owner: its state, or NULL */
    PfIntVec rows, cols, altered_rows, altered_cols;
    PfIntVec cones, affine, altered_cones, altered_affine;
    PfFirstLines first; /* the rows and columns of first runs */
    PfPlans plans;
    PfScheduleStats *stats;
    double deadline;
} PfRun;

static PfStatus memory_status(const PfRun *run)
{
    const PfWorkspace *ws = run->ws;
    return ws->failed || ws->changes.failed || ws->tape->failed || run->plans.failed
               ? PF_NO_MEMORY
               : PF_OK;
}

/* What a subscriber has pending: its rows and columns, and its cones and rows of G
 * when it watches a kind of theirs. */
static void take(PfRun *run, int32_t subscriber, uint32_t kinds, PfIntVec *rows,
                 PfIntVec *cols, PfIntVec *cones, PfIntVec *affine)
{
    PfChanges *changes = &run->ws->changes;
    pf_changes_take(changes, subscriber, rows, cols);
    cones->count = affine->count = 0;
    if (kinds & (PF_CONE_CHANGES | PF_AFFINE_CHANGES))
        pf_changes_take_conic(changes, subscriber, cones, affine);
}

/* Every live cone, for the first run of a rule that watches a kind of cone or of
 * row of G, or of a conic rule that watches a kind of column. A live row of G lies
 * in a live cone, and such a rule reads the rows of G of its first run through
 * their cones (design §8): the run costs the cones, not the rows of G, which may be
 * many more (every entry of an LMI's matrix). The columns of a first run leave out
 * the empty coordinates of direct cones (first_lines.h), which a conic rule reads
 * through their cones in the same way. */
static PfStatus every_cone(PfRun *run, const PfRule *rule)
{
    const PfWorkspace *ws = run->ws;
    const uint32_t watches = pf_rule_watches(rule);
    if (!(watches & (PF_CONE_CHANGES | PF_AFFINE_CHANGES)) &&
        !(pf_rule_conic(rule) && (watches & PF_COL_CHANGES)))
        return PF_OK;
    PfStatus status = PF_OK;
    for (int32_t k = 0; k < ws->cones.count && status == PF_OK; ++k)
        if (ws->cones.cone[k].live) status = pf_int_push(&run->cones, k);
    return status;
}

/* The lines a rule is handed. */
typedef struct
{
    const int32_t *rows, *cols;
    int64_t n_rows, n_cols;
    bool first;
} Lines;

/* The lines rule r should look at: what changed in the ways it watches since it
 * last ran or, on its first run, every line that can act of each sort whose kinds
 * of change it watches (rows, columns, and cones, the rows of G through them), in
 * increasing order, after which it subscribes, unless it runs only once (FINAL).
 * The rows and columns of a first run are the schedule's own lists, handed, not
 * copied. A rule that shares another's lines (pf_rule_shares) takes the changes
 * since either ran, through the owner's subscriptions. */
static PfStatus gather(PfRun *run, int32_t r, Lines *lines)
{
    PfWorkspace *ws = run->ws;
    const uint32_t watches = pf_rule_watches(run->rules[r]);
    const uint32_t alters = pf_rule_alters(run->rules[r]);
    const int32_t o = run->owner[r];
    if (run->subscriber[o] >= 0)
    {
        take(run, run->subscriber[o], watches, &run->rows, &run->cols, &run->cones,
             &run->affine);
        if (run->altering[o] >= 0)
            take(run, run->altering[o], alters, &run->altered_rows,
                 &run->altered_cols, &run->altered_cones, &run->altered_affine);
        *lines = (Lines){run->rows.data, run->cols.data, run->rows.count,
                         run->cols.count, false};
        return PF_OK;
    }
    run->rows.count = run->cols.count = 0;
    run->altered_rows.count = run->altered_cols.count = 0;
    run->cones.count = run->affine.count = 0;
    run->altered_cones.count = run->altered_affine.count = 0;
    *lines = (Lines){NULL, NULL, 0, 0, true};
    const bool again = run->rules[r]->level != PF_FINAL;
    if (alters && again)
    {
        run->altering[o] = pf_changes_subscribe(&ws->changes, alters);
        if (run->altering[o] < 0) return PF_NO_MEMORY;
    }
    PfStatus status = PF_OK;
    if (watches & PF_ROW_CHANGES)
    {
        status = pf_first_rows(&run->first, ws);
        lines->rows = run->first.rows.data;
        lines->n_rows = run->first.rows.count;
    }
    if (status == PF_OK && (watches & PF_COL_CHANGES))
    {
        status = pf_first_cols(&run->first, ws);
        lines->cols = run->first.cols.data;
        lines->n_cols = run->first.cols.count;
    }
    if (status == PF_OK) status = every_cone(run, run->rules[r]);
    if (!again) return status;
    run->subscriber[o] = pf_changes_subscribe(&ws->changes, watches);
    return run->subscriber[o] < 0 ? PF_NO_MEMORY : status;
}

/* Before FINAL, ends the subscriptions of the rules that will not run again: every
 * rule but those of TRIVIAL, which run after it (FINAL's own run once and never
 * subscribe). Nobody would take what their lists gather, and a report of a kind
 * that only they watched, such as the activities of the rows that FINAL's
 * relaxations change, then costs a test of the kind's subscribers. */
static void retire(PfRun *run)
{
    PfChanges *changes = &run->ws->changes;
    for (int32_t o = 0; o < run->n_rules; ++o)
    {
        bool runs_again = false;
        for (int32_t r = 0; r < run->n_rules; ++r)
            runs_again = runs_again ||
                         (run->owner[r] == o && run->rules[r]->level == PF_TRIVIAL);
        if (runs_again) continue;
        if (run->subscriber[o] >= 0)
            pf_changes_unsubscribe(changes, run->subscriber[o]);
        if (run->altering[o] >= 0) pf_changes_unsubscribe(changes, run->altering[o]);
    }
}

/* Applies the plans in order; the first rejected step ends its plan. Debug builds
 * check the invariants of the workspace (design §6.4) after every committed step. */
static PfStatus commit(PfRun *run, PfRuleStats *stats, int64_t *committed)
{
    for (int64_t p = 0; p < run->plans.n_plans; ++p)
    {
        const PfPlan *plan = &run->plans.plans[p];
        for (int64_t s = plan->first; s < plan->first + plan->count; ++s)
        {
            const PfStatus status = pf_step_apply(run->ws, &run->plans, s);
            if (status == PF_REJECTED)
            {
                ++stats->rejected;
                break;
            }
            if (status != PF_OK) return status;
            assert(pf_ws_check(run->ws));
            ++stats->steps;
            ++*committed;
        }
    }
    return memory_status(run);
}

/* Whether the state of rule r holds work for it without candidates (PfRuleState). */
static bool has_work(const PfRun *run, int32_t r)
{
    const PfRuleState *state = run->state[run->owner[r]];
    return state && (state->work & PF_LEVEL_BIT(run->rules[r]->level));
}

static PfStatus run_rule(PfRun *run, int32_t r, int64_t *committed)
{
    const PfRule *rule = run->rules[r];
    if (!rule->enabled(run->options) ||
        (run->ws->cones.live == 0 && pf_rule_conic(rule)))
        return PF_OK;
    Lines lines;
    PfStatus status = gather(run, r, &lines);
    if (status != PF_OK ||
        (lines.n_rows == 0 && lines.n_cols == 0 && run->cones.count == 0 &&
         run->affine.count == 0 && !has_work(run, r)))
        return status;
    const int32_t o = run->owner[r];
    PfRuleStats *stats = &run->stats->rules[r];
    const double started = pf_seconds();
    pf_plans_clear(&run->plans);
    const PfContext ctx = {run->ws,
                           run->options,
                           lines.rows,
                           lines.cols,
                           lines.n_rows,
                           lines.n_cols,
                           &run->plans,
                           run->altered_rows.data,
                           run->altered_cols.data,
                           run->altered_rows.count,
                           run->altered_cols.count,
                           pf_rule_alters(rule) ? &run->memo[o] : NULL,
                           &run->state[o],
                           run->cones.data,
                           run->affine.data,
                           run->altered_affine.data,
                           run->cones.count,
                           run->affine.count,
                           run->altered_affine.count,
                           lines.first};
    rule->find(&ctx);
    ++stats->calls;
    stats->plans += run->plans.n_plans;
    status = memory_status(run);
    const int64_t before = run->ws->A.nnz + run->ws->G.nnz;
    if (status == PF_OK) status = commit(run, stats, committed);
    stats->nonzeros += before - (run->ws->A.nnz + run->ws->G.nnz);
    stats->seconds += pf_seconds() - started;
    return status;
}

static PfStatus run_level(PfRun *run, PfLevel level, int64_t *committed)
{
    for (int32_t r = 0; r < run->n_rules; ++r)
        if (run->rules[r]->level == level)
        {
            const PfStatus status = run_rule(run, r, committed);
            if (status != PF_OK) return status;
            /* a STALLED rule's commit could preempt what the levels before find
             * next: it ends the round, and the loop starts again (design §9) */
            if (level == PF_STALLED && *committed > 0) break;
        }
    return PF_OK;
}

static PfStatus run_trivial(PfRun *run)
{
    int64_t committed;
    do
    {
        committed = 0;
        const PfStatus status = run_level(run, PF_TRIVIAL, &committed);
        if (status != PF_OK) return status;
    } while (committed > 0 && pf_seconds() < run->deadline);
    return PF_OK;
}

static bool reduced_enough(int64_t before, int64_t after)
{
    return (double) (before - after) >= PF_PROGRESS * (double) before &&
           before > after;
}

/* The nonzeros the progress of a round is measured on (design §9): those of the
 * constraints, nnz(A) + nnz(G). */
static int64_t nonzeros(const PfRun *run)
{
    return run->ws->A.nnz + run->ws->G.nnz;
}

/* The coordinates of the live cones, direct and affine: a restriction or a split
 * removes some (design §9). Zero without cones. */
static int64_t cone_coordinates(const PfRun *run)
{
    return run->ws->cones.coords;
}

/* Progress of a FAST round (design §9): it removed PF_PROGRESS of the nonzeros,
 * eliminated a column or restricted a cone. */
static bool progressed(const PfRun *run, int64_t nnz, int32_t cols, int64_t coords)
{
    return reduced_enough(nnz, nonzeros(run)) || run->ws->live_cols < cols ||
           cone_coordinates(run) < coords;
}

/* The level loop of design §9. FAST, whose rules work on what changed, runs to a
 * fixed point, and again after every MEDIUM, to take up what MEDIUM leaves. A cycle,
 * a MEDIUM round and the FAST rounds after it, that removes PF_PROGRESS of the
 * nonzeros earns another MEDIUM; otherwise EXHAUSTIVE runs. What EXHAUSTIVE commits
 * counts toward the cycle: FAST takes it up, and MEDIUM runs again only when the
 * cycle reaches PF_PROGRESS, or once EXHAUSTIVE finds nothing more, if it committed
 * anything since MEDIUM last ran. A chain of eliminations that each enable the
 * next therefore costs no MEDIUM per link. When EXHAUSTIVE finds nothing more and
 * MEDIUM has seen everything, STALLED runs: what it commits starts the loop again
 * at FAST, as EXHAUSTIVE's does; otherwise FINAL ends it. */
static PfStatus run_levels(PfRun *run)
{
    PfLevel level = PF_FAST;
    int64_t cycle_start = -1; /* nonzeros when the current cycle's MEDIUM began */
    int64_t cycle_coords = 0; /* and cone coordinates */
    bool unseen = false; /* EXHAUSTIVE or STALLED committed since MEDIUM last ran */
    bool linked = false; /* STALLED's last round committed: a chain goes on */
    while (level != PF_FINAL && pf_seconds() < run->deadline)
    {
        PfStatus status = run_trivial(run);
        const int64_t before = nonzeros(run);
        const int32_t cols = run->ws->live_cols;
        const int64_t coords = cone_coordinates(run);
        int64_t committed = 0;
        if (status == PF_OK) status = run_level(run, level, &committed);
        if (status != PF_OK) return status;
        ++run->stats->rounds;
        if (level == PF_MEDIUM)
        {
            level = PF_FAST;
            unseen = false;
        }
        else if (level == PF_EXHAUSTIVE || level == PF_STALLED)
        {
            /* While STALLED commits, a stalled EXHAUSTIVE hands over to it: MEDIUM
             * sees the chain's changes once it ends, at 5% or when STALLED stalls
             * (design §9) */
            if (level == PF_STALLED) linked = committed > 0;
            const PfLevel stalled = level == PF_EXHAUSTIVE ? PF_STALLED : PF_FINAL;
            const bool medium = unseen && !(level == PF_EXHAUSTIVE && linked);
            level = committed > 0 ? PF_FAST : medium ? PF_MEDIUM : stalled;
            unseen = committed > 0 || (unseen && !medium);
            if (level == PF_MEDIUM)
            {
                cycle_start = nonzeros(run);
                cycle_coords = cone_coordinates(run);
            }
        }
        else if (!progressed(run, before, cols, coords))
        {
            /* a cycle progressed: 5% of the nonzeros, or a cone coordinate */
            const bool cycle = cycle_start < 0 ||
                               reduced_enough(cycle_start, nonzeros(run)) ||
                               cone_coordinates(run) < cycle_coords;
            level = cycle ? PF_MEDIUM : PF_EXHAUSTIVE;
            if (cycle)
            {
                cycle_start = nonzeros(run);
                cycle_coords = cone_coordinates(run);
            }
        }
    }
    PfStatus status = PF_OK;
    int64_t committed = 0;
    retire(run);
    status = run_level(run, PF_FINAL, &committed);
    return status == PF_OK ? run_trivial(run) : status;
}

static void free_run(PfRun *run)
{
    for (int32_t r = 0; run->memo && r < run->n_rules; ++r) free(run->memo[r]);
    for (int32_t r = 0; run->state && r < run->n_rules; ++r)
        if (run->state[r]) run->state[r]->release(run->state[r]);
    free(run->memo);
    free(run->state);
    free(run->altering);
    free(run->subscriber);
    free(run->owner);
    pf_int_free(&run->rows);
    pf_int_free(&run->cols);
    pf_int_free(&run->altered_rows);
    pf_int_free(&run->altered_cols);
    pf_int_free(&run->cones);
    pf_int_free(&run->affine);
    pf_int_free(&run->altered_cones);
    pf_int_free(&run->altered_affine);
    pf_first_lines_free(&run->first);
    pf_plans_free(&run->plans);
}

PfStatus pf_schedule(PfWorkspace *ws, const PfOptions *options,
                     PfScheduleStats *stats)
{
    memset(stats, 0, sizeof(*stats));
    PfRun run = {0};
    run.ws = ws;
    run.options = options;
    run.rules = pf_rules(&run.n_rules);
    run.stats = stats;
    const double started = pf_seconds();
    run.deadline = started + options->time_limit;
    const size_t rules = (size_t) (run.n_rules > 0 ? run.n_rules : 1);
    run.owner = malloc(rules * sizeof(int32_t));
    run.subscriber = malloc(rules * sizeof(int32_t));
    run.altering = malloc(rules * sizeof(int32_t));
    run.memo = calloc(rules, sizeof(uint8_t *));
    run.state = calloc(rules, sizeof(PfRuleState *));
    stats->rules = calloc(rules, sizeof(PfRuleStats));
    if (!run.owner || !run.subscriber || !run.altering || !run.memo || !run.state ||
        !stats->rules)
    {
        free_run(&run);
        return PF_NO_MEMORY;
    }
    stats->n_rules = run.n_rules;
    for (int32_t r = 0; r < run.n_rules; ++r)
    {
        run.subscriber[r] = run.altering[r] = -1;
        stats->rules[r].name = run.rules[r]->name;
        const PfRule *owner = pf_rule_shares(run.rules[r]);
        run.owner[r] = r;
        for (int32_t o = 0; o < run.n_rules; ++o)
            if (run.rules[o] == owner) run.owner[r] = o;
    }
    const PfStatus status = run_levels(&run);
    stats->seconds = pf_seconds() - started;
    stats->support = pf_support_stats(ws);
    free_run(&run);
    return status;
}

void pf_schedule_stats_free(PfScheduleStats *stats)
{
    free(stats->rules);
    memset(stats, 0, sizeof(*stats));
}

/* Sorts n ids of [0, bound) in increasing order without repeats, and returns how
 * many are left, in linear time. Many ids, a 64th of the bound or more, are marked
 * in a map of a byte per id, which is read eight bytes at a time. Fewer are sorted
 * by their bytes, the lowest first, each pass a stable distribution through
 * `scratch` (n more) and as many passes as the largest id has bytes; then their
 * repeats go. */
static int64_t sort_ids(int32_t *ids, int64_t n, int32_t bound, int32_t *scratch)
{
    uint8_t *mark = n >= bound / 64 ? calloc((size_t) bound / 8 + 1, 8) : NULL;
    if (mark)
    {
        for (int64_t k = 0; k < n; ++k) mark[ids[k]] = 1;
        int64_t count = 0;
        for (int64_t w = 0; w < bound; w += 8)
        {
            uint64_t word;
            memcpy(&word, mark + w, sizeof word);
            if (word == 0) continue;
            for (int64_t b = w; b < w + 8; ++b)
                if (mark[b]) ids[count++] = (int32_t) b;
        }
        free(mark);
        return count;
    }
    int32_t largest = 0;
    for (int64_t k = 0; k < n; ++k) largest = ids[k] > largest ? ids[k] : largest;
    int32_t *from = ids, *to = scratch;
    for (int shift = 0; shift < 31 && (largest >> shift) > 0; shift += 8)
    {
        int64_t start[257] = {0};
        for (int64_t k = 0; k < n; ++k) ++start[((from[k] >> shift) & 255) + 1];
        for (int d = 0; d < 256; ++d) start[d + 1] += start[d];
        for (int64_t k = 0; k < n; ++k)
            to[start[(from[k] >> shift) & 255]++] = from[k];
        int32_t *sorted = to;
        to = from;
        from = sorted;
    }
    if (from != ids) memcpy(ids, from, (size_t) n * sizeof(int32_t));
    int64_t kept = 0;
    for (int64_t k = 0; k < n; ++k)
        if (kept == 0 || ids[k] != ids[kept - 1]) ids[kept++] = ids[k];
    return kept;
}

PfStatus pf_sort_ids(PfIntVec *ids, int32_t bound)
{
    if (pf_int_reserve(ids, 2 * ids->count) != PF_OK) return PF_NO_MEMORY;
    ids->count = sort_ids(ids->data, ids->count, bound, ids->data + ids->count);
    return PF_OK;
}

uint8_t *pf_rule_memo(const PfContext *ctx)
{
    if (!ctx->memo) return NULL;
    if (!*ctx->memo)
        *ctx->memo = calloc((size_t) (ctx->ws->n > 0 ? ctx->ws->n : 1), 1);
    return *ctx->memo;
}

PfStatus pf_rows_of_singletons(const PfContext *ctx, PfIntVec *rows)
{
    const PfWorkspace *ws = ctx->ws;
    rows->count = 0;
    /* the rows, and room to sort them */
    if (pf_int_reserve(rows, 2 * (ctx->n_rows + ctx->n_cols)) != PF_OK)
        return PF_NO_MEMORY;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (pf_ws_col_live(ws, j) && pf_ws_col_len(ws, j) == 1)
            rows->data[rows->count++] = pf_matrix_cols(&ws->AT, j)[0];
    }
    for (int64_t k = 0; k < ctx->n_rows; ++k)
        rows->data[rows->count++] = ctx->rows[k];
    rows->count = sort_ids(rows->data, rows->count, ws->m, rows->data + rows->count);
    return PF_OK;
}
