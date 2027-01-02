/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "batch.h"
#include "core/clock.h"
#include "rounds.h"

#include <string.h>

bool sp_batch_takes(const SpModel *input, const SpOptions *options)
{
    return (double) input->A.nnz >= options->batch_min_nonzeros && input->m > 0 &&
           input->Q.rows == 0 && input->R.rows == 0 && input->n_cones == 0 &&
           input->n_affine == 0;
}

/* The rules that find nothing more once a round has settled the problem: all but
 * those of which the passes leave something to the workspace stage. */
static uint32_t settled_rules(const SpBatch *b)
{
    uint32_t settled = b->f.rules;
    if (b->to_infinity > 0) settled &= ~(1u << SP_BATCH_DUAL_FIXING);
    if (b->small_pivots > 0) settled &= ~(1u << SP_BATCH_SINGLETON_INEQUALITIES);
    return settled;
}

/* Rounds until the problem is settled: when the rows gave nothing up, the columns
 * changed nothing, and none of them became the only row's, the rows would be judged
 * on the same bounds again. Or until batch_idle_rounds in a row did little, each in
 * fewer steps than round_progress of the lines and with less than that share of the
 * entries gone: what they would still find, a step or a few per round, is what the
 * workspace is for. The columns that the last pass fixed are then taken out of the
 * sides. */
static SpStatus run_rounds(SpBatch *b, const SpOptions *options, double deadline,
                           SpBatchStats *stats)
{
    const double share = options->round_progress;
    for (double idle = 0.0;;)
    {
        const double lines = (double) (b->rows + b->cols);
        const double entries = (double) b->entries;
        const int64_t steps = sp_batch_steps(b);
        SpStatus status = sp_batch_rows(b);
        if (status == SP_OK) status = sp_batch_cols(b);
        if (status != SP_OK) return status;
        ++stats->rounds;
        if (b->found == 0 && b->alone == 0)
        {
            stats->settled = settled_rules(b);
            return SP_OK;
        }
        const bool little = (double) (sp_batch_steps(b) - steps) < share * lines &&
                            entries - (double) b->entries < share * entries;
        idle = little ? idle + 1.0 : 0.0;
        if (idle < options->batch_idle_rounds && sp_seconds() < deadline) continue;
        return b->fixed > 0 ? sp_batch_rows(b) : SP_OK;
    }
}

SpStatus sp_batch_run(SpStage *stage, const SpModel *input, const SpOptions *options,
                      SpPool *pool, SpBatchStats *stats, SpModel *left)
{
    const double started = sp_seconds();
    memset(stats, 0, sizeof(*stats));
    memset(left, 0, sizeof(*left));
    SpBatch b;
    SpStatus status = sp_batch_open(&b, input, options, pool, &stage->tape);
    if (status == SP_OK)
        status = run_rounds(&b, options, started + options->time_limit, stats);
    if (status == SP_OK)
        status =
            sp_batch_steps(&b) > 0 ? sp_batch_leave(&b, stage, left) : SP_REJECTED;
    stats->rows = b.rows;
    stats->cols = b.cols;
    stats->entries = b.entries;
    memcpy(stats->steps, b.steps, sizeof(stats->steps));
    sp_batch_close(&b);
    if (status != SP_OK) sp_stage_free(stage);
    /* without memory nothing that it did stands: the next stage takes the input */
    if (status == SP_NO_MEMORY) memset(stats, 0, sizeof(*stats));
    stats->seconds = sp_seconds() - started;
    return status;
}

static const char *const names[] = {
#define SP_BATCH_RULE(name, option) #option,
    SP_BATCH_RULES(SP_BATCH_RULE)
#undef SP_BATCH_RULE
};

uint64_t sp_batch_settled(const SpBatchStats *stats)
{
    int32_t count;
    const SpRule *const *rules = sp_rules(&count);
    uint64_t settled = 0;
    for (int k = 0; k < SP_BATCH_RULE_COUNT; ++k)
        for (int32_t r = 0; r < count; ++r)
            if (strcmp(rules[r]->name, names[k]) == 0)
                settled |= (uint64_t) (stats->settled >> k & 1u) << r;
    return settled;
}

void sp_batch_count(const SpBatchStats *stats, SpScheduleStats *to)
{
    for (int k = 0; k < SP_BATCH_RULE_COUNT; ++k)
        for (int32_t r = 0; r < to->n_rules; ++r)
            if (strcmp(to->rules[r].name, names[k]) == 0)
                to->rules[r].steps += stats->steps[k];
    to->rounds += stats->rounds;
    to->seconds += stats->seconds;
}
