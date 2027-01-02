/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The batch stage: a stage before the workspace (api/stage.h) that reduces a huge
 * linear program by passes over all of its rows and all of its columns.
 *
 * The workspace applies one step at a time, keeps every derived fact of the problem
 * current, and follows what each step enables. That is right for the long tail of a
 * presolve and slow for its bulk, where millions of rows and columns go for the same
 * few reasons. Those reasons are decided here for every line at once, by the same
 * functions of its numbers (core/verdicts.h), and the steps of a pass are recorded
 * together. What takes more than one line to decide, and chains that free one line
 * after the other, are left to the workspace, which takes what this stage leaves. */

#ifndef SP_BATCH_H
#define SP_BATCH_H

#include "api/stage.h"
#include "batch/flat.h"

typedef struct
{
    int64_t rows, cols, entries; /* left */
    int64_t rounds;
    int64_t steps[SP_BATCH_RULE_COUNT]; /* per rule */
    uint32_t settled; /* a bit per rule that would find nothing in what is left */
    double seconds;
} SpBatchStats;

/* Whether the stage takes the problem: a linear program of batch_min_nonzeros
 * entries or more. */
bool sp_batch_takes(const SpModel *input, const SpOptions *options);

/* Rounds of a pass over the rows and one over the columns, until one changes nothing
 * that the next could take up, or batch_idle_rounds of them in a row did little.
 * SP_OK when a problem is left, in *left in the form of an input; SP_REJECTED when
 * the stage found nothing, and then *stats says what is settled in the input;
 * SP_INFEASIBLE or SP_UNBOUNDED (an improving ray); SP_NO_MEMORY. On any status but
 * SP_OK there is nothing in *left and nothing in the stage. */
SpStatus sp_batch_run(SpStage *stage, const SpModel *input, const SpOptions *options,
                      SpPool *pool, SpBatchStats *stats, SpModel *left);

/* Adds the steps, rounds and time of the stage to those of a schedule, each rule's
 * to the rule of the same name. */
void sp_batch_count(const SpBatchStats *stats, SpScheduleStats *to);

/* The settled rules by their places among those of the workspace stage
 * (sp_schedule). */
uint64_t sp_batch_settled(const SpBatchStats *stats);

#endif
