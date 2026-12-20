/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The schedule (design §9): rules run by level until progress stalls. */

#ifndef SP_SCHEDULE_H
#define SP_SCHEDULE_H

#include "core/support.h"
#include "rule.h"

typedef struct
{
    const char *name;
    int64_t calls, plans, steps, rejected;
    int64_t nonzeros; /* of A and G, net, that its commits removed */
    double seconds;
} SpRuleStats;

typedef struct
{
    int32_t n_rules;
    SpRuleStats *rules; /* one per rule of sp_rules, in that order */
    int64_t rounds;
    double seconds;
    SpSupportStats support; /* the support cache's rows filled and slices tested */
} SpScheduleStats;

/* Runs the rules on the workspace. Returns SP_OK, SP_INFEASIBLE, SP_UNBOUNDED (an
 * improving ray), or SP_NO_MEMORY. */
SpStatus sp_schedule(SpWorkspace *ws, const SpOptions *options,
                     SpScheduleStats *stats);

void sp_schedule_stats_free(SpScheduleStats *stats);

#endif
