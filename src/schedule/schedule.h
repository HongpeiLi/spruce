/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The schedule (design §9): rules run by level until progress stalls. */

#ifndef PF_SCHEDULE_H
#define PF_SCHEDULE_H

#include "core/support.h"
#include "rule.h"

typedef struct
{
    const char *name;
    int64_t calls, plans, steps, rejected;
    int64_t nonzeros; /* of A and G, net, that its commits removed */
    double seconds;
} PfRuleStats;

typedef struct
{
    int32_t n_rules;
    PfRuleStats *rules; /* one per rule of pf_rules, in that order */
    int64_t rounds;
    double seconds;
    PfSupportStats support; /* the support cache's rows filled and slices tested */
} PfScheduleStats;

/* Runs the rules on the workspace. Returns PF_OK, PF_INFEASIBLE, PF_UNBOUNDED (an
 * improving ray), or PF_NO_MEMORY. */
PfStatus pf_schedule(PfWorkspace *ws, const PfOptions *options,
                     PfScheduleStats *stats);

void pf_schedule_stats_free(PfScheduleStats *stats);

#endif
