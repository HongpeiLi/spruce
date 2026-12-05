/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Parallel columns: not implemented yet (milestone M1). */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_parallel_columns != 0.0;
}

static void find(const PfContext *ctx)
{
    (void) ctx;
}

const PfRule pf_rule_parallel_columns = {
    "parallel_columns", PF_MEDIUM, PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_COST),
    enabled, find};
