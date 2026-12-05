/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Singleton columns: not implemented yet (milestone M1). */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_singleton_columns != 0.0;
}

static void find(const PfContext *ctx)
{
    (void) ctx;
}

const PfRule pf_rule_singleton_columns = {
    "singleton_columns", PF_FAST,
    PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_BOUNDS) | PF_CHANGE(PF_COL_COST),
    enabled, find};
