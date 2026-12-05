/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Activity propagation: not implemented yet (milestone M1). */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_propagation != 0.0;
}

static void find(const PfContext *ctx)
{
    (void) ctx;
}

const PfRule pf_rule_propagation = {
    "propagation", PF_MEDIUM, PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_ROW_SIDES),
    enabled, find};
