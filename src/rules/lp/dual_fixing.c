/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Dual fixing: not implemented yet (milestone M1). */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_dual_fixing != 0.0;
}

static void find(const PfContext *ctx)
{
    (void) ctx;
}

const PfRule pf_rule_dual_fixing = {"dual_fixing", PF_TRIVIAL,
                                    PF_CHANGE(PF_COL_COST) | PF_CHANGE(PF_COL_LOCKS),
                                    enabled, find};
