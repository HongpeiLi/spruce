/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Redundant rows and sides: not implemented yet (milestone M1). */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_redundant_rows != 0.0;
}

static void find(const PfContext *ctx)
{
    (void) ctx;
}

const PfRule pf_rule_redundant_rows = {
    "redundant_rows", PF_MEDIUM,
    PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_ROW_SIDES), enabled, find};
