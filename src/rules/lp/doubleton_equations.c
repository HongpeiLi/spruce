/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Doubleton equations: not implemented yet (milestone M1). */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_doubleton_equations != 0.0;
}

static void find(const PfContext *ctx)
{
    (void) ctx;
}

const PfRule pf_rule_doubleton_equations = {
    "doubleton_equations", PF_FAST, PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_SIDES),
    enabled, find};
