/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Parallel rows: not implemented yet (milestone M1). */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_parallel_rows != 0.0;
}

static void find(const PfContext *ctx)
{
    (void) ctx;
}

const PfRule pf_rule_parallel_rows = {"parallel_rows", PF_MEDIUM,
                                      PF_CHANGE(PF_ROW_COEFS), enabled, find};
