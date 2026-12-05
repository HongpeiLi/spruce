/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Redundant bounds: not implemented yet (milestone M1). */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->relax_bounds != 0.0;
}

static void find(const PfContext *ctx)
{
    (void) ctx;
}

const PfRule pf_rule_relax_bounds = {"relax_bounds", PF_FINAL,
                                     PF_CHANGE(PF_COL_BOUNDS), enabled, find};
