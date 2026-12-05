/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* merge: not implemented yet (milestone M1); every call is rejected. */

#include "primitives.h"

PfStatus pf_merge(PfWorkspace *ws, int32_t keep, int32_t drop, double scale)
{
    (void) ws;
    (void) keep;
    (void) drop;
    (void) scale;
    return PF_REJECTED;
}

const PfRecordOps pf_merge_ops = {"merge", 0, NULL, NULL, NULL, NULL};
