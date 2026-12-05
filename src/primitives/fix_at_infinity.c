/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* fix_at_infinity: not implemented yet (milestone M1); every call is rejected. */

#include "primitives.h"

PfStatus pf_fix_at_infinity(PfWorkspace *ws, int32_t j, PfSide side)
{
    (void) ws;
    (void) j;
    (void) side;
    return PF_REJECTED;
}

const PfRecordOps pf_fix_at_infinity_ops = {
    "fix_at_infinity", 0, NULL, NULL, NULL, NULL};
