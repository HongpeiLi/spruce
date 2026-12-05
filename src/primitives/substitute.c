/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* substitute: not implemented yet (milestone M1); every call is rejected. */

#include "primitives.h"

PfStatus pf_substitute(PfWorkspace *ws, int32_t j, int32_t row)
{
    (void) ws;
    (void) j;
    (void) row;
    return PF_REJECTED;
}

const PfRecordOps pf_substitute_ops = {"substitute", 0, NULL, NULL, NULL, NULL};
