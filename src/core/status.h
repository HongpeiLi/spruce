/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef SP_STATUS_H
#define SP_STATUS_H

/* Outcome of an internal operation. A primitive that returns SP_REJECTED left the
 * workspace unchanged; SP_INFEASIBLE and SP_UNBOUNDED are proofs about the
 * problem. */
typedef enum
{
    SP_OK = 0,
    SP_REJECTED,
    SP_INFEASIBLE,
    SP_UNBOUNDED,
    SP_INVALID,
    SP_NO_MEMORY
} SpStatus;

#endif
