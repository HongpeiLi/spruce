/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PF_STATUS_H
#define PF_STATUS_H

/* Outcome of an internal operation. A primitive that returns PF_REJECTED left the
 * workspace unchanged; PF_INFEASIBLE and PF_UNBOUNDED are proofs about the problem.
 */
typedef enum
{
    PF_OK = 0,
    PF_REJECTED,
    PF_INFEASIBLE,
    PF_UNBOUNDED,
    PF_INVALID,
    PF_NO_MEMORY
} PfStatus;

#endif
