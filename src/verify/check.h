/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What spruce_evaluate accepts: the contract of spruce.h, checked in full before any
 * entry is read, so that evaluation never reads out of bounds or measures a model
 * whose meaning is ambiguous. */

#ifndef PF_VERIFY_CHECK_H
#define PF_VERIFY_CHECK_H

#include "spruce/spruce.h"

#include <stdbool.h>
#include <stdint.h>

/* Whether the problem keeps the contract: consistent dimensions; CSR arrays with
 * monotone row starts, columns in range and no duplicates; Q square and upper
 * triangular; finite data; each lower bound or side finite or -inf and each upper
 * one finite or +inf; D nonnegative; valid cones, direct ones over disjoint
 * columns, with free bounds on members of cones other than the nonnegative orthant;
 * affine cone dimensions summing to the rows of G. `mark` has room for n entries. */
bool pf_verify_check_problem(const SpruceProblem *problem, int32_t *mark);

/* Whether the point holds every vector the kind reads: x and z have n entries, y
 * one per row of A, affine_z one per row of G; an empty vector may be NULL. */
bool pf_verify_check_point(const SpruceProblem *problem, SpruceRecovery kind,
                           const SprucePointView *point);

/* Whether every entry the kind reads is finite. */
bool pf_verify_point_finite(const SpruceProblem *problem, SpruceRecovery kind,
                            const SprucePointView *point);

#endif
