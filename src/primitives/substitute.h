/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What substitute.c shares with the block elimination (eliminate_block.c): the
 * substitution of the live lines, the precondition of pf_eliminate without its
 * count, and its commit. */

#ifndef PF_SUBSTITUTE_H
#define PF_SUBSTITUTE_H

#include "primitives.h"

/* The substitution of x_j through `row`, whose entry of x_j is `pivot`, from the
 * live lines: the row, and the lines of column j in Q (none without Q) and G. Its
 * arrays are those of the workspace: valid until it changes. */
PfSubstitution pf_live_substitution(const PfWorkspace *ws, int32_t j, int32_t row,
                                    double pivot);

/* Whether pf_eliminate's precondition holds for x_j and `row`, but for what its
 * count decides (the fill, and the tiny entries of the combinations), and whether
 * nothing of the row would be left: `row` an equality holding x_j, x_j
 * substitutable and implied free (no bound row), its pivot acceptable against the
 * row (pf_substitution_pivot) and against column j. */
bool pf_eliminate_admits(const PfWorkspace *ws, int32_t j, int32_t row);

/* pf_eliminate, x_j implied free, whose count the caller has settled: checks the
 * rest of the precondition again (PF_REJECTED, nothing changed), then records the
 * substitution, which leaves nothing of the row, and applies it. */
PfStatus pf_eliminate_settled(PfWorkspace *ws, int32_t j, int32_t row);

#endif
