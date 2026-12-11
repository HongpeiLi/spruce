/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Helpers shared by the construction and the maintenance of the workspace. */

#ifndef PF_MAINTAIN_H
#define PF_MAINTAIN_H

#include "workspace.h"

#include <math.h>

#define PF_SIDE_TAGS (PF_ROW_LOWER_INF | PF_ROW_UPPER_INF | PF_ROW_EQ)
#define PF_BOUND_TAGS                                                               \
    (PF_COL_LOWER_INF | PF_COL_UPPER_INF | PF_COL_LOWER_HUGE | PF_COL_UPPER_HUGE)

/* Incremental updates an activity accepts before it is recomputed exactly: as many
 * as its row has entries, and at least this many. An update is the change of one
 * entry's contribution. */
#define PF_ACTIVITY_REFRESH 64

static inline PfRowTag pf_row_tags(double lo, double hi)
{
    PfRowTag tag = 0;
    if (isinf(lo)) tag |= PF_ROW_LOWER_INF;
    if (isinf(hi)) tag |= PF_ROW_UPPER_INF;
    if (lo == hi) /* set exactly by the primitive that closes a row */
        tag |= PF_ROW_EQ;
    return tag;
}

static inline PfColTag pf_col_bound_tags(double lo, double hi, const PfNumerics *nm)
{
    PfColTag tag = 0;
    if (isinf(lo))
        tag |= PF_COL_LOWER_INF;
    else if (pf_huge(lo, nm))
        tag |= PF_COL_LOWER_HUGE;
    if (isinf(hi))
        tag |= PF_COL_UPPER_INF;
    else if (pf_huge(hi, nm))
        tag |= PF_COL_UPPER_HUGE;
    return tag;
}

/* Adds (sign = +1) or removes (sign = -1) the locks one entry of a row puts on its
 * column: increasing a column with a positive coefficient is blocked by a finite
 * upper side. */
static inline void pf_lock_update(PfLocks *locks, double a, PfRowTag tag,
                                  int32_t sign)
{
    const int32_t lower = !(tag & PF_ROW_LOWER_INF),
                  upper = !(tag & PF_ROW_UPPER_INF);
    locks->up += sign * (a > 0.0 ? upper : lower);
    locks->down += sign * (a > 0.0 ? lower : upper);
}

PfActivity pf_activity_exact(const PfWorkspace *ws, int32_t i);

/* pf_ws_combine_rows with the target's entries found through a position map over
 * the target (by_map) or through the shorter of the target and each column; it
 * picks the cheaper way. Both visit the same entries in the same order and leave
 * the same state; exposed for the tests that compare them. */
void pf_ws_combine_with(PfWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate, bool by_map);

#endif
