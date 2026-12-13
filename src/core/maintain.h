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

/* The activity of row i of A or of G (M), exactly: term by term in compensated
 * sums. */
PfActivity pf_line_activity(const PfWorkspace *ws, const PfMatrix *M, int32_t i);

static inline PfActivity pf_activity_exact(const PfWorkspace *ws, int32_t i)
{
    return pf_line_activity(ws, &ws->A, i);
}

/* Entry (i, col) of A, or of G when `affine`, appears (sign = +1) or goes (-1):
 * the cone entries of row i follow when col, of tag `tag`, is a coordinate of a
 * direct cone. */
static inline void pf_cone_entry_add(PfWorkspace *ws, bool affine, int32_t i,
                                     int32_t col, PfColTag tag, int32_t sign)
{
    if (!(tag & PF_COL_IN_CONE) || sign == 0) return;
    PfConeEntries *count = &(affine ? ws->g_cone_entries : ws->cone_entries)[i];
    count->entries += sign;
    count->weighed += sign * pf_cone_weighs(&ws->cones, col);
}

/* Adds (sign = +1) or removes (sign = -1) one entry's contribution to an activity.
 */
static inline void pf_activity_add(PfActivity *act, PfContribution part,
                                   int32_t sign)
{
    if (part.min_inf)
        act->inf_min += sign;
    else
        act->min += sign * part.min;
    if (part.max_inf)
        act->inf_max += sign;
    else
        act->max += sign * part.max;
}

/* Reports that the coefficients of row i of A, or of row r of G, changed, and
 * advances its epoch (design §6.5). */
static inline void pf_coefs_changed(PfWorkspace *ws, int32_t i)
{
    ++ws->epoch[i];
    pf_changes_emit(&ws->changes, PF_ROW_COEFS, i);
}

static inline void pf_affine_coefs_changed(PfWorkspace *ws, int32_t r)
{
    ++ws->g_epoch[r];
    pf_changes_emit(&ws->changes, PF_AFFINE_COEFS, r);
}

/* The activity of row r of G, exactly; and the bookkeeping after `updates`
 * incremental updates of it, as for a row of A. */
static inline PfActivity pf_affine_activity_exact(const PfWorkspace *ws, int32_t r)
{
    return pf_line_activity(ws, &ws->G, r);
}

void pf_affine_activity_changed(PfWorkspace *ws, int32_t r, int64_t updates);

/* Keeps the tag PF_COL_IN_G of column j after its entries of G changed, and
 * reports the change as one of its locks (design §6.3). */
void pf_affine_col_changed(PfWorkspace *ws, int32_t j);

/* pf_ws_combine_rows with the target's entries found through a position map over
 * the target (by_map) or through the shorter of the target and each column; it
 * picks the cheaper way. Both visit the same entries in the same order and leave
 * the same state; exposed for the tests that compare them. */
void pf_ws_combine_with(PfWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate, bool by_map);

#endif
