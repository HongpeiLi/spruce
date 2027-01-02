/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Helpers shared by the construction and the maintenance of the workspace. */

#ifndef SP_MAINTAIN_H
#define SP_MAINTAIN_H

#include "workspace.h"

#include <math.h>

#define SP_SIDE_TAGS (SP_ROW_LOWER_INF | SP_ROW_UPPER_INF | SP_ROW_EQ)
#define SP_BOUND_TAGS                                                               \
    (SP_COL_LOWER_INF | SP_COL_UPPER_INF | SP_COL_LOWER_HUGE | SP_COL_UPPER_HUGE)

static inline SpRowTag sp_row_tags(double lo, double hi)
{
    SpRowTag tag = 0;
    if (isinf(lo)) tag |= SP_ROW_LOWER_INF;
    if (isinf(hi)) tag |= SP_ROW_UPPER_INF;
    if (lo == hi) /* set exactly by the primitive that closes a row */
        tag |= SP_ROW_EQ;
    return tag;
}

static inline SpColTag sp_col_bound_tags(double lo, double hi, const SpNumerics *nm)
{
    SpColTag tag = 0;
    if (isinf(lo))
        tag |= SP_COL_LOWER_INF;
    else if (sp_huge(lo, nm))
        tag |= SP_COL_LOWER_HUGE;
    if (isinf(hi))
        tag |= SP_COL_UPPER_INF;
    else if (sp_huge(hi, nm))
        tag |= SP_COL_UPPER_HUGE;
    return tag;
}

/* Adds (sign = +1) or removes (sign = -1) the locks one entry of a row puts on its
 * column: increasing a column with a positive coefficient is blocked by a finite
 * upper side. */
static inline void sp_lock_update(SpLocks *locks, double a, SpRowTag tag,
                                  int32_t sign)
{
    const int32_t lower = !(tag & SP_ROW_LOWER_INF),
                  upper = !(tag & SP_ROW_UPPER_INF);
    locks->up += sign * (a > 0.0 ? upper : lower);
    locks->down += sign * (a > 0.0 ? lower : upper);
}

/* The activity of row i of A or of G (M), exactly: term by term in compensated
 * sums. */
SpActivity sp_line_activity(const SpWorkspace *ws, const SpMatrix *M, int32_t i);

static inline SpActivity sp_activity_exact(const SpWorkspace *ws, int32_t i)
{
    return sp_line_activity(ws, &ws->A, i);
}

/* Entry (i, col) of A, or of G when `affine`, appears (sign = +1) or goes (-1):
 * the cone entries of row i follow when col, of tag `tag`, is a coordinate of a
 * direct cone. */
static inline void sp_cone_entry_add(SpWorkspace *ws, bool affine, int32_t i,
                                     int32_t col, SpColTag tag, int32_t sign)
{
    if (!(tag & SP_COL_IN_CONE) || sign == 0) return;
    SpConeEntries *count = &(affine ? ws->g_cone_entries : ws->cone_entries)[i];
    count->entries += sign;
    count->weighed += sign * sp_cone_weighs(&ws->cones, col);
}

/* The bound of the entries of an activity's row, if known, follows an entry a that
 * joins. */
static inline void sp_activity_raise(SpActivity *act, double a)
{
    if (act->top > 0.0f && fabs(a) > act->top) act->top = sp_float_up(fabs(a));
}

/* Whether the entries a combination writes in row i of M, whose activity is *act,
 * are at least `tiny` times the largest the row then holds, those it held before
 * included. Without a pass over the row, which is long then, act->top settles nearly
 * every test; the row is read only when that is not known or the test fails, and
 * act->top is that of its entries again. */
bool sp_large_enough(const SpMatrix *M, int32_t i, SpActivity *act,
                     const SpWritten *written, double tiny);

/* Adds (sign = +1) or removes (sign = -1) one entry's contribution to an
 * activity. */
static inline void sp_activity_add(SpActivity *act, SpContribution part,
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

/* Marks row i of A as no longer the input's: an entry or a side of it changed. A
 * change of its cone's slots alone (sp_coefs_changed of a cone change) leaves it
 * the input's. */
static inline void sp_row_rewritten(SpWorkspace *ws, int32_t i)
{
    ws->row_tag[i] |= SP_ROW_REWRITTEN;
}

/* Reports that the coefficients of row i of A, or of row r of G, changed, and
 * advances its epoch. */
static inline void sp_coefs_changed(SpWorkspace *ws, int32_t i)
{
    ++ws->epoch[i];
    sp_changes_emit(&ws->changes, SP_ROW_COEFS, i);
}

static inline void sp_affine_coefs_changed(SpWorkspace *ws, int32_t r)
{
    ++ws->g_epoch[r];
    sp_changes_emit(&ws->changes, SP_AFFINE_COEFS, r);
}

/* The activity of row r of G, exactly; and the bookkeeping after `updates`
 * incremental updates of it, as for a row of A. */
static inline SpActivity sp_affine_activity_exact(const SpWorkspace *ws, int32_t r)
{
    return sp_line_activity(ws, &ws->G, r);
}

void sp_affine_activity_changed(SpWorkspace *ws, int32_t r, int64_t updates);

/* Keeps the tag SP_COL_IN_G of column j after its entries of G changed, and
 * reports the change as one of its locks. */
void sp_affine_col_changed(SpWorkspace *ws, int32_t j);

/* sp_ws_combine_rows with the target's entries found through a position map over
 * the target (by_map) or through the shorter of the target and each column; it
 * picks the cheaper way. Both visit the same entries in the same order and leave
 * the same state; exposed for the tests that compare them. */
void sp_ws_combine_with(SpWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate, bool by_map);

#endif
