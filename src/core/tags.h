/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Row and column tags (design §6.2). A tag is a set of bits; facts that are cheap to
 * test and read often live here rather than in separate arrays. */

#ifndef PF_TAGS_H
#define PF_TAGS_H

#include <stdbool.h>
#include <stdint.h>

typedef uint8_t PfRowTag;
enum
{
    PF_ROW_LOWER_INF = 1u << 0, /* lower side is -inf */
    PF_ROW_UPPER_INF = 1u << 1, /* upper side is +inf */
    PF_ROW_EQ = 1u << 2,        /* lower side == upper side */
    PF_ROW_GENERATED = 1u << 3, /* appended by a primitive, not an input row */
    PF_ROW_INACTIVE = 1u << 4
};

typedef uint16_t PfColTag;
enum
{
    PF_COL_LOWER_INF = 1u << 0,
    PF_COL_UPPER_INF = 1u << 1,
    PF_COL_LOWER_HUGE = 1u << 2, /* finite but too large for activities */
    PF_COL_UPPER_HUGE = 1u << 3,
    PF_COL_IN_CONE =
        1u << 4, /* member of a direct cone other than the nonnegative orthant */
    PF_COL_IN_Q = 1u << 5,
    PF_COL_IN_R = 1u << 6,
    PF_COL_IN_G = 1u << 7,
    PF_COL_FIXED = 1u << 8,
    PF_COL_SUBSTITUTED = 1u << 9,
    PF_COL_INACTIVE = PF_COL_FIXED | PF_COL_SUBSTITUTED
};

/* Rows of G. A row keeps its input index to the end; one that leaves G is inactive,
 * and moved when it became a row of A (design §6.7). */
typedef uint8_t PfAffineTag;
enum
{
    PF_AFF_INACTIVE = 1u << 0,
    PF_AFF_MOVED = 1u << 1
};

static inline bool pf_row_active(PfRowTag tag)
{
    return !(tag & PF_ROW_INACTIVE);
}
static inline bool pf_col_active(PfColTag tag)
{
    return !(tag & PF_COL_INACTIVE);
}
static inline bool pf_affine_active(PfAffineTag tag)
{
    return !(tag & PF_AFF_INACTIVE);
}

/* A column whose gradient is its constant cost (design §6.2): the rules that argue
 * from costs (dual fixing, fix_at_infinity, the singleton columns whose cost settles
 * a side) and the merge of parallel columns take only these. */
static inline bool pf_col_linear(PfColTag tag)
{
    return !(tag & (PF_COL_IN_CONE | PF_COL_IN_Q | PF_COL_IN_R | PF_COL_IN_G));
}

/* A column that an affine expression may replace (design §6.2): substitution
 * rewrites Q, R and G with it. Coordinates of direct cones keep their place: the
 * reduced cone needs them as free columns. */
static inline bool pf_col_substitutable(PfColTag tag)
{
    return !(tag & PF_COL_IN_CONE);
}

/* A column in a quadratic term: a substitution of it writes its row into Q or R. */
static inline bool pf_col_quadratic(PfColTag tag)
{
    return (tag & (PF_COL_IN_Q | PF_COL_IN_R)) != 0;
}

/* A bound usable in activities: finite and not huge. */
static inline bool pf_col_lower_usable(PfColTag tag)
{
    return !(tag & (PF_COL_LOWER_INF | PF_COL_LOWER_HUGE));
}

static inline bool pf_col_upper_usable(PfColTag tag)
{
    return !(tag & (PF_COL_UPPER_INF | PF_COL_UPPER_HUGE));
}

#endif
