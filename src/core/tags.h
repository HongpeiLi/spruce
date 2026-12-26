/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Row and column tags. A tag is a set of bits; facts that are cheap to test and read
 * often live here rather than in separate arrays. */

#ifndef SP_TAGS_H
#define SP_TAGS_H

#include <stdbool.h>
#include <stdint.h>

typedef uint8_t SpRowTag;
enum
{
    SP_ROW_LOWER_INF = 1u << 0, /* lower side is -inf */
    SP_ROW_UPPER_INF = 1u << 1, /* upper side is +inf */
    SP_ROW_EQ = 1u << 2,        /* lower side == upper side */
    SP_ROW_GENERATED = 1u << 3, /* appended by a primitive, not an input row */
    SP_ROW_INACTIVE = 1u << 4,
    SP_ROW_REWRITTEN = 1u << 5 /* its entries or sides changed since the input */
};

typedef uint16_t SpColTag;
enum
{
    SP_COL_LOWER_INF = 1u << 0,
    SP_COL_UPPER_INF = 1u << 1,
    SP_COL_LOWER_HUGE = 1u << 2, /* finite but too large for activities */
    SP_COL_UPPER_HUGE = 1u << 3,
    SP_COL_IN_CONE =
        1u << 4, /* member of a direct cone other than the nonnegative orthant */
    SP_COL_IN_Q = 1u << 5,
    SP_COL_IN_R = 1u << 6,
    SP_COL_IN_G = 1u << 7,
    SP_COL_FIXED = 1u << 8,
    SP_COL_SUBSTITUTED = 1u << 9,
    SP_COL_INACTIVE = SP_COL_FIXED | SP_COL_SUBSTITUTED
};

/* Rows of G. A row keeps its input index to the end; one that leaves G is inactive,
 * and moved when it became a row of A. */
typedef uint8_t SpAffineTag;
enum
{
    SP_AFF_INACTIVE = 1u << 0,
    SP_AFF_MOVED = 1u << 1
};

static inline bool sp_row_active(SpRowTag tag)
{
    return !(tag & SP_ROW_INACTIVE);
}
static inline bool sp_col_active(SpColTag tag)
{
    return !(tag & SP_COL_INACTIVE);
}
static inline bool sp_affine_active(SpAffineTag tag)
{
    return !(tag & SP_AFF_INACTIVE);
}

/* A column whose gradient is its constant cost: the rules that argue from costs
 * (dual fixing, fix_at_infinity, the singleton columns whose cost settles a side)
 * and the merge of parallel columns take only these. */
static inline bool sp_col_linear(SpColTag tag)
{
    return !(tag & (SP_COL_IN_CONE | SP_COL_IN_Q | SP_COL_IN_R | SP_COL_IN_G));
}

/* A column that an affine expression may replace: substitution rewrites Q, R and G
 * with it. Coordinates of direct cones keep their place: the reduced cone needs them
 * as free columns. */
static inline bool sp_col_substitutable(SpColTag tag)
{
    return !(tag & SP_COL_IN_CONE);
}

/* A column in a quadratic term: a substitution of it writes its row into Q or R. */
static inline bool sp_col_quadratic(SpColTag tag)
{
    return (tag & (SP_COL_IN_Q | SP_COL_IN_R)) != 0;
}

/* A bound usable in activities: finite and not huge. */
static inline bool sp_col_lower_usable(SpColTag tag)
{
    return !(tag & (SP_COL_LOWER_INF | SP_COL_LOWER_HUGE));
}

static inline bool sp_col_upper_usable(SpColTag tag)
{
    return !(tag & (SP_COL_UPPER_INF | SP_COL_UPPER_HUGE));
}

#endif
