/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef SP_BITS_H
#define SP_BITS_H

#include <stdint.h>

/* The place of the lowest bit of a word that has one: a count of trailing zeros,
 * or, without one, its isolated bit times a de Bruijn sequence, which has a
 * different six leading bits for each place. */
static inline int32_t sp_lowest_bit(uint64_t word)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(word);
#else
    static const uint8_t place[64] = {
        0,  1,  2,  53, 3,  7,  54, 27, 4,  38, 41, 8,  34, 55, 48, 28,
        62, 5,  39, 46, 44, 42, 22, 9,  24, 35, 59, 56, 49, 18, 29, 11,
        63, 52, 6,  26, 37, 40, 33, 47, 61, 45, 43, 21, 23, 58, 17, 10,
        51, 25, 36, 32, 60, 20, 57, 16, 50, 31, 19, 15, 30, 14, 13, 12};
    return place[(word & (~word + 1)) * 0x022FDD63CC95386Dull >> 58];
#endif
}

#endif
