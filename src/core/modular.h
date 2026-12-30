/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Exact sums of doubles, modulo the prime p = 2^61 - 1.
 *
 * A finite double is m 2^e with integers m and e, and 2 is invertible modulo p, so
 * every double has a value modulo p, and that of a sum is the sum of those of its
 * terms, whatever their order: no rounding, no tolerance. Equal sums have equal
 * values; different ones agree by chance about once in p, or when they differ by a
 * multiple of p, as 1 and 2^61 do. Folding compares sums of coefficients so
 * (equitable.h), and its primitive then checks them in floating point (fold.c).
 *
 * Values are kept in [0, p). Multiplication by 2^e is a rotation of 61 bits. */

#ifndef SP_MODULAR_H
#define SP_MODULAR_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#define SP_MOD_BITS 61
#define SP_MOD_PRIME (((uint64_t) 1 << SP_MOD_BITS) - 1)

/* x below 2^64, folded once: below 2^61 + 8. */
static inline uint64_t sp_mod_fold(uint64_t x)
{
    return (x & SP_MOD_PRIME) + (x >> SP_MOD_BITS);
}

/* Any x below 2^64 modulo p. */
static inline uint64_t sp_mod_reduce(uint64_t x)
{
    x = sp_mod_fold(x);
    return x >= SP_MOD_PRIME ? x - SP_MOD_PRIME : x;
}

static inline uint64_t sp_mod_add(uint64_t a, uint64_t b)
{
    const uint64_t sum = a + b;
    return sum >= SP_MOD_PRIME ? sum - SP_MOD_PRIME : sum;
}

static inline uint64_t sp_mod_sub(uint64_t a, uint64_t b)
{
    return a >= b ? a - b : a + SP_MOD_PRIME - b;
}

/* a b in halves of 32 bits: with a = a1 2^32 + a0 and b likewise, a1 b1 2^64 = 8 a1
 * b1 and (a1 b0 + a0 b1) 2^32, whose upper part 2^61 folds back. The three parts and
 * the fold of a0 b0 sum to less than 2^63. */
static inline uint64_t sp_mod_mul_halves(uint64_t a, uint64_t b)
{
    const uint64_t a1 = a >> 32, a0 = a & 0xffffffffu;
    const uint64_t b1 = b >> 32, b0 = b & 0xffffffffu;
    const uint64_t cross = a1 * b0 + a0 * b1;
    const uint64_t low = cross & (((uint64_t) 1 << 29) - 1);
    return sp_mod_reduce((a1 * b1 << 3) + (cross >> 29) + (low << 32) +
                         sp_mod_fold(a0 * b0));
}

static inline uint64_t sp_mod_mul(uint64_t a, uint64_t b)
{
#if defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 Wide;
    const Wide product = (Wide) a * b;
    return sp_mod_reduce(((uint64_t) product & SP_MOD_PRIME) +
                         (uint64_t) (product >> SP_MOD_BITS));
#else
    return sp_mod_mul_halves(a, b);
#endif
}

/* A sum of products, reduced once in SP_MOD_TERMS terms: each product is below
 * 2^122, so that 128 bits hold that many and what the terms before left. */
#define SP_MOD_TERMS 32

typedef struct
{
#if defined(__SIZEOF_INT128__)
    __extension__ unsigned __int128 value;
    int32_t terms;
#else
    uint64_t value;
#endif
} SpModSum;

static inline uint64_t sp_mod_sum_value(const SpModSum *sum)
{
#if defined(__SIZEOF_INT128__)
    return sp_mod_reduce(((uint64_t) sum->value & SP_MOD_PRIME) +
                         ((uint64_t) (sum->value >> SP_MOD_BITS) & SP_MOD_PRIME) +
                         (uint64_t) (sum->value >> 2 * SP_MOD_BITS));
#else
    return sum->value;
#endif
}

static inline SpModSum sp_mod_sum(uint64_t initial)
{
    SpModSum sum = {.value = initial};
    return sum;
}

/* sum += a b */
static inline void sp_mod_sum_add(SpModSum *sum, uint64_t a, uint64_t b)
{
#if defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 Wide;
    sum->value += (Wide) a * b;
    if (++sum->terms < SP_MOD_TERMS) return;
    sum->value = sp_mod_sum_value(sum);
    sum->terms = 0;
#else
    sum->value = sp_mod_add(sum->value, sp_mod_mul(a, b));
#endif
}

/* A finite double modulo p, from its bits: m 2^e, e = biased - 1075, or -1074 for a
 * subnormal; 1098 = 18 * 61 makes the exponent positive. */
static inline uint64_t sp_mod_dyadic(double x)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    const uint32_t biased = (uint32_t) (bits >> 52) & 0x7ffu;
    const uint64_t fraction = bits & (((uint64_t) 1 << 52) - 1);
    const uint64_t m = biased ? fraction | (uint64_t) 1 << 52 : fraction;
    const uint32_t shift = ((biased ? biased : 1) + 1098 - 1075) % SP_MOD_BITS;
    const uint64_t r = ((m << shift) & SP_MOD_PRIME) | (m >> (SP_MOD_BITS - shift));
    return bits >> 63 && r ? SP_MOD_PRIME - r : r;
}

/* The same; a whole number below 2^60, as most coefficients are, is its own value,
 * at half the cost. */
static inline uint64_t sp_mod_double(double x)
{
    if (fabs(x) < 1152921504606846976.0)
    {
        const int64_t whole = (int64_t) x;
        if ((double) whole == x)
            return whole < 0 ? SP_MOD_PRIME - (uint64_t) -whole : (uint64_t) whole;
    }
    return sp_mod_dyadic(x);
}

/* A value that x stands for, at random among them all but the same in every run: the
 * finalizer of splitmix64, a bijection of 64 bits. */
static inline uint64_t sp_mod_scramble(uint64_t x)
{
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return sp_mod_reduce(x ^ (x >> 31));
}

/* The value that stands for `id` among those of its `kind`. */
static inline uint64_t sp_mod_name(uint32_t kind, uint32_t id)
{
    return sp_mod_scramble(((uint64_t) kind << 32 | id) + 0x9e3779b97f4a7c15ull);
}

#endif
