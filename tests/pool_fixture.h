/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What the tests on a pool share: a seeded generator, comparisons bit for bit, and
 * the pool configurations every test runs. */

#ifndef SP_TEST_POOL_FIXTURE_H
#define SP_TEST_POOL_FIXTURE_H

#include "core/matrix.h"
#include "core/pool.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static inline uint64_t next_random(uint64_t *state)
{
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state >> 33;
}

static inline int64_t below(uint64_t *state, int64_t n)
{
    return (int64_t) (next_random(state) % (uint64_t) n);
}

static inline bool same_bytes(const void *a, const void *b, int64_t count,
                              size_t size)
{
    return count <= 0 || memcmp(a, b, (size_t) count * size) == 0;
}

static inline bool same_csr(const SpCsr *a, const SpCsr *b)
{
    if (a->rows != b->rows || a->cols != b->cols || a->nnz != b->nnz) return false;
    if (!a->row_start || !b->row_start) return a->row_start == b->row_start;
    return same_bytes(a->row_start, b->row_start, a->rows + 1, sizeof(int64_t)) &&
           same_bytes(a->col, b->col, a->nnz, sizeof(int32_t)) &&
           same_bytes(a->val, b->val, a->nnz, sizeof(double));
}

/* Pools of 1 to 8 threads (1: none), each with its loops cut finely (grain 1),
 * coarsely (64) and by default. */
#define CONFIGS 24

static inline SpStatus open_config(SpPool **pool, int config)
{
    const SpStatus status = sp_pool_create(pool, 1 + config / 3);
    const int64_t grains[] = {1, 64, 32768};
    sp_pool_set_grain(*pool, grains[config % 3]);
    return status;
}

#endif
