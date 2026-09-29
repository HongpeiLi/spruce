/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ParallelRowDetection.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}
static uint32_t next(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}
int main(void)
{
    const size_t sizes[] = {4096, 65536, 262144, 1048576};
    for (size_t s = 0; s < 4; ++s)
        for (int kind = 0; kind < 3; ++kind)
        {
            size_t n = sizes[s];
            int *storage = malloc(4 * n * sizeof(int));
            if (!storage) return 1;
            int *rows = storage, *aux = rows + n, *support = aux + n,
                *coefficient = support + n;
            uint32_t rng = 42;
            for (size_t i = 0; i < n; ++i)
            {
                support[i] = (int) next(&rng);
                coefficient[i] = (int) next(&rng);
                if (kind == 1)
                {
                    support[i] &= 255;
                    coefficient[i] &= 255;
                }
                if (kind == 2)
                {
                    support[i] = 5381;
                    coefficient[i] = 5381;
                }
            }
            for (int rep = 0; rep < 9; ++rep)
            {
                for (size_t i = 0; i < n; ++i) rows[i] = (int) i;
                double start = now();
                presolve_sort_rows_by_hash(rows, n, support, coefficient, aux);
                double elapsed = 1000.0 * (now() - start);
                uint64_t hash = UINT64_C(14695981039346656037);
                for (size_t i = 0; i < n; ++i)
                {
                    hash ^= (uint32_t) rows[i];
                    hash *= UINT64_C(1099511628211);
                }
                printf("{\"n\":%zu,\"kind\":%d,\"repeat\":%d,\"ms\":%.9f,"
                       "\"checksum\":\"%016llx\"}\n",
                       n, kind, rep, elapsed, (unsigned long long) hash);
            }
            free(storage);
        }
    return 0;
}
