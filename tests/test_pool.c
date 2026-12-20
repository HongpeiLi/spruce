/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The pool (design §12.7): every part runs once, on a worker in range; ranges cover
 * their loop in order, empty ones included, balanced by weight; ordered results come
 * out in the order of the items whatever the workers; a run from within a part runs
 * on its worker; without threads (a NULL pool) the parts run in order on the
 * caller. In a build without threads every pool is NULL, and the same checks hold.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE /* sched_getaffinity, CPU_COUNT */
#endif

#include "core/pool.h"
#include "test.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sched.h>
#endif

#define PARTS 200
#define ITEMS 5000

typedef struct
{
    int32_t workers;
    int32_t runs[PARTS];   /* per part: the times it ran */
    int32_t worker[PARTS]; /* per part: its worker */
    int32_t order[PARTS];  /* without a pool: the parts in the order they ran */
    int32_t ran;
} Record;

static void record_part(void *context, int32_t part, int32_t worker)
{
    Record *r = context;
    ++r->runs[part];
    r->worker[part] = worker;
}

static void record_order(void *context, int32_t part, int32_t worker)
{
    Record *r = context;
    r->worker[part] = worker;
    r->order[r->ran++] = part;
}

/* One thread is no pool: the parts run in order on the caller, worker 0. */
static int one_thread(void)
{
    SpPool *pool = (SpPool *) 1;
    CHECK(sp_pool_create(&pool, 1) == SP_OK && pool == NULL);
    CHECK(sp_pool_create(&pool, 0) == SP_OK && pool == NULL);
    CHECK(sp_pool_workers(NULL) == 1);
    static Record r;
    memset(&r, 0, sizeof(r));
    sp_pool_run(NULL, PARTS, record_order, &r);
    CHECK(r.ran == PARTS);
    for (int32_t k = 0; k < PARTS; ++k) CHECK(r.order[k] == k && r.worker[k] == 0);
    sp_pool_run(NULL, 0, record_order, &r);
    CHECK(r.ran == PARTS);
    SpRanges ranges;
    sp_pool_ranges(NULL, &ranges, ITEMS, NULL, NULL, 0);
    CHECK(ranges.parts == 1 && ranges.bound[0] == 0 && ranges.bound[1] == ITEMS);
    sp_pool_destroy(NULL);
    const int32_t automatic = sp_pool_automatic();
    CHECK(automatic >= 1 && automatic <= 8);
#ifdef __linux__
    /* In a build with threads, the CPUs of the process's affinity, at most 8
     * (taskset -c 0,1: 2). */
    SpPool *two = NULL;
    const bool threads = sp_pool_create(&two, 2) == SP_OK && two;
    sp_pool_destroy(two);
    cpu_set_t set;
    if (threads && sched_getaffinity(0, sizeof(set), &set) == 0)
        CHECK(automatic == (CPU_COUNT(&set) < 8 ? CPU_COUNT(&set) : 8));
#endif
    return 0;
}

/* Every part runs once, on a worker of the pool, run after run, with any number of
 * parts: fewer than the workers, as many, many more. */
static int runs(void)
{
    static Record r;
    for (int32_t threads = 2; threads <= 8; ++threads)
    {
        SpPool *pool;
        CHECK(sp_pool_create(&pool, threads) == SP_OK);
        const int32_t workers = sp_pool_workers(pool);
        CHECK(workers == (pool ? threads : 1));
        for (int32_t run = 0; run < 300; ++run)
        {
            const int32_t parts = 1 + (run * 37) % PARTS;
            memset(&r, 0, sizeof(r));
            sp_pool_run(pool, parts, record_part, &r);
            for (int32_t k = 0; k < PARTS; ++k)
                CHECK(r.runs[k] == (k < parts) &&
                      (k >= parts || (r.worker[k] >= 0 && r.worker[k] < workers)));
        }
        sp_pool_destroy(pool);
    }
    return 0;
}

/* Rows of random lengths, many empty, a few long. */
static void random_starts(uint64_t *state, int64_t *start, int64_t count)
{
    start[0] = 0;
    for (int64_t i = 0; i < count; ++i)
    {
        *state = *state * 6364136223846793005ull + 1442695040888963407ull;
        const uint64_t x = *state >> 33;
        const int64_t length = x % 3 == 0    ? 0
                               : x % 97 == 0 ? 2000
                                             : (int64_t) (x % 9);
        start[i + 1] = start[i] + length;
    }
}

/* Ranges cover [0, count) in order, as many as the work allows and no more than
 * asked; by weight, no range weighs much more than its share. */
static int ranges(void)
{
    static int64_t start[ITEMS + 1];
    uint64_t state = 0x853c49e6748fea9bull;
    random_starts(&state, start, ITEMS);
    const int64_t counts[] = {0, 1, 3, 64, ITEMS};
    for (int32_t threads = 1; threads <= 8; ++threads)
    {
        SpPool *pool;
        CHECK(sp_pool_create(&pool, threads) == SP_OK);
        const int64_t grains[] = {1, 7, 32768};
        for (int g = 0; g < 3; ++g)
        {
            sp_pool_set_grain(pool, grains[g]);
            for (int c = 0; c < 5; ++c)
                for (int weighted = 0; weighted < 2; ++weighted)
                    for (int32_t most = 0; most <= 3; most += 3)
                    {
                        const int64_t count = counts[c];
                        SpRanges r;
                        sp_pool_ranges(pool, &r, count,
                                       weighted ? sp_pool_starts : NULL, start,
                                       most);
                        CHECK(r.parts >= 1 && r.parts <= 4 * sp_pool_workers(pool));
                        CHECK(most == 0 || r.parts <= most);
                        CHECK(r.bound[0] == 0 && r.bound[r.parts] == count);
                        for (int32_t k = 0; k < r.parts; ++k)
                            CHECK(r.bound[k] <= r.bound[k + 1]);
                        if (!pool || count == 0) CHECK(r.parts == 1);
                        if (!weighted || count == 0) continue;
                        /* a range weighs its share and one item more at most */
                        const int64_t total = start[count] + count;
                        for (int32_t k = 0; k < r.parts; ++k)
                        {
                            const int64_t b = r.bound[k], e = r.bound[k + 1];
                            const int64_t weight = start[e] - start[b] + (e - b);
                            CHECK(weight <= total / r.parts + 2002);
                        }
                    }
        }
        sp_pool_destroy(pool);
    }
    return 0;
}

/* Ordered results: each part lists the items of its range that pass a test, and the
 * lists, put together in the order of the parts, are the items that pass, in order,
 * whatever the workers and the cut. Two passes: count, then write at the offsets. */
typedef struct
{
    const int64_t *start;
    int64_t *chosen;
    int64_t count[SP_POOL_MOST_PARTS];
    int32_t *seen; /* per item: the times a range held it */
} Ordered;

static bool passes(const int64_t *start, int64_t i)
{
    return (start[i + 1] - start[i]) % 2 == 1 || i % 11 == 0;
}

static void count_passing(void *context, int64_t begin, int64_t end, int32_t part,
                          int32_t worker)
{
    (void) worker;
    Ordered *o = context;
    int64_t count = 0;
    for (int64_t i = begin; i < end; ++i)
    {
        ++o->seen[i];
        count += passes(o->start, i);
    }
    o->count[part] = count;
}

static void write_passing(void *context, int64_t begin, int64_t end, int32_t part,
                          int32_t worker)
{
    (void) worker;
    Ordered *o = context;
    int64_t at = o->count[part];
    for (int64_t i = begin; i < end; ++i)
        if (passes(o->start, i)) o->chosen[at++] = i;
}

static int ordered(void)
{
    static int64_t start[ITEMS + 1], chosen[ITEMS], expected[ITEMS];
    static int32_t seen[ITEMS];
    uint64_t state = 0xda942042e4dd58b5ull;
    random_starts(&state, start, ITEMS);
    int64_t n_expected = 0;
    for (int64_t i = 0; i < ITEMS; ++i)
        if (passes(start, i)) expected[n_expected++] = i;
    for (int32_t threads = 1; threads <= 8; ++threads)
    {
        SpPool *pool;
        CHECK(sp_pool_create(&pool, threads) == SP_OK);
        for (int64_t grain = 1; grain <= 4096; grain *= 8)
        {
            sp_pool_set_grain(pool, grain);
            Ordered o = {.start = start, .chosen = chosen, .seen = seen};
            memset(seen, 0, sizeof(seen));
            memset(chosen, -1, sizeof(chosen));
            SpRanges r;
            sp_pool_ranges(pool, &r, ITEMS, sp_pool_starts, start, 0);
            sp_pool_for(pool, &r, count_passing, &o);
            CHECK(sp_pool_offsets(o.count, r.parts) == n_expected);
            sp_pool_for(pool, &r, write_passing, &o);
            CHECK(memcmp(chosen, expected, (size_t) n_expected * sizeof(int64_t)) ==
                  0);
            for (int64_t i = 0; i < ITEMS; ++i) CHECK(seen[i] == 1);
        }
        sp_pool_destroy(pool);
    }
    return 0;
}

/* A run started from within a part runs all its parts on that part's worker, and a
 * loop within a part loops over its own ranges; the outer run is unaffected. */
typedef struct
{
    SpPool *pool;
    int32_t inner[PARTS][8]; /* per outer part: the worker of each inner part */
    int32_t outer[PARTS];    /* per outer part: its worker */
    int64_t covered[PARTS];  /* per outer part: the items its inner loop covered */
} Nested;

typedef struct
{
    Nested *n;
    int32_t outer;
} Inner;

static void inner_part(void *context, int32_t part, int32_t worker)
{
    const Inner *in = context;
    in->n->inner[in->outer][part] = worker;
}

static void inner_range(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) part;
    (void) worker;
    const Inner *in = context;
    in->n->covered[in->outer] += end - begin;
}

static void outer_part(void *context, int32_t part, int32_t worker)
{
    Nested *n = context;
    n->outer[part] = worker;
    Inner in = {n, part};
    sp_pool_run(n->pool, 8, inner_part, &in);
    SpRanges r;
    sp_pool_ranges(n->pool, &r, 1000 + part, NULL, NULL, 0);
    sp_pool_for(n->pool, &r, inner_range, &in);
}

static int nested(void)
{
    static Nested n;
    for (int32_t threads = 1; threads <= 8; ++threads)
    {
        SpPool *pool;
        CHECK(sp_pool_create(&pool, threads) == SP_OK);
        sp_pool_set_grain(pool, 1);
        for (int32_t run = 0; run < 20; ++run)
        {
            memset(&n, -1, sizeof(n));
            memset(n.covered, 0, sizeof(n.covered));
            n.pool = pool;
            sp_pool_run(pool, PARTS, outer_part, &n);
            for (int32_t k = 0; k < PARTS; ++k)
            {
                CHECK(n.outer[k] >= 0 && n.outer[k] < sp_pool_workers(pool));
                CHECK(n.covered[k] == 1000 + k);
                for (int32_t p = 0; p < 8; ++p) CHECK(n.inner[k][p] == n.outer[k]);
            }
        }
        sp_pool_destroy(pool);
    }
    return 0;
}

/* Empty loops and empty ranges: a loop over nothing is one empty range; one item
 * heavier than all the others leaves ranges empty, which run as such. */
typedef struct
{
    int32_t calls[SP_POOL_MOST_PARTS];
    int64_t items[SP_POOL_MOST_PARTS];
} Empty;

static void empty_range(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    Empty *e = context;
    ++e->calls[part];
    e->items[part] += end - begin;
}

/* The calls, the items and the empty ranges of a loop. */
static void tally(const Empty *e, const SpRanges *r, int32_t *calls, int64_t *items,
                  int32_t *empty)
{
    *calls = *empty = 0;
    *items = 0;
    for (int32_t k = 0; k < r->parts; ++k)
    {
        *calls += e->calls[k];
        *items += e->items[k];
        *empty += r->bound[k] == r->bound[k + 1];
    }
}

static int empty_ranges(void)
{
    static int64_t start[65];
    start[0] = 0;
    for (int32_t i = 0; i < 64; ++i)
        start[i + 1] = start[i] + (i == 10 ? 1000000 : 1);
    for (int32_t threads = 1; threads <= 8; ++threads)
    {
        SpPool *pool;
        CHECK(sp_pool_create(&pool, threads) == SP_OK);
        sp_pool_set_grain(pool, 1);
        SpRanges r;
        static Empty e;
        int32_t calls, empty;
        int64_t items;
        memset(&e, 0, sizeof(e));
        sp_pool_ranges(pool, &r, 0, sp_pool_starts, start, 0);
        CHECK(r.parts == 1 && r.bound[0] == 0 && r.bound[1] == 0);
        sp_pool_for(pool, &r, empty_range, &e);
        tally(&e, &r, &calls, &items, &empty);
        CHECK(calls == 1 && items == 0 && empty == 1);
        memset(&e, 0, sizeof(e));
        sp_pool_ranges(pool, &r, 64, sp_pool_starts, start, 0);
        sp_pool_for(pool, &r, empty_range, &e);
        tally(&e, &r, &calls, &items, &empty);
        CHECK(calls == r.parts && items == 64);
        for (int32_t k = 0; k < r.parts; ++k) CHECK(e.calls[k] == 1);
        if (pool) CHECK(r.parts == 4 * threads && empty > 0);
        sp_pool_run(pool, 0, NULL, NULL); /* no parts: nothing runs */
        sp_pool_destroy(pool);
    }
    return 0;
}

/* sp_pool_copy and sp_pool_fill write what memcpy and a loop write. */
static int helpers(void)
{
    enum
    {
        BYTES = 1 << 20
    };
    unsigned char *from = malloc(BYTES), *to = malloc(BYTES);
    int32_t *fill = malloc(BYTES);
    CHECK(from && to && fill);
    for (int32_t k = 0; k < BYTES; ++k) from[k] = (unsigned char) (k * 131 + 7);
    for (int32_t threads = 1; threads <= 8; ++threads)
    {
        SpPool *pool;
        CHECK(sp_pool_create(&pool, threads) == SP_OK);
        sp_pool_set_grain(pool, threads % 2 ? 1 : 1000);
        const size_t sizes[] = {0, 1, 4095, BYTES};
        for (int s = 0; s < 4; ++s)
        {
            memset(to, 0, BYTES);
            sp_pool_copy(pool, to, from, sizes[s]);
            CHECK(memcmp(to, from, sizes[s]) == 0);
            if (sizes[s] < BYTES) CHECK(to[sizes[s]] == 0);
        }
        memset(fill, 0, BYTES);
        sp_pool_fill(pool, fill, -1, BYTES / 4 - 1);
        for (int32_t k = 0; k < BYTES / 4 - 1; ++k) CHECK(fill[k] == -1);
        CHECK(fill[BYTES / 4 - 1] == 0);
        sp_pool_destroy(pool);
    }
    free(from);
    free(to);
    free(fill);
    return 0;
}

/* ---- Sorting ------------------------------------------------------------ */

typedef struct
{
    uint32_t key;
    int32_t index;
} Ref;

static int by_ref(const void *x, const void *y)
{
    const Ref *a = x, *b = y;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    return (a->index > b->index) - (a->index < b->index);
}

static uint64_t sort_random(uint64_t *state)
{
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state >> 33;
}

/* sp_pool_sort gives the stable order, item for item, at 1 to 8 threads with loops
 * cut finely, coarsely and by default: items of 8, 12 and 16 bytes, the key at the
 * front or behind, keys of every byte, keys that share bytes, all equal keys, and
 * empty and short arrays. */
static int sorts(void)
{
    const int64_t counts[] = {0, 1, 2, 3, 100, 5000, 70001};
    const size_t sizes[] = {8, 12, 16};
    uint64_t state = 0x9e3779b97f4a7c15ull;
    for (int threads = 1; threads <= 8; ++threads)
        for (int g = 0; g < 3; ++g)
        {
            SpPool *pool;
            CHECK(sp_pool_create(&pool, threads) == SP_OK);
            const int64_t grains[] = {1, 64, 32768};
            sp_pool_set_grain(pool, grains[g]);
            CHECK(sp_pool_grain(pool) == (pool ? grains[g] : 32768));
            for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); ++c)
                for (size_t z = 0; z < 3; ++z)
                    for (int kind = 0; kind < 4; ++kind)
                    {
                        const int64_t n = counts[c];
                        const size_t size = sizes[z], key = kind % 2 ? size - 4 : 0;
                        char *items = malloc((size_t) (n > 0 ? n : 1) * size);
                        char *scratch = malloc((size_t) (n > 0 ? n : 1) * size);
                        char *expected = malloc((size_t) (n > 0 ? n : 1) * size);
                        Ref *ref = malloc((size_t) (n > 0 ? n : 1) * sizeof(Ref));
                        CHECK(items && scratch && expected && ref);
                        for (int64_t k = 0; k < n; ++k)
                        {
                            for (size_t b = 0; b < size; ++b)
                                items[(size_t) k * size + b] =
                                    (char) sort_random(&state);
                            uint32_t v = (uint32_t) sort_random(&state);
                            if (kind == 1)
                                v = (uint32_t) (v % 7) << 12 | 0x5a00005au;
                            if (kind == 2) v = 77;
                            if (kind == 3) v = (uint32_t) (v % 1000) * 0x01010101u;
                            memcpy(items + (size_t) k * size + key, &v, 4);
                            ref[k] = (Ref){v, (int32_t) k};
                        }
                        qsort(ref, (size_t) n, sizeof(Ref), by_ref);
                        for (int64_t k = 0; k < n; ++k)
                            memcpy(expected + (size_t) k * size,
                                   items + (size_t) ref[k].index * size, size);
                        const char *sorted =
                            sp_pool_sort(pool, items, scratch, n, size, key);
                        CHECK(sorted == items || (n >= 2 && sorted == scratch));
                        CHECK(n == 0 ||
                              memcmp(sorted, expected, (size_t) n * size) == 0);
                        free(items);
                        free(scratch);
                        free(expected);
                        free(ref);
                    }
            sp_pool_destroy(pool);
        }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(one_thread, failures);
    RUN(runs, failures);
    RUN(ranges, failures);
    RUN(ordered, failures);
    RUN(nested, failures);
    RUN(empty_ranges, failures);
    RUN(helpers, failures);
    RUN(sorts, failures);
    return failures != 0;
}
