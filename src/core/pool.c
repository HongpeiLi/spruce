/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The pool on POSIX threads. Apple's headers declare everything by default;
 * elsewhere the build is strict C11, which hides POSIX, and on Linux the process's
 * affinity (sched_getaffinity, CPU_COUNT) is a GNU extension. */
#if defined(SPRUCE_THREADS) && defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#if defined(SPRUCE_THREADS) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "pool.h"
#include "options/options.h"
#include "stack.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#ifdef SPRUCE_THREADS
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#ifdef __linux__
#include <sched.h>
#endif
#endif

#ifdef SPRUCE_THREADS

/* A thread's seat: its pool and its worker index. */
typedef struct
{
    struct SpPool *pool;
    int32_t worker;
} Seat;

/* The job, from the run that opens it to the run that closes it, is read and
 * written under the lock, but for `next`, the next part to take. A worker joins an
 * open job it has not joined yet (`active` counts the workers in it), takes parts
 * until none is left, and leaves; the run, which takes parts too, closes the job
 * once every part is taken and no worker is in it, so that every part has
 * returned. A worker that wakes late finds the job closed, or the next one open. */
struct SpPool
{
    int32_t workers;
    int64_t grain;
    pthread_t *threads; /* [workers - 1]: worker k + 1 */
    Seat *seats;
    pthread_mutex_t lock;
    pthread_cond_t wake, idle;
    bool stop, open;
    uint64_t job; /* jobs opened */
    int32_t active;
    SpPoolTask task;
    void *context;
    int32_t parts;
    atomic_int next;
};

/* Takes the job's parts until none is left. */
static void take_parts(SpPool *pool, SpPoolTask task, void *context, int32_t parts,
                       int32_t worker)
{
    for (;;)
    {
        const int part =
            atomic_fetch_add_explicit(&pool->next, 1, memory_order_relaxed);
        if (part >= parts) return;
        task(context, part, worker);
    }
}

/* A worker's life: it waits for a job, joins it, and waits again, until the pool
 * stops. */
static void serve(void *arg)
{
    const Seat *seat = arg;
    SpPool *pool = seat->pool;
    uint64_t seen = 0;
    pthread_mutex_lock(&pool->lock);
    for (;;)
    {
        while (!pool->stop && !(pool->open && pool->job != seen))
            pthread_cond_wait(&pool->wake, &pool->lock);
        if (pool->stop) break;
        seen = pool->job;
        ++pool->active;
        const SpPoolTask task = pool->task;
        void *context = pool->context;
        const int32_t parts = pool->parts;
        pthread_mutex_unlock(&pool->lock);
        take_parts(pool, task, context, parts, seat->worker);
        pthread_mutex_lock(&pool->lock);
        if (--pool->active == 0) pthread_cond_signal(&pool->idle);
    }
    pthread_mutex_unlock(&pool->lock);
}

/* A thread's start: serve, on a stack placed as the caller's is (sp_on_stack). */
static void *work(void *arg)
{
    sp_on_stack(serve, arg);
    return NULL;
}

/* Stops the first `started` threads and frees the pool. */
static void stop_pool(SpPool *pool, int32_t started)
{
    pthread_mutex_lock(&pool->lock);
    pool->stop = true;
    pthread_cond_broadcast(&pool->wake);
    pthread_mutex_unlock(&pool->lock);
    for (int32_t k = 0; k < started; ++k) pthread_join(pool->threads[k], NULL);
    pthread_cond_destroy(&pool->idle);
    pthread_cond_destroy(&pool->wake);
    pthread_mutex_destroy(&pool->lock);
    free(pool->threads);
    free(pool->seats);
    free(pool);
}

SpStatus sp_pool_create(SpPool **out, int32_t threads)
{
    *out = NULL;
    if (threads <= 1) return SP_OK;
    if (threads > SP_POOL_MOST_THREADS) threads = SP_POOL_MOST_THREADS;
    SpPool *pool = calloc(1, sizeof(SpPool));
    if (!pool) return SP_NO_MEMORY;
    pool->threads = calloc((size_t) threads - 1, sizeof(pthread_t));
    pool->seats = calloc((size_t) threads - 1, sizeof(Seat));
    if (!pool->threads || !pool->seats || pthread_mutex_init(&pool->lock, NULL) != 0)
    {
        free(pool->threads);
        free(pool->seats);
        free(pool);
        return SP_NO_MEMORY;
    }
    if (pthread_cond_init(&pool->wake, NULL) != 0)
    {
        pthread_mutex_destroy(&pool->lock);
        free(pool->threads);
        free(pool->seats);
        free(pool);
        return SP_NO_MEMORY;
    }
    if (pthread_cond_init(&pool->idle, NULL) != 0)
    {
        pthread_cond_destroy(&pool->wake);
        pthread_mutex_destroy(&pool->lock);
        free(pool->threads);
        free(pool->seats);
        free(pool);
        return SP_NO_MEMORY;
    }
    pool->workers = threads;
    pool->grain = (int64_t) sp_fixed.parallel_grain;
    atomic_init(&pool->next, 0);
    for (int32_t k = 0; k < threads - 1; ++k)
    {
        pool->seats[k] = (Seat) {pool, k + 1};
        if (pthread_create(&pool->threads[k], NULL, work, &pool->seats[k]) != 0)
        {
            stop_pool(pool, k);
            return SP_NO_MEMORY;
        }
    }
    *out = pool;
    return SP_OK;
}

void sp_pool_destroy(SpPool *pool)
{
    if (pool) stop_pool(pool, pool->workers - 1);
}

/* The worker the calling thread is in the open job: one of the pool's threads, or
 * else the job's caller, 0. */
static int32_t worker_of(const SpPool *pool)
{
    const pthread_t self = pthread_self();
    for (int32_t k = 0; k < pool->workers - 1; ++k)
        if (pthread_equal(self, pool->threads[k])) return k + 1;
    return 0;
}

void sp_pool_run(SpPool *pool, int32_t parts, SpPoolTask task, void *context)
{
    if (parts <= 0) return;
    if (!pool)
    {
        for (int32_t part = 0; part < parts; ++part) task(context, part, 0);
        return;
    }
    pthread_mutex_lock(&pool->lock);
    if (pool->open || parts == 1)
    {
        /* from within a part (nested), or one part: on the calling worker */
        const int32_t worker = pool->open ? worker_of(pool) : 0;
        pthread_mutex_unlock(&pool->lock);
        for (int32_t part = 0; part < parts; ++part) task(context, part, worker);
        return;
    }
    pool->open = true;
    pool->task = task;
    pool->context = context;
    pool->parts = parts;
    atomic_store_explicit(&pool->next, 0, memory_order_relaxed);
    ++pool->job;
    pthread_cond_broadcast(&pool->wake);
    pthread_mutex_unlock(&pool->lock);
    take_parts(pool, task, context, parts, 0);
    pthread_mutex_lock(&pool->lock);
    while (pool->active > 0) pthread_cond_wait(&pool->idle, &pool->lock);
    pool->open = false;
    pthread_mutex_unlock(&pool->lock);
}

int32_t sp_pool_automatic(int32_t most)
{
    long cores = 0;
#ifdef __APPLE__
    /* the cores of every level but the last, the efficiency cores, or of the one */
    int levels = 0;
    size_t size = sizeof(levels);
    if (sysctlbyname("hw.nperflevels", &levels, &size, NULL, 0) == 0 && levels > 0)
        for (int k = 0; k < (levels > 1 ? levels - 1 : 1); ++k)
        {
            char name[48];
            int count = 0;
            size = sizeof(count);
            snprintf(name, sizeof(name), "hw.perflevel%d.physicalcpu", k);
            if (sysctlbyname(name, &count, &size, NULL, 0) == 0 && count > 0)
                cores += count;
        }
#endif
#ifdef __linux__
    /* the CPUs the process may run on, which taskset and Slurm's cpusets narrow,
     * rather than the machine's; a quota of CPU time (cgroups' cpu.max) is not
     * seen */
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) cores = CPU_COUNT(&set);
#endif
#ifdef _SC_NPROCESSORS_ONLN
    if (cores <= 0) cores = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (cores < 1) cores = 1;
    return (int32_t) (cores < most ? cores : most);
}

#else /* a build without threads: no pool */

struct SpPool
{
    int32_t workers;
    int64_t grain;
};

SpStatus sp_pool_create(SpPool **out, int32_t threads)
{
    (void) threads;
    *out = NULL;
    return SP_OK;
}

void sp_pool_destroy(SpPool *pool)
{
    (void) pool;
}

void sp_pool_run(SpPool *pool, int32_t parts, SpPoolTask task, void *context)
{
    (void) pool;
    for (int32_t part = 0; part < parts; ++part) task(context, part, 0);
}

int32_t sp_pool_automatic(int32_t most)
{
    (void) most;
    return 1;
}

#endif

int32_t sp_pool_workers(const SpPool *pool)
{
    return pool ? pool->workers : 1;
}

void sp_pool_set_grain(SpPool *pool, int64_t grain)
{
    if (pool) pool->grain = grain > 1 ? grain : 1;
}

int64_t sp_pool_grain(const SpPool *pool)
{
    return pool ? pool->grain : (int64_t) sp_fixed.parallel_grain;
}

/* ---- Loops over ranges -------------------------------------------------- */

int64_t sp_pool_starts(const void *starts, int64_t i)
{
    const int64_t *start = starts;
    return start[i] - start[0] + i;
}

static int64_t weight_at(SpPoolWeight weight, const void *data, int64_t i)
{
    return weight ? weight(data, i) : i;
}

void sp_pool_ranges(const SpPool *pool, SpRanges *ranges, int64_t count,
                    SpPoolWeight weight, const void *data, int32_t most)
{
    if (count < 0) count = 0;
    const int64_t total = count > 0 ? weight_at(weight, data, count) : 0;
    int64_t parts = 1;
    if (pool && total > 0)
    {
        parts = (total - 1) / pool->grain + 1;
        const int64_t limit = 4 * (int64_t) pool->workers;
        if (parts > limit) parts = limit;
        if (parts > SP_POOL_MOST_PARTS) parts = SP_POOL_MOST_PARTS;
        if (most > 0 && parts > most) parts = most;
        if (parts > count) parts = count;
    }
    ranges->parts = (int32_t) parts;
    ranges->bound[0] = 0;
    /* bound k: the first item at which the weight reaches k / parts of the total,
     * searched from bound k - 1 on, so that the ranges stay in order */
    for (int64_t k = 1; k < parts; ++k)
    {
        const int64_t target = total / parts * k + total % parts * k / parts;
        int64_t lo = ranges->bound[k - 1], hi = count;
        while (lo < hi)
        {
            const int64_t mid = lo + (hi - lo) / 2;
            if (weight_at(weight, data, mid) < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        ranges->bound[k] = lo;
    }
    ranges->bound[parts] = count;
}

typedef struct
{
    const SpRanges *ranges;
    SpPoolBody body;
    void *context;
} Loop;

static void loop_part(void *context, int32_t part, int32_t worker)
{
    const Loop *loop = context;
    loop->body(loop->context, loop->ranges->bound[part],
               loop->ranges->bound[part + 1], part, worker);
}

void sp_pool_for(SpPool *pool, const SpRanges *ranges, SpPoolBody body,
                 void *context)
{
    Loop loop = {ranges, body, context};
    sp_pool_run(pool, ranges->parts, loop_part, &loop);
}

int64_t sp_pool_offsets(int64_t *counts, int32_t parts)
{
    int64_t total = 0;
    for (int32_t k = 0; k < parts; ++k)
    {
        const int64_t count = counts[k];
        counts[k] = total;
        total += count;
    }
    return total;
}

/* ---- Sorting ------------------------------------------------------------ */

#define DIGITS 256

typedef struct
{
    const char *from;
    char *to;
    size_t size, key;
    int shift;
    uint32_t first;                      /* the key of the first item */
    uint32_t differ[SP_POOL_MOST_PARTS]; /* per part: the bits its keys change */
    int64_t *count;                      /* [parts][DIGITS]: then where each goes */
} Sort;

static inline uint32_t key_at(const char *item, size_t key)
{
    uint32_t k;
    memcpy(&k, item + key, sizeof(k));
    return k;
}

static void sort_differ(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    Sort *s = context;
    uint32_t differ = 0;
    for (int64_t k = begin; k < end; ++k)
        differ |= key_at(s->from + (size_t) k * s->size, s->key) ^ s->first;
    s->differ[part] = differ;
}

static void sort_count(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) worker;
    const Sort *s = context;
    int64_t *count = s->count + (int64_t) part * DIGITS;
    memset(count, 0, DIGITS * sizeof(int64_t));
    for (int64_t k = begin; k < end; ++k)
        ++count[(key_at(s->from + (size_t) k * s->size, s->key) >> s->shift) & 0xff];
}

/* A part's items to their places, in order, the size known to the compiler. */
static inline void place(const Sort *s, int64_t begin, int64_t end, int64_t *at,
                         size_t size)
{
    for (int64_t k = begin; k < end; ++k)
    {
        const char *item = s->from + (size_t) k * size;
        const uint32_t digit = (key_at(item, s->key) >> s->shift) & 0xff;
        memcpy(s->to + (size_t) at[digit]++ * size, item, size);
    }
}

static void sort_place(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) worker;
    const Sort *s = context;
    int64_t *at = s->count + (int64_t) part * DIGITS;
    if (s->size == 8)
        place(s, begin, end, at, 8);
    else if (s->size == 16)
        place(s, begin, end, at, 16);
    else
        place(s, begin, end, at, s->size);
}

void *sp_pool_sort(SpPool *pool, void *items, void *scratch, int64_t count,
                   size_t size, size_t key)
{
    if (count < 2) return items;
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, count, NULL, NULL, 0);
    Sort *s = malloc(sizeof(Sort));
    int64_t *counts = malloc((size_t) ranges.parts * DIGITS * sizeof(int64_t));
    if (!s || !counts)
    {
        free(s);
        free(counts);
        return NULL;
    }
    *s = (Sort) {.from = items, .to = scratch, .size = size, .key = key};
    s->count = counts;
    s->first = key_at(items, key);
    sp_pool_for(pool, &ranges, sort_differ, s);
    uint32_t differ = 0;
    for (int32_t p = 0; p < ranges.parts; ++p) differ |= s->differ[p];
    for (s->shift = 0; s->shift < 32; s->shift += 8)
    {
        if (((differ >> s->shift) & 0xff) == 0) continue;
        sp_pool_for(pool, &ranges, sort_count, s);
        /* digit by digit, part by part: where each part's items of a digit go */
        int64_t at = 0;
        for (int d = 0; d < DIGITS; ++d)
            for (int32_t p = 0; p < ranges.parts; ++p)
            {
                const int64_t here = counts[(int64_t) p * DIGITS + d];
                counts[(int64_t) p * DIGITS + d] = at;
                at += here;
            }
        sp_pool_for(pool, &ranges, sort_place, s);
        const char *swap = s->from;
        s->from = s->to;
        s->to = (char *) swap;
    }
    void *sorted = (void *) s->from;
    free(counts);
    free(s);
    return sorted;
}

/* ---- Helpers ------------------------------------------------------------ */

typedef struct
{
    char *to;
    const char *from;
    int32_t *fill;
    int32_t value;
} Block;

static void copy_range(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Block *block = context;
    memcpy(block->to + begin, block->from + begin, (size_t) (end - begin));
}

/* Ranges of bytes weigh a sixteenth each, about what a copy costs per byte against
 * an entry of a matrix. */
static int64_t bytes_weight(const void *data, int64_t i)
{
    (void) data;
    return i / 16;
}

void sp_pool_copy(SpPool *pool, void *to, const void *from, size_t bytes)
{
    if (bytes == 0) return;
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, (int64_t) bytes, bytes_weight, NULL, 0);
    Block block = {to, from, NULL, 0};
    sp_pool_for(pool, &ranges, copy_range, &block);
}

double *sp_pool_copy_doubles(SpPool *pool, const double *from, int64_t count)
{
    double *to = malloc((size_t) (count > 0 ? count : 1) * sizeof(double));
    if (to && count > 0)
        sp_pool_copy(pool, to, from, (size_t) count * sizeof(double));
    return to;
}

static void zero_range(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Block *block = context;
    memset(block->to + begin, 0, (size_t) (end - begin));
}

void sp_pool_zero(SpPool *pool, void *to, size_t bytes)
{
    if (bytes == 0) return;
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, (int64_t) bytes, bytes_weight, NULL, 0);
    Block block = {to, NULL, NULL, 0};
    sp_pool_for(pool, &ranges, zero_range, &block);
}

static void fill_range(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Block *block = context;
    int32_t *fill = block->fill;
    const int32_t value = block->value; /* not reread after each store */
    for (int64_t k = begin; k < end; ++k) fill[k] = value;
}

static int64_t fill_weight(const void *data, int64_t i)
{
    (void) data;
    return i / 4;
}

void sp_pool_fill(SpPool *pool, int32_t *to, int32_t value, int64_t count)
{
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, count, fill_weight, NULL, 0);
    Block block = {NULL, NULL, to, value};
    sp_pool_for(pool, &ranges, fill_range, &block);
}
