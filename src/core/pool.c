/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The pool on POSIX threads (design §12.7). Apple's headers declare everything by
 * default; elsewhere the build is strict C11, which hides POSIX. */
#if defined(PREFOS_THREADS) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "pool.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#ifdef PREFOS_THREADS
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#endif

#define DEFAULT_GRAIN 32768
#define AUTOMATIC_MOST 8

#ifdef PREFOS_THREADS

/* A thread's seat: its pool and its worker index. */
typedef struct
{
    struct PfPool *pool;
    int32_t worker;
} Seat;

/* The job, from the run that opens it to the run that closes it, is read and
 * written under the lock, but for `next`, the next part to take. A worker joins an
 * open job it has not joined yet (`active` counts the workers in it), takes parts
 * until none is left, and leaves; the run, which takes parts too, closes the job
 * once every part is taken and no worker is in it, so that every part has
 * returned. A worker that wakes late finds the job closed, or the next one open. */
struct PfPool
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
    PfPoolTask task;
    void *context;
    int32_t parts;
    atomic_int next;
};

/* Takes the job's parts until none is left. */
static void take_parts(PfPool *pool, PfPoolTask task, void *context, int32_t parts,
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

static void *work(void *arg)
{
    const Seat *seat = arg;
    PfPool *pool = seat->pool;
    uint64_t seen = 0;
    pthread_mutex_lock(&pool->lock);
    for (;;)
    {
        while (!pool->stop && !(pool->open && pool->job != seen))
            pthread_cond_wait(&pool->wake, &pool->lock);
        if (pool->stop) break;
        seen = pool->job;
        ++pool->active;
        const PfPoolTask task = pool->task;
        void *context = pool->context;
        const int32_t parts = pool->parts;
        pthread_mutex_unlock(&pool->lock);
        take_parts(pool, task, context, parts, seat->worker);
        pthread_mutex_lock(&pool->lock);
        if (--pool->active == 0) pthread_cond_signal(&pool->idle);
    }
    pthread_mutex_unlock(&pool->lock);
    return NULL;
}

/* Stops the first `started` threads and frees the pool. */
static void stop_pool(PfPool *pool, int32_t started)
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

PfStatus pf_pool_create(PfPool **out, int32_t threads)
{
    *out = NULL;
    if (threads <= 1) return PF_OK;
    if (threads > PF_POOL_MOST_THREADS) threads = PF_POOL_MOST_THREADS;
    PfPool *pool = calloc(1, sizeof(PfPool));
    if (!pool) return PF_NO_MEMORY;
    pool->threads = calloc((size_t) threads - 1, sizeof(pthread_t));
    pool->seats = calloc((size_t) threads - 1, sizeof(Seat));
    if (!pool->threads || !pool->seats || pthread_mutex_init(&pool->lock, NULL) != 0)
    {
        free(pool->threads);
        free(pool->seats);
        free(pool);
        return PF_NO_MEMORY;
    }
    if (pthread_cond_init(&pool->wake, NULL) != 0)
    {
        pthread_mutex_destroy(&pool->lock);
        free(pool->threads);
        free(pool->seats);
        free(pool);
        return PF_NO_MEMORY;
    }
    if (pthread_cond_init(&pool->idle, NULL) != 0)
    {
        pthread_cond_destroy(&pool->wake);
        pthread_mutex_destroy(&pool->lock);
        free(pool->threads);
        free(pool->seats);
        free(pool);
        return PF_NO_MEMORY;
    }
    pool->workers = threads;
    pool->grain = DEFAULT_GRAIN;
    atomic_init(&pool->next, 0);
    for (int32_t k = 0; k < threads - 1; ++k)
    {
        pool->seats[k] = (Seat){pool, k + 1};
        if (pthread_create(&pool->threads[k], NULL, work, &pool->seats[k]) != 0)
        {
            stop_pool(pool, k);
            return PF_NO_MEMORY;
        }
    }
    *out = pool;
    return PF_OK;
}

void pf_pool_destroy(PfPool *pool)
{
    if (pool) stop_pool(pool, pool->workers - 1);
}

/* The worker the calling thread is in the open job: one of the pool's threads, or
 * else the job's caller, 0. */
static int32_t worker_of(const PfPool *pool)
{
    const pthread_t self = pthread_self();
    for (int32_t k = 0; k < pool->workers - 1; ++k)
        if (pthread_equal(self, pool->threads[k])) return k + 1;
    return 0;
}

void pf_pool_run(PfPool *pool, int32_t parts, PfPoolTask task, void *context)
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

int32_t pf_pool_automatic(void)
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
#ifdef _SC_NPROCESSORS_ONLN
    if (cores <= 0) cores = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (cores < 1) cores = 1;
    return (int32_t) (cores < AUTOMATIC_MOST ? cores : AUTOMATIC_MOST);
}

#else /* a build without threads: no pool */

struct PfPool
{
    int32_t workers;
    int64_t grain;
};

PfStatus pf_pool_create(PfPool **out, int32_t threads)
{
    (void) threads;
    *out = NULL;
    return PF_OK;
}

void pf_pool_destroy(PfPool *pool)
{
    (void) pool;
}

void pf_pool_run(PfPool *pool, int32_t parts, PfPoolTask task, void *context)
{
    (void) pool;
    for (int32_t part = 0; part < parts; ++part) task(context, part, 0);
}

int32_t pf_pool_automatic(void)
{
    return 1;
}

#endif

int32_t pf_pool_workers(const PfPool *pool)
{
    return pool ? pool->workers : 1;
}

void pf_pool_set_grain(PfPool *pool, int64_t grain)
{
    if (pool) pool->grain = grain > 1 ? grain : 1;
}

/* ---- Loops over ranges -------------------------------------------------- */

int64_t pf_pool_starts(const void *starts, int64_t i)
{
    const int64_t *start = starts;
    return start[i] - start[0] + i;
}

static int64_t weight_at(PfPoolWeight weight, const void *data, int64_t i)
{
    return weight ? weight(data, i) : i;
}

void pf_pool_ranges(const PfPool *pool, PfRanges *ranges, int64_t count,
                    PfPoolWeight weight, const void *data, int32_t most)
{
    if (count < 0) count = 0;
    const int64_t total = count > 0 ? weight_at(weight, data, count) : 0;
    int64_t parts = 1;
    if (pool && total > 0)
    {
        parts = (total - 1) / pool->grain + 1;
        const int64_t limit = 4 * (int64_t) pool->workers;
        if (parts > limit) parts = limit;
        if (parts > PF_POOL_MOST_PARTS) parts = PF_POOL_MOST_PARTS;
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
    const PfRanges *ranges;
    PfPoolBody body;
    void *context;
} Loop;

static void loop_part(void *context, int32_t part, int32_t worker)
{
    const Loop *loop = context;
    loop->body(loop->context, loop->ranges->bound[part],
               loop->ranges->bound[part + 1], part, worker);
}

void pf_pool_for(PfPool *pool, const PfRanges *ranges, PfPoolBody body,
                 void *context)
{
    Loop loop = {ranges, body, context};
    pf_pool_run(pool, ranges->parts, loop_part, &loop);
}

int64_t pf_pool_offsets(int64_t *counts, int32_t parts)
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

void pf_pool_copy(PfPool *pool, void *to, const void *from, size_t bytes)
{
    if (bytes == 0) return;
    PfRanges ranges;
    pf_pool_ranges(pool, &ranges, (int64_t) bytes, bytes_weight, NULL, 0);
    Block block = {to, from, NULL, 0};
    pf_pool_for(pool, &ranges, copy_range, &block);
}

static void zero_range(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Block *block = context;
    memset(block->to + begin, 0, (size_t) (end - begin));
}

void pf_pool_zero(PfPool *pool, void *to, size_t bytes)
{
    if (bytes == 0) return;
    PfRanges ranges;
    pf_pool_ranges(pool, &ranges, (int64_t) bytes, bytes_weight, NULL, 0);
    Block block = {to, NULL, NULL, 0};
    pf_pool_for(pool, &ranges, zero_range, &block);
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

void pf_pool_fill(PfPool *pool, int32_t *to, int32_t value, int64_t count)
{
    PfRanges ranges;
    pf_pool_ranges(pool, &ranges, count, fill_weight, NULL, 0);
    Block block = {NULL, NULL, to, value};
    pf_pool_for(pool, &ranges, fill_range, &block);
}
