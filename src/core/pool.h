/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* A fork-join pool of threads, one per presolver.
 *
 * A run hands parts of the work to the pool's workers, the caller one of them, and
 * returns when every part is done. Which worker runs a part varies from run to run,
 * so a part writes only what it owns, keyed by the part or by the items of its
 * range, and uses its worker's scratch only as scratch: the result is then the same
 * whatever the number of workers. Where the parts' results must be put together,
 * they are put together in the order of the parts (sp_pool_offsets), never in the
 * order they finish, and no floating-point sum runs across parts.
 *
 * A pool is NULL for one thread, and always in a build without threads
 * (SPRUCE_THREADS off): every function below then runs its work on the caller, in
 * order. The pool is used by one caller at a time; a run started from within a part
 * runs its parts on the worker that starts it. */

#ifndef SP_POOL_H
#define SP_POOL_H

#include "status.h"
#include <stddef.h>
#include <stdint.h>

/* The most threads a pool takes, and the most parts a loop is cut into:
 * implementation limits, the sizes of the pool's arrays. */
#define SP_POOL_MOST_THREADS 64
#define SP_POOL_MOST_PARTS 256

typedef struct SpPool SpPool;

/* The threads `threads` = 0 means: the cores of every performance level but the
 * slowest on macOS (Super and Performance cores; all of them on a machine of one
 * level), on Linux the CPUs of the process's affinity, the online cores elsewhere;
 * at most `most` (threads_automatic_max). 1 in a build without threads. */
int32_t sp_pool_automatic(int32_t most);

/* A pool of `threads` workers, the caller one of them: threads - 1 threads, started
 * here and waiting for work. With threads <= 1, or in a build without threads,
 * *pool is NULL. SP_NO_MEMORY when the threads cannot be had (*pool NULL). */
SpStatus sp_pool_create(SpPool **pool, int32_t threads);

/* Stops and joins the threads. NULL is a pool. */
void sp_pool_destroy(SpPool *pool);

/* The workers, the caller included: 1 for NULL. Scratch per worker has this many
 * slots. */
int32_t sp_pool_workers(const SpPool *pool);

/* The least work a part of a loop takes (sp_pool_ranges), in the units of its
 * weight; parallel_grain (options.def) by default. The tests set 1, which cuts
 * loops as finely as the workers allow. */
void sp_pool_set_grain(SpPool *pool, int64_t grain);

/* The pool's grain; the default for NULL. Work a loop takes a piece at a time (a
 * window of a rule's list) is sized by it, so that the tests' grain of 1 cuts it as
 * finely as it cuts loops. */
int64_t sp_pool_grain(const SpPool *pool);

/* ---- Runs --------------------------------------------------------------- */

/* Part `part` of a run, on worker `worker` (0 the caller). */
typedef void (*SpPoolTask)(void *context, int32_t part, int32_t worker);

/* Runs task(context, part, worker) once for each part in [0, parts) and returns
 * when every part has returned: what the caller wrote before is visible to every
 * part, and what the parts wrote is visible to the caller after. A worker takes the
 * next part when it is free. Without a pool, or with one part, the caller runs the
 * parts in order. */
void sp_pool_run(SpPool *pool, int32_t parts, SpPoolTask task, void *context);

/* ---- Loops over ranges -------------------------------------------------- */

/* The weight of the items [0, i) of a loop, nondecreasing in i, for 0 <= i <= the
 * items: the work they take, about. */
typedef int64_t (*SpPoolWeight)(const void *data, int64_t i);

/* The weight of a matrix's rows (or of any items) from their starts: data points to
 * count + 1 nondecreasing starts (the row starts of a CSR matrix), and item i
 * weighs its entries and 1. */
int64_t sp_pool_starts(const void *starts, int64_t i);

/* A loop over [0, count) cut into ranges: range k is [bound[k], bound[k + 1]),
 * k < parts, the ranges in order and some perhaps empty. */
typedef struct
{
    int32_t parts;
    int64_t bound[SP_POOL_MOST_PARTS + 1];
} SpRanges;

/* Cuts [0, count) into ranges of about equal weight (weight NULL: 1 per item): as
 * many as the work takes in parts of the grain at least, up to 4 per worker, and at
 * most `most` (0: no other limit), one without a pool. The cut depends on the
 * workers; a loop's result must not. */
void sp_pool_ranges(const SpPool *pool, SpRanges *ranges, int64_t count,
                    SpPoolWeight weight, const void *data, int32_t most);

/* One range of a loop, part `part` of the ranges, on worker `worker`. */
typedef void (*SpPoolBody)(void *context, int64_t begin, int64_t end, int32_t part,
                           int32_t worker);

/* Runs body over every range, as sp_pool_run runs parts. */
void sp_pool_for(SpPool *pool, const SpRanges *ranges, SpPoolBody body,
                 void *context);

/* Ordered results: counts[k], what part k of a loop gives, becomes the place of its
 * first in the parts' results put together in the order of the parts; returns their
 * number. */
int64_t sp_pool_offsets(int64_t *counts, int32_t parts);

/* ---- Sorting ------------------------------------------------------------ */

/* Sorts `count` items of `size` bytes (8 and 16 the fastest) by the uint32_t at
 * byte `key` of each, stably, in parts on the pool: a radix sort over bytes, between
 * `items` and `scratch` (room for `count` items), whose passes count the bytes of
 * each part's range and place the part's items after those of the parts before it,
 * digit by digit; a byte that every key shares costs no pass. The result is the
 * stable order, whatever the parts; it lies in the array returned, `items` or
 * `scratch`, and the other holds what it holds. NULL when memory runs out, the items
 * as they were. */
void *sp_pool_sort(SpPool *pool, void *items, void *scratch, int64_t count,
                   size_t size, size_t key);

/* ---- Helpers ------------------------------------------------------------ */

/* memcpy of `bytes`, in parts on the pool. */
void sp_pool_copy(SpPool *pool, void *to, const void *from, size_t bytes);

/* A new array holding the `count` doubles of `from`, copied in parts on the pool;
 * NULL when memory runs out. */
double *sp_pool_copy_doubles(SpPool *pool, const double *from, int64_t count);

/* to[k] = value for k < count, in parts on the pool. */
void sp_pool_fill(SpPool *pool, int32_t *to, int32_t value, int64_t count);

/* memset of `bytes` to zero, in parts on the pool. */
void sp_pool_zero(SpPool *pool, void *to, size_t bytes);

#endif
