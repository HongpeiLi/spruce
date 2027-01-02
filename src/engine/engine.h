/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The engine: what runs the passes of the batch stage, and holds what they read and
 * write. It knows memory, threads and balance; the bodies (batch/bodies.h), which it
 * makes its loops of by name, know the problem. The stage calls nothing else that
 * works in parallel, and never looks into an engine's memory: on another machine
 * than the processor it could not.
 *
 * Every pass gives the same result, bit for bit, on every engine and with any number
 * of threads. An error stays in the engine until the stage asks for it
 * (sp_engine_failed); the passes after it do nothing. */

#ifndef SP_ENGINE_H
#define SP_ENGINE_H

#include "batch/bodies.h"
#include "core/pool.h"

#include <stddef.h>

typedef struct SpEngine SpEngine;

/* An engine on a pool (NULL: on the caller) with `bytes` of memory. */
SpStatus sp_engine_open(SpEngine **engine, SpPool *pool, size_t bytes);
void sp_engine_close(SpEngine *e);
bool sp_engine_failed(const SpEngine *e);

/* ---- Memory ------------------------------------------------------------- */

/* The memory is one piece, given out as a stack: sp_engine_take gives room for
 * `count` items of `size` bytes, NULL when there is no more (the engine has then
 * failed), and sp_engine_release takes back all that was given since the mark. */
void *sp_engine_take(SpEngine *e, int64_t count, size_t size);
size_t sp_engine_mark(const SpEngine *e);
void sp_engine_release(SpEngine *e, size_t mark);

/* The bytes that sp_engine_take takes for so many items, for the sum that
 * sp_engine_open is given. */
size_t sp_engine_room(int64_t count, size_t size);

/* Arrays of the host. sp_engine_view gives what bodies read for one, its copy on a
 * machine that does not reach it; sp_engine_mirror where they write one, which
 * sp_engine_get then brings to the host. On the processor both are the array
 * itself. */
const void *sp_engine_view(SpEngine *e, const void *host, int64_t count,
                           size_t size);
void *sp_engine_mirror(SpEngine *e, void *host, int64_t count, size_t size);
void sp_engine_get(SpEngine *e, void *host, const void *mirror, int64_t count,
                   size_t size);

/* ---- Passes ------------------------------------------------------------- */

/* The body at each of `count` lines. */
void sp_engine_each(SpEngine *e, SpEach each, const SpFlat *f, int64_t count);

/* The sweep over the lines of `lines`, in *tally what it tells. */
void sp_engine_sweep(SpEngine *e, SpSweep sweep, const SpFlat *f,
                     const SpPacked *lines, SpTally *tally);

/* The items of `count` lines, written in the order of the lines; returns their
 * number. */
int64_t sp_engine_list(SpEngine *e, SpList list, const SpFlat *f, int64_t count);

/* The entries that stay of the lines that stay, moved to follow each other in their
 * order: `start` takes where those of each line that stays begin, and where the last
 * end. */
void sp_engine_pack(SpEngine *e, SpPacking packing, const SpFlat *f,
                    const SpPacked *lines, int64_t *start);

/* The transpose of `from`, whose lines cross `lines` others: start [lines + 1],
 * cross and val take its packed lines. */
void sp_engine_transpose(SpEngine *e, const SpPacked *from, int32_t lines,
                         int64_t *start, int32_t *cross, double *val);

#endif
