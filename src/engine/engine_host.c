/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The engine on the processor: one piece of memory, and loops over ranges of lines
 * on the pool.
 *
 * The loops of each pass are made here from its bodies, by name, so that the
 * compiler sees them together. A range of lines gives what it has to tell to its
 * part, and the parts are put together in their order. A line of very many entries
 * would hold up its range: it is left out of the ranges and swept after them, its
 * blocks in parallel, whose parts are then joined as the bodies define it. */

#include "core/matrix.h"
#include "engine.h"

#include <stdlib.h>
#include <string.h>

/* ---- Memory ------------------------------------------------------------- */

/* Under the address sanitizer, the engine's memory is open to its passes only: a
 * stage that looked into it would fail on a device. */
#if defined(__SANITIZE_ADDRESS__)
#define SP_GUARDED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SP_GUARDED 1
#endif
#endif
#ifdef SP_GUARDED
#include <sanitizer/asan_interface.h>
#define OPEN(at, bytes) ASAN_UNPOISON_MEMORY_REGION(at, bytes)
#define SHUT(at, bytes) ASAN_POISON_MEMORY_REGION(at, bytes)
#else
#define OPEN(at, bytes) ((void) (at), (void) (bytes))
#define SHUT(at, bytes) ((void) (at), (void) (bytes))
#endif

/* Every room starts a line of the cache, which a row of the flat problem fills. */
#define ALIGNMENT 64

struct SpEngine
{
    SpPool *pool;
    void *block;  /* as allocated */
    char *memory; /* its first aligned byte */
    size_t bytes, taken;
    bool failed;
};

SpStatus sp_engine_open(SpEngine **engine, SpPool *pool, size_t bytes)
{
    SpEngine *e = *engine = calloc(1, sizeof(SpEngine));
    if (!e) return SP_NO_MEMORY;
    e->block = bytes <= SIZE_MAX - ALIGNMENT ? malloc(bytes + ALIGNMENT) : NULL;
    if (!e->block)
    {
        free(e);
        *engine = NULL;
        return SP_NO_MEMORY;
    }
    const size_t past = (size_t) ((uintptr_t) e->block % ALIGNMENT);
    e->memory = (char *) e->block + (past > 0 ? ALIGNMENT - past : 0);
    e->bytes = bytes;
    e->pool = pool;
    SHUT(e->memory, e->bytes);
    return SP_OK;
}

void sp_engine_close(SpEngine *e)
{
    if (!e) return;
    OPEN(e->memory, e->bytes);
    free(e->block);
    free(e);
}

bool sp_engine_failed(const SpEngine *e)
{
    return e->failed;
}

size_t sp_engine_room(int64_t count, size_t size)
{
    if (count < 1) count = 1;
    if ((uint64_t) count > (SIZE_MAX - ALIGNMENT) / size) return SIZE_MAX;
    return ((size_t) count * size + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
}

void *sp_engine_take(SpEngine *e, int64_t count, size_t size)
{
    const size_t room = sp_engine_room(count, size);
    if (room > e->bytes - e->taken)
    {
        e->failed = true;
        return NULL;
    }
    void *at = e->memory + e->taken;
    e->taken += room;
    return at;
}

size_t sp_engine_mark(const SpEngine *e)
{
    return e->taken;
}

void sp_engine_release(SpEngine *e, size_t mark)
{
    e->taken = mark;
}

const void *sp_engine_view(SpEngine *e, const void *host, int64_t count, size_t size)
{
    (void) e;
    (void) count;
    (void) size;
    return host;
}

void *sp_engine_mirror(SpEngine *e, void *host, int64_t count, size_t size)
{
    (void) e;
    (void) count;
    (void) size;
    return host;
}

void sp_engine_get(SpEngine *e, void *host, const void *mirror, int64_t count,
                   size_t size)
{
    (void) e;
    (void) host;
    (void) mirror;
    (void) count;
    (void) size;
}

/* ---- Loops over ranges of lines ----------------------------------------- */

typedef struct
{
    const SpFlat *f;
    const SpPacked *lines;
    int64_t block; /* entries of a block: a line of more is swept apart */
    int64_t *start;
    /* per part: what its range tells; the very long lines it left out; its items, or
     * lines and entries, and then where its first goes */
    SpTally tally[SP_POOL_MOST_PARTS];
    int64_t left_out[SP_POOL_MOST_PARTS];
    int64_t items[SP_POOL_MOST_PARTS], entries[SP_POOL_MOST_PARTS];
} Pass;

static SpTally no_tally(void)
{
    SpTally t = {{0}, INT32_MAX};
    return t;
}

static void add_tally(SpTally *to, const SpTally *t)
{
    for (int k = 0; k < SP_TALLY_SUMS; ++k) to->sum[k] += t->sum[k];
    sp_tally_least(to, t->least);
}

/* The entries of a block of a line of `len` entries: the largest power of SP_PIECE
 * below it, so that the line is one group of blocks; 1 when it is one piece. */
static inline int64_t block_of(int64_t len)
{
    int64_t block = 1;
    while (len > block * SP_PIECE) block *= SP_PIECE;
    return block;
}

static inline int64_t until(int64_t k, int64_t block, int64_t end)
{
    return end - k > block ? k + block : end;
}

/* A line swept apart: its blocks and their parts. */
typedef struct
{
    const Pass *pass;
    int32_t line;
    int64_t begin, end, block;
    void *parts;
} Long;

static int64_t blocks_weight(const void *data, int64_t i)
{
    const Long *l = data;
    return i * l->block;
}

/* name_fold: the part of entries [k, end) of a line.
 * name_range: the lines of a range, but very long ones, which it counts.
 * name_blocks, name_long: a very long line; false without memory for its parts. */
#define SWEEP_LOOPS(name)                                                           \
    static void name##_fold(const SpFlat *f, int32_t line, int64_t k, int64_t end,  \
                            name##_Part *p)                                         \
    {                                                                               \
        const int64_t block = block_of(end - k);                                    \
        if (block == 1)                                                             \
        {                                                                           \
            name##_start(f, line, p);                                               \
            for (; k < end; ++k) name##_add(f, line, k, p);                         \
            return;                                                                 \
        }                                                                           \
        name##_fold(f, line, k, k + block, p);                                      \
        for (k += block; k < end; k = until(k, block, end))                         \
        {                                                                           \
            name##_Part q;                                                          \
            name##_fold(f, line, k, until(k, block, end), &q);                      \
            name##_join(f, p, &q);                                                  \
        }                                                                           \
    }                                                                               \
    static void name##_range(void *context, int64_t begin, int64_t end,             \
                             int32_t part, int32_t worker)                          \
    {                                                                               \
        (void) worker;                                                              \
        Pass *pass = context;                                                       \
        const SpFlat *f = pass->f;                                                  \
        const int64_t *start = pass->lines->start;                                  \
        SpTally t = no_tally();                                                     \
        int64_t left_out = 0;                                                       \
        for (int64_t v = begin; v < end; ++v)                                       \
        {                                                                           \
            const int32_t line = (int32_t) v;                                       \
            if (start[v + 1] - start[v] > pass->block)                              \
            {                                                                       \
                ++left_out;                                                         \
                continue;                                                           \
            }                                                                       \
            if (!name##_wants(f, line)) continue;                                   \
            name##_Part p;                                                          \
            if (start[v + 1] - start[v] > SP_PIECE)                                 \
                name##_fold(f, line, start[v], start[v + 1], &p);                   \
            else                                                                    \
            {                                                                       \
                name##_start(f, line, &p);                                          \
                for (int64_t k = start[v]; k < start[v + 1]; ++k)                   \
                    name##_add(f, line, k, &p);                                     \
            }                                                                       \
            name##_end(f, line, &p, &t);                                            \
        }                                                                           \
        pass->tally[part] = t;                                                      \
        pass->left_out[part] = left_out;                                            \
    }                                                                               \
    static void name##_blocks(void *context, int64_t begin, int64_t end,            \
                              int32_t part, int32_t worker)                         \
    {                                                                               \
        (void) part;                                                                \
        (void) worker;                                                              \
        const Long *l = context;                                                    \
        for (int64_t b = begin; b < end; ++b)                                       \
        {                                                                           \
            const int64_t k = l->begin + b * l->block;                              \
            name##_fold(l->pass->f, l->line, k, until(k, l->block, l->end),         \
                        (name##_Part *) l->parts + b);                              \
        }                                                                           \
    }                                                                               \
    static bool name##_long(SpPool *pool, const Pass *pass, int32_t line,           \
                            SpTally *t)                                             \
    {                                                                               \
        const SpFlat *f = pass->f;                                                  \
        const int64_t *start = pass->lines->start;                                  \
        if (!name##_wants(f, line)) return true;                                    \
        int64_t count = (start[line + 1] - start[line] - 1) / pass->block + 1;      \
        name##_Part *parts = malloc((size_t) count * sizeof(name##_Part));          \
        if (!parts) return false;                                                   \
        Long l = {pass, line, start[line], start[line + 1], pass->block, parts};    \
        SpRanges ranges;                                                            \
        sp_pool_ranges(pool, &ranges, count, blocks_weight, &l, 0);                 \
        sp_pool_for(pool, &ranges, name##_blocks, &l);                              \
        for (; count > 1; count = (count - 1) / SP_PIECE + 1)                       \
            for (int64_t from = 0, to = 0; from < count; from += SP_PIECE, ++to)    \
            {                                                                       \
                if (to != from) parts[to] = parts[from];                            \
                for (int64_t q = from + 1; q < until(from, SP_PIECE, count); ++q)   \
                    name##_join(f, &parts[to], &parts[q]);                          \
            }                                                                       \
        name##_end(f, line, parts, t);                                              \
        free(parts);                                                                \
        return true;                                                                \
    }

#define EACH_LOOP(name)                                                             \
    static void name##_range(void *context, int64_t begin, int64_t end,             \
                             int32_t part, int32_t worker)                          \
    {                                                                               \
        (void) part;                                                                \
        (void) worker;                                                              \
        const SpFlat *f = ((const Pass *) context)->f;                              \
        for (int64_t i = begin; i < end; ++i) name##_at(f, i);                      \
    }

/* name_counted: the items of a range; name_written: the items, from the place of its
 * first. */
#define LIST_LOOPS(name)                                                            \
    static void name##_counted(void *context, int64_t begin, int64_t end,           \
                               int32_t part, int32_t worker)                        \
    {                                                                               \
        (void) worker;                                                              \
        Pass *pass = context;                                                       \
        int64_t items = 0;                                                          \
        for (int64_t i = begin; i < end; ++i)                                       \
            items += name##_count(pass->f, (int32_t) i);                            \
        pass->items[part] = items;                                                  \
    }                                                                               \
    static void name##_written(void *context, int64_t begin, int64_t end,           \
                               int32_t part, int32_t worker)                        \
    {                                                                               \
        (void) worker;                                                              \
        const Pass *pass = context;                                                 \
        int64_t place = pass->items[part];                                          \
        for (int64_t i = begin; i < end; ++i)                                       \
        {                                                                           \
            const int items = name##_count(pass->f, (int32_t) i);                   \
            name##_write(pass->f, (int32_t) i, place);                              \
            place += items;                                                         \
        }                                                                           \
    }

/* name_measured: the lines and entries of a range that stay; name_moved: the
 * entries, from the place of its first. */
#define PACKING_LOOPS(name)                                                         \
    static void name##_measured(void *context, int64_t begin, int64_t end,          \
                                int32_t part, int32_t worker)                       \
    {                                                                               \
        (void) worker;                                                              \
        Pass *pass = context;                                                       \
        const SpFlat *f = pass->f;                                                  \
        const int64_t *start = pass->lines->start;                                  \
        int64_t lines = 0, entries = 0;                                             \
        for (int64_t v = begin; v < end; ++v)                                       \
        {                                                                           \
            if (!name##_wants(f, (int32_t) v)) continue;                            \
            ++lines;                                                                \
            for (int64_t k = start[v]; k < start[v + 1]; ++k)                       \
                entries += name##_keeps(f, k);                                      \
        }                                                                           \
        pass->items[part] = lines;                                                  \
        pass->entries[part] = entries;                                              \
    }                                                                               \
    static void name##_moved(void *context, int64_t begin, int64_t end,             \
                             int32_t part, int32_t worker)                          \
    {                                                                               \
        (void) worker;                                                              \
        const Pass *pass = context;                                                 \
        const SpFlat *f = pass->f;                                                  \
        const int64_t *start = pass->lines->start;                                  \
        int64_t line = pass->items[part], place = pass->entries[part];              \
        for (int64_t v = begin; v < end; ++v)                                       \
        {                                                                           \
            if (!name##_wants(f, (int32_t) v)) continue;                            \
            pass->start[line++] = place;                                            \
            for (int64_t k = start[v]; k < start[v + 1]; ++k)                       \
                if (name##_keeps(f, k)) name##_move(f, k, place++);                 \
        }                                                                           \
    }

SP_SWEEPS(SWEEP_LOOPS)
SP_EACHES(EACH_LOOP)
SP_LISTS(LIST_LOOPS)
SP_PACKINGS(PACKING_LOOPS)

/* ---- The passes --------------------------------------------------------- */

static const struct
{
    SpPoolBody range;
    bool (*long_line)(SpPool *pool, const Pass *pass, int32_t line, SpTally *t);
} sweeps[] = {
#define LOOPS(name) {name##_range, name##_long},
    SP_SWEEPS(LOOPS)
#undef LOOPS
};

static const SpPoolBody eaches[] = {
#define LOOPS(name) name##_range,
    SP_EACHES(LOOPS)
#undef LOOPS
};

static const struct
{
    SpPoolBody counted, written;
} lists[] = {
#define LOOPS(name) {name##_counted, name##_written},
    SP_LISTS(LOOPS)
#undef LOOPS
};

static const struct
{
    SpPoolBody measured, moved;
} packings[] = {
#define LOOPS(name) {name##_measured, name##_moved},
    SP_PACKINGS(LOOPS)
#undef LOOPS
};

/* A pass's scratch, and its memory open; NULL, the engine failed, without room. */
static Pass *begin_pass(SpEngine *e, const SpFlat *f, const SpPacked *lines)
{
    if (e->failed) return NULL;
    Pass *pass = malloc(sizeof(Pass));
    if (!pass)
    {
        e->failed = true;
        return NULL;
    }
    pass->f = f;
    pass->lines = lines;
    pass->start = NULL;
    /* a block holds the grain of the pool or more */
    pass->block = e->pool ? SP_PIECE : INT64_MAX;
    while (pass->block < sp_pool_grain(e->pool)) pass->block *= SP_PIECE;
    OPEN(e->memory, e->bytes);
    return pass;
}

static void end_pass(SpEngine *e, Pass *pass)
{
    SHUT(e->memory, e->bytes);
    free(pass);
}

void sp_engine_each(SpEngine *e, SpEach each, const SpFlat *f, int64_t count)
{
    Pass *pass = begin_pass(e, f, NULL);
    if (!pass) return;
    SpRanges ranges;
    sp_pool_ranges(e->pool, &ranges, count, NULL, NULL, 0);
    sp_pool_for(e->pool, &ranges, eaches[each], pass);
    end_pass(e, pass);
}

void sp_engine_sweep(SpEngine *e, SpSweep sweep, const SpFlat *f,
                     const SpPacked *lines, SpTally *tally)
{
    *tally = no_tally();
    Pass *pass = begin_pass(e, f, lines);
    if (!pass) return;
    const int64_t *start = lines->start;
    SpRanges ranges;
    sp_pool_ranges(e->pool, &ranges, lines->lines, sp_pool_starts, start, 0);
    sp_pool_for(e->pool, &ranges, sweeps[sweep].range, pass);
    for (int32_t part = 0; part < ranges.parts; ++part)
    {
        add_tally(tally, &pass->tally[part]);
        int64_t left = pass->left_out[part];
        for (int64_t v = ranges.bound[part]; left > 0; ++v)
        {
            if (start[v + 1] - start[v] <= pass->block) continue;
            if (!sweeps[sweep].long_line(e->pool, pass, (int32_t) v, tally))
                e->failed = true;
            --left;
        }
    }
    end_pass(e, pass);
}

int64_t sp_engine_list(SpEngine *e, SpList list, const SpFlat *f, int64_t count)
{
    Pass *pass = begin_pass(e, f, NULL);
    if (!pass) return 0;
    SpRanges ranges;
    sp_pool_ranges(e->pool, &ranges, count, NULL, NULL, 0);
    sp_pool_for(e->pool, &ranges, lists[list].counted, pass);
    const int64_t items = sp_pool_offsets(pass->items, ranges.parts);
    sp_pool_for(e->pool, &ranges, lists[list].written, pass);
    end_pass(e, pass);
    return items;
}

void sp_engine_pack(SpEngine *e, SpPacking packing, const SpFlat *f,
                    const SpPacked *lines, int64_t *start)
{
    Pass *pass = begin_pass(e, f, lines);
    if (!pass) return;
    pass->start = start;
    SpRanges ranges;
    sp_pool_ranges(e->pool, &ranges, lines->lines, sp_pool_starts, lines->start, 0);
    sp_pool_for(e->pool, &ranges, packings[packing].measured, pass);
    const int64_t left = sp_pool_offsets(pass->items, ranges.parts);
    const int64_t entries = sp_pool_offsets(pass->entries, ranges.parts);
    start[left] = entries;
    sp_pool_for(e->pool, &ranges, packings[packing].moved, pass);
    end_pass(e, pass);
}

void sp_engine_transpose(SpEngine *e, const SpPacked *from, int32_t lines,
                         int64_t *start, int32_t *cross, double *val)
{
    if (e->failed) return;
    OPEN(e->memory, e->bytes);
    const SpCsr csr = {from->lines,
                       lines,
                       from->start[from->lines],
                       (int64_t *) from->start,
                       (int32_t *) from->cross,
                       (double *) from->val};
    if (sp_csr_transpose(&csr, start, cross, val, e->pool) != SP_OK)
        e->failed = true;
    SHUT(e->memory, e->bytes);
}
