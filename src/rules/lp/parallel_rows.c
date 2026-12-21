/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Parallel rows (PSLP's parallel-row explorer). Of a group of rows that are
 * multiples of each other one row r stays, an equality if the group has one. Every
 * other row p, with r = ratio * p and p = weight * r (the ratios of their pivots,
 * pivot_r / pivot_p and pivot_p / pivot_r), lends r its sides where they are
 * tighter, and goes:
 *
 *     side(r, upper, ratio * hi_p, p, ratio)    (ratio * lo_p when ratio < 0)
 *     side(r, lower, ratio * lo_p, p, ratio)    (ratio * hi_p when ratio < 0)
 *     drop_row(p, PARALLEL, r, weight)
 *
 * A side that crosses the other side of r proves infeasibility, and so do parallel
 * equalities with different right-hand sides: `side` returns SP_INFEASIBLE.
 *
 * Finding the groups (design §12.2: hash, sort, verify, as PSLP does). Every row is
 * hashed. Scaled so that its pivot, the coefficient of its smallest column, is 1,
 * each entry contributes a mix of its column and its scaled coefficient rounded to
 * 20 bits of mantissa, and the hash is the sum of the contributions: multiples of a
 * row hash alike, whatever the order of their entries. Rows are sorted by hash with
 * a radix sort, and rows with equal hashes are compared exactly with
 * sp_proportional, through a position map that holds the leader of their group,
 * as sp_drop_row compares them; the rule compares nothing more, and the primitives
 * check its plans (propose). Rounding can split a group across hashes only when a
 * scaled coefficient lies within rounding error of a rounding boundary: a missed
 * reduction, never a wrong one.
 *
 * Candidates are the rows whose coefficients changed. A group without one was
 * there, unchanged, on an earlier run, so only groups with a candidate are
 * proposed, in the order of their first rows, which does not depend on the hash.
 * The hashes are kept in the rule's state: the first run hashes every row, a later
 * run its candidates, and compares a candidate only with the rows of its hash, so
 * that a run costs about what changed, not O(nnz) (a MEDIUM rerun after
 * EXHAUSTIVE cost QPLIB 8547 0.13 s for nothing). The same machinery finds
 * parallel columns through A' (parallel.h).
 *
 * On the workspace's pool (design §12.7) the hashes of a first build, and those of
 * many candidates, are made in parts, each line's from the line alone; the index
 * lists its lines in parts, each after the count of the parts before it, and sorts
 * them in parts (sp_pool_sort), the same stable sort: the index, the groups and the
 * plans are those of one thread. The grouping stays serial: its position map over
 * the columns would be one more per worker, for a few milliseconds. */

#include "parallel.h"
#include "schedule/rule.h"

#include <string.h>

/* ---- Pivots ------------------------------------------------------------- */

/* The offset of the smallest column of a nonempty line. */
static int64_t pivot_offset(const SpMatrix *M, int32_t line)
{
    const int32_t *idx = sp_matrix_cols(M, line);
    int64_t first = 0;
    for (int64_t k = 1; k < sp_matrix_len(M, line); ++k)
        if (idx[k] < idx[first]) first = k;
    return first;
}

double sp_parallel_pivot(const SpMatrix *M, int32_t line)
{
    return sp_matrix_vals(M, line)[pivot_offset(M, line)];
}

/* ---- Hashing ------------------------------------------------------------ */

/* A scaled coefficient rounded to 20 bits of mantissa: the top 32 bits of the
 * double (sign, exponent and 20 bits of fraction), rounded to nearest. */
static uint64_t rounded(double x)
{
    x += 0.0; /* -0 becomes +0 */
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits + 0x80000000u) >> 32;
}

/* The contribution of one entry, column and rounded scaled coefficient, to the
 * hash of its line. Multiply, fold, multiply: the halves of the result depend on
 * the column and the coefficient alike, so that sums of contributions differ. */
static uint64_t entry_hash(int32_t column, double scaled)
{
    const uint64_t x = ((uint64_t) (uint32_t) column << 32 | rounded(scaled)) *
                       0x9e3779b97f4a7c15ull;
    return (x ^ (x >> 32)) * 0xd6e8feb86659fd93ull;
}

/* The hash of a nonempty line scaled so that its pivot is 1, which it stores in
 * *pivot. The pivot entry carries the scaled extra coefficient instead of that 1.
 * The sum does not depend on the order of the entries and can be computed in
 * parallel. */
static uint32_t line_hash(const SpMatrix *M, int32_t i, double extra, double *pivot)
{
    const int64_t len = sp_matrix_len(M, i), first = pivot_offset(M, i);
    const int32_t *idx = sp_matrix_cols(M, i);
    const double *val = sp_matrix_vals(M, i);
    *pivot = val[first];
    const double scale = 1.0 / val[first];
    uint64_t h = entry_hash(idx[first], extra * scale);
    for (int64_t k = 0; k < len; ++k)
        if (k != first) h += entry_hash(idx[k], val[k] * scale);
    return (uint32_t) (h >> 32);
}

/* ---- Sorting ------------------------------------------------------------ */

typedef struct
{
    uint32_t key;
    int32_t line;
} Keyed;

/* Stable sort by key: an LSD radix sort over bytes that skips the bytes every key
 * shares; insertion sort for short arrays. */
static void sort_by_key(Keyed *a, Keyed *scratch, int64_t n)
{
    if (n < 64)
    {
        for (int64_t i = 1; i < n; ++i)
        {
            const Keyed x = a[i];
            int64_t j = i;
            for (; j > 0 && a[j - 1].key > x.key; --j) a[j] = a[j - 1];
            a[j] = x;
        }
        return;
    }
    Keyed *from = a, *to = scratch;
    for (int shift = 0; shift < 32; shift += 8)
    {
        int64_t count[256] = {0};
        for (int64_t i = 0; i < n; ++i) ++count[(from[i].key >> shift) & 0xff];
        if (count[(from[0].key >> shift) & 0xff] == n) continue;
        int64_t sum = 0;
        for (int d = 0; d < 256; ++d)
        {
            const int64_t c = count[d];
            count[d] = sum;
            sum += c;
        }
        for (int64_t i = 0; i < n; ++i)
            to[count[(from[i].key >> shift) & 0xff]++] = from[i];
        Keyed *swap = from;
        from = to;
        to = swap;
    }
    if (from != a) memcpy(a, from, (size_t) n * sizeof(Keyed));
}

/* ---- Grouping ----------------------------------------------------------- */

/* What the grouping reads, and its scratch. */
typedef struct
{
    const SpMatrix *M;
    const double *extra;
    const uint8_t *marked;   /* per line, or NULL */
    const uint32_t *stamped; /* or per line: marked when equal to `stamp` */
    uint32_t stamp;
    const SpNumerics *nm;
    double *pivot; /* [M->rows]: the pivots of the lines grouped */
    int32_t *map;  /* [M->cols]: a position map, all -1 between leaders */
} Grouping;

/* Line q (and its extra coefficient) is a multiple of the leader, which the
 * position map holds. */
static bool multiple_of(const Grouping *g, int32_t q, int32_t leader)
{
    const double ratio = g->pivot[q] / g->pivot[leader];
    return sp_matrix_multiple_of_scattered(g->M, q, leader, ratio, g->map, g->nm) &&
           (!g->extra ||
            sp_proportional(g->extra[q], ratio, g->extra[leader], g->nm));
}

void sp_parallel_groups_free(SpParallelGroups *groups)
{
    free(groups->member);
    free(groups->pivot);
    free(groups->start);
    memset(groups, 0, sizeof(*groups));
}

/* Whether a group holds a marked line; every group does without marks. */
static bool holds_marked(const Grouping *g, const int32_t *member, int64_t size)
{
    if (!g->marked && !g->stamped) return true;
    for (int64_t k = 0; k < size; ++k)
        if (g->marked ? g->marked[member[k]] != 0
                      : g->stamped[member[k]] == g->stamp)
            return true;
    return false;
}

/* Splits a run of lines with equal hashes into groups: each line not yet grouped
 * leads a group of the later lines that are multiples of it. A run normally holds a
 * single group; distinct groups share a hash only by collision or near-parallelism.
 * A group without a marked line still takes its members, as it does without marks,
 * and is then dropped. */
static void group_run(const Grouping *g, const Keyed *run, int64_t size,
                      uint8_t *taken, SpParallelGroups *out)
{
    int64_t end = out->start[out->count];
    for (int64_t t = 0; t + 1 < size; ++t)
    {
        if (taken[t]) continue;
        const int32_t leader = run[t].line;
        const int64_t first = end;
        out->pivot[end] = g->pivot[leader];
        out->member[end++] = leader;
        sp_matrix_scatter(g->M, leader, g->map);
        for (int64_t u = t + 1; u < size; ++u)
            if (!taken[u] && multiple_of(g, run[u].line, leader))
            {
                taken[u] = 1;
                out->pivot[end] = g->pivot[run[u].line];
                out->member[end++] = run[u].line;
            }
        sp_matrix_gather(g->M, leader, g->map);
        if (end - first >= 2 && holds_marked(g, out->member + first, end - first))
            out->start[++out->count] = end;
        else
            end = first;
    }
}

/* Copies groups into `out` in increasing order of their leaders. `order` and
 * `scratch` hold from->count entries. */
static SpStatus by_leader(const SpParallelGroups *from, Keyed *order, Keyed *scratch,
                          SpParallelGroups *out)
{
    const int64_t count = from->count, members = from->start[count];
    out->member = malloc((size_t) (members > 0 ? members : 1) * sizeof(int32_t));
    out->pivot = malloc((size_t) (members > 0 ? members : 1) * sizeof(double));
    out->start = malloc((size_t) (count + 1) * sizeof(int64_t));
    if (!out->member || !out->pivot || !out->start) return SP_NO_MEMORY;
    for (int64_t g = 0; g < count; ++g)
        order[g] = (Keyed) {(uint32_t) from->member[from->start[g]], (int32_t) g};
    sort_by_key(order, scratch, count);
    out->start[0] = 0;
    for (int64_t k = 0; k < count; ++k)
    {
        const int64_t first = from->start[order[k].line];
        const int64_t size = from->start[order[k].line + 1] - first;
        memcpy(out->member + out->start[k], from->member + first,
               (size_t) size * sizeof(int32_t));
        memcpy(out->pivot + out->start[k], from->pivot + first,
               (size_t) size * sizeof(double));
        out->start[k + 1] = out->start[k] + size;
    }
    out->count = count;
    return SP_OK;
}

SpStatus sp_parallel_groups(const SpMatrix *M, const double *extra,
                            const int32_t *lines, int64_t count,
                            const uint8_t *marked, const SpNumerics *nm,
                            SpParallelGroups *out)
{
    memset(out, 0, sizeof(*out));
    if (count < 2) return SP_OK;
    SpParallelGroups found = {0}; /* in the order of their hashes */
    Grouping g = {M,
                  extra,
                  marked,
                  NULL,
                  0,
                  nm,
                  malloc((size_t) (M->rows > 0 ? M->rows : 1) * sizeof(double)),
                  malloc((size_t) (M->cols > 0 ? M->cols : 1) * sizeof(int32_t))};
    Keyed *keyed = malloc((size_t) count * sizeof(Keyed));
    Keyed *scratch = malloc((size_t) count * sizeof(Keyed));
    uint8_t *taken = calloc((size_t) count, 1);
    found.member = malloc((size_t) count * sizeof(int32_t));
    found.pivot = malloc((size_t) count * sizeof(double));
    found.start = malloc((size_t) (count / 2 + 2) * sizeof(int64_t));
    SpStatus status = SP_NO_MEMORY;
    if (g.pivot && g.map && keyed && scratch && taken && found.member &&
        found.pivot && found.start)
    {
        for (int32_t c = 0; c < M->cols; ++c) g.map[c] = -1;
        for (int64_t t = 0; t < count; ++t)
        {
            const int32_t i = lines[t];
            keyed[t] =
                (Keyed) {line_hash(M, i, extra ? extra[i] : 0.0, &g.pivot[i]), i};
        }
        /* Stable: the lines of a run stay in increasing order. */
        sort_by_key(keyed, scratch, count);
        found.start[0] = 0;
        for (int64_t b = 0, e; b < count; b = e)
        {
            for (e = b + 1; e < count && keyed[e].key == keyed[b].key;) ++e;
            if (e - b >= 2) group_run(&g, keyed + b, e - b, taken + b, &found);
        }
        status = by_leader(&found, keyed, scratch, out);
    }
    free(g.pivot);
    free(g.map);
    free(keyed);
    free(scratch);
    free(taken);
    sp_parallel_groups_free(&found);
    if (status != SP_OK) sp_parallel_groups_free(out);
    return status;
}

/* ---- The index --------------------------------------------------------- */

/* The hashes of the eligible lines of M, kept in a rule's state from run to run:
 * per line its hash and pivot; `sorted`, the (hash, line) of every line indexed
 * when it was last rebuilt, by hash and then line; `delta`, those of the lines
 * rehashed since. A later run rehashes only its candidates, the lines that changed,
 * into the delta, and looks up each candidate's hash in both; an entry whose line
 * has since changed its hash, or is no longer indexed, is passed over. The index is
 * rebuilt, from the hashes it holds, once the delta outgrows an eighth of it. */
typedef struct
{
    SpRuleState base;
    bool built;
    int64_t lines, cols; /* the lines and columns of M covered */
    uint32_t *hash;      /* per line, while indexed */
    double *pivot;       /* per line, while indexed */
    uint8_t *indexed;    /* per line */
    Keyed *sorted, *delta, *scratch;
    int64_t n_sorted, n_delta, capacity; /* the arrays of Keyed hold `capacity` */
    uint32_t *marked;  /* per line: the run that marked it a candidate */
    uint32_t *grouped; /* per line: the run that took it into a run of hashes */
    uint32_t run;
    int32_t *map; /* per column: -1 between uses */
    uint8_t *taken;
} Index;

static void release_index(SpRuleState *state)
{
    Index *x = (Index *) state;
    free(x->hash);
    free(x->pivot);
    free(x->indexed);
    free(x->sorted);
    free(x->delta);
    free(x->scratch);
    free(x->marked);
    free(x->grouped);
    free(x->map);
    free(x->taken);
    free(x);
}

/* Grows an array of `count` elements of `size` bytes to `wider`, the new bytes set
 * to `fill`, or left as they come with a negative `fill`. */
static bool widen(void **array, int64_t count, int64_t wider, size_t size, int fill)
{
    char *p = realloc(*array, (size_t) wider * size);
    if (!p) return false;
    if (fill >= 0)
        memset(p + (size_t) count * size, fill, (size_t) (wider - count) * size);
    *array = p;
    return true;
}

/* Covers the lines and columns of M. */
static bool fit(Index *x, const SpMatrix *M)
{
    const int64_t lines = M->rows > 0 ? M->rows : 1,
                  cols = M->cols > 0 ? M->cols : 1;
    if (lines > x->lines)
    {
        /* sorted and delta: a line once, and the delta an eighth more (rebuilt
         * beyond); scratch: a run of hashes and the scratch of its sort, or the
         * runs of a full pass and the scratch of theirs (group_all) */
        const int64_t had = x->lines, entries = lines + lines / 8 + 16;
        if (!widen((void **) &x->hash, had, lines, sizeof(uint32_t), 0) ||
            !widen((void **) &x->pivot, had, lines, sizeof(double), 0) ||
            !widen((void **) &x->indexed, had, lines, 1, 0) ||
            !widen((void **) &x->marked, had, lines, sizeof(uint32_t), 0) ||
            !widen((void **) &x->grouped, had, lines, sizeof(uint32_t), 0) ||
            !widen((void **) &x->taken, had, lines, 1, 0) ||
            !widen((void **) &x->sorted, x->capacity, entries, sizeof(Keyed), -1) ||
            !widen((void **) &x->delta, x->capacity, entries, sizeof(Keyed), -1) ||
            !widen((void **) &x->scratch, 2 * had, 2 * lines, sizeof(Keyed), -1))
            return false;
        x->lines = lines;
        x->capacity = entries;
    }
    if (cols > x->cols)
    {
        if (!widen((void **) &x->map, x->cols, cols, sizeof(int32_t), 0xff)) /* -1 */
            return false;
        x->cols = cols;
    }
    return true;
}

/* The index of the rule's state, made or widened; NULL when memory runs out, the
 * state then released. */
static Index *index_of(SpRuleState **state, const SpMatrix *M)
{
    Index *x = state ? (Index *) *state : NULL;
    if (!x)
    {
        x = calloc(1, sizeof(Index));
        if (!x) return NULL;
        x->base.release = release_index;
        if (state) *state = &x->base;
    }
    if (fit(x, M)) return x;
    if (state) *state = NULL;
    release_index(&x->base);
    return NULL;
}

/* ---- Hashing on a pool (design §12.7) ---------------------------------- */

/* A candidate's hash, made ahead of the serial pass that takes it (rehash_on). */
typedef struct
{
    double pivot;
    uint32_t hash;
    uint8_t eligible;
} Hashed;

typedef struct
{
    const SpWorkspace *ws;
    const SpMatrix *M;
    const double *extra;
    bool (*eligible)(const SpWorkspace *ws, int32_t line);
    Index *x;
    const int32_t *lines; /* the candidates (rehash_on) */
    Hashed *hashed;       /* per candidate */
    int64_t
        at[SP_POOL_MOST_PARTS]; /* per part: its indexed lines, then their place */
} HashRun;

/* Lines weigh as much as about four entries (hash_on, rehash_on, rebuild). */
static int64_t line_weight(const void *data, int64_t i)
{
    (void) data;
    return 4 * i;
}

/* Every line of a part: whether it is indexed, its hash and pivot. */
static void hash_part(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    (void) part;
    (void) worker;
    const HashRun *run = context;
    Index *x = run->x;
    for (int64_t t = begin; t < end; ++t)
    {
        const int32_t i = (int32_t) t;
        if ((x->indexed[i] = run->eligible(run->ws, i)) != 0)
            x->hash[i] =
                line_hash(run->M, i, run->extra ? run->extra[i] : 0.0, &x->pivot[i]);
    }
}

/* The first build's hashes, every line on its own (line_hash), in parts. False when
 * the lines are too few for parts, and nothing is done. */
static bool hash_on(const SpWorkspace *ws, const SpMatrix *M, const double *extra,
                    bool (*eligible)(const SpWorkspace *ws, int32_t line), Index *x)
{
    SpRanges ranges;
    sp_pool_ranges(ws->pool, &ranges, M->rows, line_weight, NULL, 0);
    if (ranges.parts < 2) return false;
    HashRun run = {.ws = ws, .M = M, .extra = extra, .eligible = eligible, .x = x};
    sp_pool_for(ws->pool, &ranges, hash_part, &run);
    return true;
}

/* Each candidate of a part: whether it is eligible, its hash and pivot, kept for
 * the candidate, not yet for its line. */
static void rehash_part(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) part;
    (void) worker;
    const HashRun *run = context;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t i = run->lines[k];
        Hashed *h = &run->hashed[k];
        h->eligible = i < run->M->rows && run->eligible(run->ws, i);
        if (h->eligible)
            h->hash =
                line_hash(run->M, i, run->extra ? run->extra[i] : 0.0, &h->pivot);
    }
}

/* The candidates' hashes, made in parts; NULL when they are too few for parts or
 * memory runs out, and the serial pass makes them. The pass takes them in the
 * order of the candidates, each line once: the hashes, a function of the line, are
 * the ones it would make. The caller frees the result. */
static Hashed *rehash_on(const SpWorkspace *ws, const SpMatrix *M,
                         const double *extra,
                         bool (*eligible)(const SpWorkspace *ws, int32_t line),
                         const int32_t *candidates, int64_t count)
{
    if (!ws->pool) return NULL;
    SpRanges ranges;
    sp_pool_ranges(ws->pool, &ranges, count, line_weight, NULL, 0);
    if (ranges.parts < 2) return NULL;
    Hashed *hashed = malloc((size_t) count * sizeof(Hashed));
    if (!hashed) return NULL;
    HashRun run = {.ws = ws,
                   .M = M,
                   .extra = extra,
                   .eligible = eligible,
                   .lines = candidates,
                   .hashed = hashed};
    sp_pool_for(ws->pool, &ranges, rehash_part, &run);
    return hashed;
}

static void list_count(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) worker;
    HashRun *run = context;
    int64_t count = 0;
    for (int64_t i = begin; i < end; ++i) count += run->x->indexed[i] != 0;
    run->at[part] = count;
}

static void list_write(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) worker;
    const HashRun *run = context;
    Index *x = run->x;
    int64_t at = run->at[part];
    for (int64_t i = begin; i < end; ++i)
        if (x->indexed[i]) x->sorted[at++] = (Keyed) {x->hash[i], (int32_t) i};
}

/* Rebuilds `sorted` from the hashes of the indexed lines, in increasing order of
 * lines, so that a stable sort leaves each run of hashes in increasing order. On a
 * pool, the lines are listed in parts, each after the count of the parts before
 * it, and sorted in parts (sp_pool_sort): the same list, the same stable order. */
static void rebuild(Index *x, const SpMatrix *M, SpPool *pool)
{
    SpRanges ranges;
    ranges.parts = 1;
    if (pool) sp_pool_ranges(pool, &ranges, M->rows, line_weight, NULL, 0);
    int64_t n = 0;
    if (ranges.parts > 1)
    {
        HashRun run = {.x = x};
        sp_pool_for(pool, &ranges, list_count, &run);
        n = sp_pool_offsets(run.at, ranges.parts);
        sp_pool_for(pool, &ranges, list_write, &run);
        const Keyed *sorted =
            sp_pool_sort(pool, x->sorted, x->scratch, n, sizeof(Keyed), 0);
        if (!sorted)
            sort_by_key(x->sorted, x->scratch, n);
        else if (sorted != x->sorted)
            sp_pool_copy(pool, x->sorted, sorted, (size_t) n * sizeof(Keyed));
    }
    else
    {
        for (int32_t i = 0; i < M->rows; ++i)
            if (x->indexed[i]) x->sorted[n++] = (Keyed) {x->hash[i], i};
        sort_by_key(x->sorted, x->scratch, n);
    }
    x->n_sorted = n;
    x->n_delta = 0;
}

/* The first entry of `a` (n entries, sorted by key) whose key is not below `key`. */
static int64_t lower_bound(const Keyed *a, int64_t n, uint32_t key)
{
    int64_t lo = 0, hi = n;
    while (lo < hi)
    {
        const int64_t mid = lo + (hi - lo) / 2;
        if (a[mid].key < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* Appends to `run` (count entries) the current, eligible lines of a[from..] whose
 * hash is `key`, each once per run. */
static int64_t collect(Index *x, const SpWorkspace *ws,
                       bool (*eligible)(const SpWorkspace *ws, int32_t line),
                       const Keyed *a, int64_t n, int64_t from, uint32_t key,
                       Keyed *run, int64_t count)
{
    for (int64_t t = from; t < n && a[t].key == key; ++t)
    {
        const int32_t l = a[t].line;
        if (!x->indexed[l] || x->hash[l] != key || x->grouped[l] == x->run) continue;
        if (!eligible(ws, l))
        {
            x->indexed[l] = 0;
            continue;
        }
        x->grouped[l] = x->run;
        run[count++] = (Keyed) {(uint32_t) l, l};
    }
    return count;
}

/* Groups one run of lines that share a hash (`size` lines of `run`, keyed by line
 * and sorted into increasing order unless `ordered` already), appending the groups
 * to `groups`, whose start holds groups->count + 1 offsets. */
static SpStatus group(Index *x, const Grouping *g, Keyed *run, int64_t size,
                      bool ordered, SpParallelGroups *groups,
                      int64_t *member_capacity, int64_t *group_capacity)
{
    if (size < 2) return SP_OK;
    if (!ordered) sort_by_key(run, x->scratch + x->lines, size);
    const int64_t members = groups->start[groups->count] + size;
    if (members > *member_capacity)
    {
        int64_t capacity = *member_capacity > 0 ? 2 * *member_capacity : 64;
        while (capacity < members) capacity *= 2;
        int32_t *member =
            realloc(groups->member, (size_t) capacity * sizeof(int32_t));
        if (!member) return SP_NO_MEMORY;
        groups->member = member;
        double *pivot = realloc(groups->pivot, (size_t) capacity * sizeof(double));
        if (!pivot) return SP_NO_MEMORY;
        groups->pivot = pivot;
        *member_capacity = capacity;
    }
    if (groups->count + size / 2 + 2 > *group_capacity)
    {
        const int64_t capacity = 2 * *group_capacity + size / 2 + 2;
        int64_t *start = realloc(groups->start, (size_t) capacity * sizeof(int64_t));
        if (!start) return SP_NO_MEMORY;
        groups->start = start;
        *group_capacity = capacity;
    }
    memset(x->taken, 0, (size_t) size);
    group_run(g, run, size, x->taken, groups);
    return SP_OK;
}

/* Groups every run of hashes of the index. The runs are taken in the order of their
 * first lines, not of their hashes, so that the lines, and the rows they read, come
 * nearly in order rather than at random. The groups are the same, each found from
 * its run alone, and they come in the order of their leaders, but for the later
 * groups of a run that splits, which by_leader then sorts in. The runs, at most half
 * the lines, are listed in the second half of the scratch and sorted through its
 * first half, which then holds each run's lines in turn. */
static SpStatus group_all(Index *x, const SpWorkspace *ws,
                          bool (*eligible)(const SpWorkspace *ws, int32_t line),
                          const Grouping *g, SpParallelGroups *groups,
                          int64_t *member_capacity, int64_t *group_capacity)
{
    Keyed *run = x->scratch, *order = x->scratch + x->lines;
    int64_t runs = 0;
    for (int64_t b = 0, e; b < x->n_sorted; b = e)
    {
        for (e = b + 1; e < x->n_sorted && x->sorted[e].key == x->sorted[b].key;)
            ++e;
        if (e - b < 2) continue;
        order[runs].key = (uint32_t) x->sorted[b].line; /* its first line */
        order[runs++].line = (int32_t) b;
    }
    sort_by_key(order, run, runs);
    SpStatus status = SP_OK;
    for (int64_t k = 0; k < runs && status == SP_OK; ++k)
    {
        const int64_t b = order[k].line;
        const int64_t size = collect(x, ws, eligible, x->sorted, x->n_sorted, b,
                                     x->sorted[b].key, run, 0);
        status =
            group(x, g, run, size, true, groups, member_capacity, group_capacity);
    }
    return status;
}

SpStatus sp_parallel_find(const SpWorkspace *ws, const SpMatrix *M,
                          const double *extra, const int32_t *candidates,
                          int64_t count,
                          bool (*eligible)(const SpWorkspace *ws, int32_t line),
                          SpRuleState **state, SpParallelGroups *groups)
{
    memset(groups, 0, sizeof(*groups));
    /* Without an eligible candidate no group holds one. Without an index, the run
     * makes none: the next makes it as a first run does, from every eligible line,
     * and finds what this one's would have, as the index holds what the lines say
     * at every run (on the first run of a problem whose columns are coordinates of
     * cones, it would cost a pass over every column). */
    bool eligible_candidate = state && *state;
    for (int64_t k = 0; k < count && !eligible_candidate; ++k)
        eligible_candidate = candidates[k] < M->rows && eligible(ws, candidates[k]);
    if (!eligible_candidate) return SP_OK;
    Index *x = index_of(state, M);
    if (!x) return SP_NO_MEMORY;
    if (++x->run == 0) /* the stamps wrap: clear them */
    {
        memset(x->marked, 0, (size_t) x->lines * sizeof(uint32_t));
        memset(x->grouped, 0, (size_t) x->lines * sizeof(uint32_t));
        x->run = 1;
    }
    if (!x->built)
    {
        if (!ws->pool || !hash_on(ws, M, extra, eligible, x))
            for (int32_t i = 0; i < M->rows; ++i)
                if ((x->indexed[i] = eligible(ws, i)) != 0)
                    x->hash[i] =
                        line_hash(M, i, extra ? extra[i] : 0.0, &x->pivot[i]);
        x->n_sorted = x->n_delta = 0;
    }
    else
    {
        Hashed *hashed = rehash_on(ws, M, extra, eligible, candidates, count);
        for (int64_t k = 0; k < count; ++k)
        {
            const int32_t i = candidates[k];
            if (i >= M->rows || x->marked[i] == x->run) continue;
            x->marked[i] = x->run; /* rehashed once */
            if (hashed)
            {
                if ((x->indexed[i] = hashed[k].eligible) != 0)
                {
                    x->hash[i] = hashed[k].hash;
                    x->pivot[i] = hashed[k].pivot;
                }
            }
            else if ((x->indexed[i] = eligible(ws, i)) != 0)
                x->hash[i] = line_hash(M, i, extra ? extra[i] : 0.0, &x->pivot[i]);
            if (x->indexed[i]) x->delta[x->n_delta++] = (Keyed) {x->hash[i], i};
        }
        free(hashed);
    }
    if (++x->run == 0) /* a new stamp for the marks of this run's candidates */
    {
        memset(x->marked, 0, (size_t) x->lines * sizeof(uint32_t));
        memset(x->grouped, 0, (size_t) x->lines * sizeof(uint32_t));
        x->run = 1;
    }
    int64_t marked = 0;
    for (int64_t k = 0; k < count; ++k)
    {
        const int32_t i = candidates[k];
        if (i < M->rows && x->indexed[i] && x->marked[i] != x->run)
        {
            x->marked[i] = x->run;
            ++marked;
        }
    }
    /* Many candidates: every run of hashes in order, as a full pass does. */
    const bool full = 16 * marked > x->n_sorted + x->n_delta;
    if (!x->built || full || x->n_delta > x->n_sorted / 8)
        rebuild(x, M, ws->pool);
    else
        sort_by_key(x->delta, x->scratch, x->n_delta);
    x->built = true;
    SpStatus status = SP_OK;
    int64_t member_capacity = 0, group_capacity = 1;
    groups->start = calloc(1, sizeof(int64_t));
    if (!groups->start) status = SP_NO_MEMORY;
    const Grouping g = {M,      extra,   NULL,     x->marked,
                        x->run, &ws->nm, x->pivot, x->map};
    Keyed *run = x->scratch; /* a run of hashes, keyed by line */
    if (status == SP_OK && marked > 0 && full)
        status = group_all(x, ws, eligible, &g, groups, &member_capacity,
                           &group_capacity);
    else
        for (int64_t k = 0; k < count && status == SP_OK; ++k)
        {
            const int32_t i = candidates[k];
            if (i >= M->rows || x->marked[i] != x->run || x->grouped[i] == x->run)
                continue;
            const uint32_t key = x->hash[i];
            int64_t size =
                collect(x, ws, eligible, x->sorted, x->n_sorted,
                        lower_bound(x->sorted, x->n_sorted, key), key, run, 0);
            size = collect(x, ws, eligible, x->delta, x->n_delta,
                           lower_bound(x->delta, x->n_delta, key), key, run, size);
            status = group(x, &g, run, size, false, groups, &member_capacity,
                           &group_capacity);
        }
    /* in increasing order of their leaders, as a full pass mostly finds them */
    bool ordered_already = true;
    for (int64_t k = 1; status == SP_OK && k < groups->count && ordered_already; ++k)
        ordered_already =
            groups->member[groups->start[k - 1]] < groups->member[groups->start[k]];
    if (status == SP_OK && !ordered_already)
    {
        SpParallelGroups ordered = {0};
        Keyed *order = malloc((size_t) groups->count * sizeof(Keyed));
        Keyed *scratch = malloc((size_t) groups->count * sizeof(Keyed));
        status = order && scratch ? by_leader(groups, order, scratch, &ordered)
                                  : SP_NO_MEMORY;
        free(order);
        free(scratch);
        sp_parallel_groups_free(groups);
        *groups = ordered;
    }
    if (status != SP_OK)
    {
        sp_parallel_groups_free(groups);
        if (state && *state)
        {
            (*state)->release(*state);
            *state = NULL;
        }
        return status;
    }
    if (groups->count == 0) sp_parallel_groups_free(groups);
    if (!state) release_index(&x->base);
    return SP_OK;
}

/* ---- The rule ----------------------------------------------------------- */

static bool enabled(const SpOptions *o)
{
    return o->rule_parallel_rows != 0.0;
}

static bool row_eligible(const SpWorkspace *ws, int32_t i)
{
    return sp_ws_row_live(ws, i) && sp_ws_row_len(ws, i) > 0;
}

/* The sides of r once the plans proposed so far commit. */
typedef struct
{
    double lo, hi;
} Sides;

/* Proposes side `side` of row r from row p when `value` tightens the sides r has
 * by then; mirrors sp_side, so that a side that crosses the other one within
 * tolerance, or coincides with it up to rounding, makes r an equality. Returns false
 * when the step proves infeasibility. */
static bool tighten(SpPlans *plans, const SpNumerics *nm, int32_t r, int32_t p,
                    double ratio, SpSide side, double value, Sides *sides)
{
    if (!sp_finite(value)) return true;
    double *current = side == SP_UPPER ? &sides->hi : &sides->lo;
    const double other = side == SP_UPPER ? sides->lo : sides->hi;
    if (side == SP_UPPER ? !(value < *current) : !(value > *current)) return true;
    const bool crosses =
        side == SP_UPPER ? sp_lt(value, other, nm) : sp_gt(value, other, nm);
    const bool closes =
        side == SP_UPPER ? sp_closed(other, value, nm) : sp_closed(value, other, nm);
    const double result = !crosses && closes ? other : value;
    if (!crosses && result == *current) return true; /* already an equality */
    sp_plan_side(plans, r, side, value, p, ratio);
    *current = result;
    return !crosses;
}

/* The row of a group that stays, by its place in the group: the first equality,
 * else the first row. */
static int64_t kept_row(const SpWorkspace *ws, const int32_t *rows, int64_t size)
{
    for (int64_t k = 0; k < size; ++k)
        if (ws->row_tag[rows[k]] & SP_ROW_EQ) return k;
    return 0;
}

/* Row r of the group stays and every other row p goes, its sides lent to r where
 * they are tighter. The plan carries the ratios of the rows' pivots, as the
 * grouping read them: r = ratio * p for the sides, p = weight * r for the drop. The
 * grouping compared every member with the leader exactly as sp_drop_row compares p
 * with r, with this weight, so that the drop's check repeats that comparison when
 * r leads the group; the primitives check every step themselves, and the rule does
 * not read the rows again. A step whose check fails (r an equality other than the
 * leader, or a side whose check, the comparison the other way round, fails at the
 * boundary of the tolerance) ends its plan, and p stays. */
static void propose(const SpContext *ctx, const int32_t *rows, const double *pivots,
                    int64_t size)
{
    const SpWorkspace *ws = ctx->ws;
    const int64_t kept = kept_row(ws, rows, size);
    const int32_t r = rows[kept];
    const double pivot = pivots[kept];
    Sides sides = {ws->row_lo[r], ws->row_hi[r]};
    for (int64_t k = 0; k < size; ++k)
    {
        const int32_t p = rows[k];
        if (p == r) continue;
        const double ratio = pivot / pivots[k], weight = pivots[k] / pivot;
        /* The sides of p in the scale of r, as sp_side computes them. */
        const double hi = ratio * (ratio > 0.0 ? ws->row_hi[p] : ws->row_lo[p]);
        const double lo = ratio * (ratio > 0.0 ? ws->row_lo[p] : ws->row_hi[p]);
        sp_plan_begin(ctx->plans);
        const bool feasible =
            tighten(ctx->plans, &ws->nm, r, p, ratio, SP_UPPER, hi, &sides) &&
            tighten(ctx->plans, &ws->nm, r, p, ratio, SP_LOWER, lo, &sides);
        const SpCombination proof = {1, &r, &weight};
        sp_plan_drop_row(ctx->plans, p, SP_DROP_PARALLEL, &proof);
        sp_plan_end(ctx->plans);
        if (!feasible) return; /* the presolve ends at that step */
    }
}

static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    SpParallelGroups groups;
    if (sp_parallel_find(ws, &ws->A, NULL, ctx->rows, ctx->n_rows, row_eligible,
                         ctx->state, &groups) != SP_OK)
    {
        ctx->plans->failed = true;
        return;
    }
    for (int64_t g = 0; g < groups.count; ++g)
        propose(ctx, groups.member + groups.start[g], groups.pivot + groups.start[g],
                groups.start[g + 1] - groups.start[g]);
    sp_parallel_groups_free(&groups);
}

const SpRule sp_rule_parallel_rows = {"parallel_rows", SP_MEDIUM,
                                      SP_CHANGE(SP_ROW_COEFS), enabled, find};
