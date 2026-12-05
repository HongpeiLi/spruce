/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Parallel rows (PSLP's parallel-row explorer). Of a group of rows that are
 * multiples of each other one row r stays, an equality if the group has one. Every
 * other row p, with r = ratio * p, lends r its sides where they are tighter, and
 * goes:
 *
 *     side(r, upper, ratio * hi_p, p, ratio)    (ratio * lo_p when ratio < 0)
 *     side(r, lower, ratio * lo_p, p, ratio)    (ratio * hi_p when ratio < 0)
 *     drop_row(p, PARALLEL, r, 1 / ratio)
 *
 * A side that crosses the other side of r proves infeasibility, and so do parallel
 * equalities with different right-hand sides: `side` returns PF_INFEASIBLE.
 *
 * Finding the groups (design §12.2: hash, sort, verify, as PSLP does). Every row is
 * hashed. Scaled so that its first coefficient is 1, each entry contributes a mix
 * of its column and its scaled coefficient rounded to 20 bits of mantissa, and the
 * hash is the sum of the contributions: multiples of a row hash alike. Rows are
 * sorted by hash with a radix sort, and rows with equal hashes are compared exactly
 * with pf_proportional. Rounding can split a group across hashes only when a scaled
 * coefficient lies within rounding error of a rounding boundary: a missed
 * reduction, never a wrong one.
 *
 * Candidates are the rows whose coefficients changed. A group without one was
 * there, unchanged, on an earlier run, so only groups with a candidate are
 * proposed, in the order of their first rows, which does not depend on the hash; a
 * run without candidates hashes nothing. A run costs O(nnz), as a MEDIUM rule may
 * (docs/authoring.md). The same machinery finds parallel columns through A'
 * (parallel.h). */

#include "parallel.h"
#include "schedule/rule.h"

#include <string.h>

/* ---- Comparing lines ---------------------------------------------------- */

bool pf_parallel_multiple(const PfMatrix *M, int32_t i, int32_t p, double ratio,
                          const PfNumerics *nm)
{
    const int64_t len = pf_matrix_len(M, i);
    if (len != pf_matrix_len(M, p) || ratio == 0.0 || !pf_finite(ratio))
        return false;
    const int32_t *ci = pf_matrix_cols(M, i), *cp = pf_matrix_cols(M, p);
    const double *vi = pf_matrix_vals(M, i), *vp = pf_matrix_vals(M, p);
    for (int64_t k = 0; k < len; ++k)
        if (ci[k] != cp[k] || !pf_proportional(vi[k], ratio, vp[k], nm))
            return false;
    return true;
}

/* Line q of M (and its extra coefficient) is a multiple of line `leader`. */
static bool multiple_of(const PfMatrix *M, const double *extra, int32_t q,
                        int32_t leader, const PfNumerics *nm)
{
    const double ratio = pf_matrix_vals(M, q)[0] / pf_matrix_vals(M, leader)[0];
    return pf_parallel_multiple(M, q, leader, ratio, nm) &&
           (!extra || pf_proportional(extra[q], ratio, extra[leader], nm));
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

/* The hash of a nonempty line scaled so that its first coefficient is 1. The first
 * entry carries the scaled extra coefficient instead of that 1. The sum does not
 * depend on the order of the entries and can be computed in parallel. */
static uint32_t line_hash(const PfMatrix *M, int32_t i, double extra)
{
    const int64_t len = pf_matrix_len(M, i);
    const int32_t *idx = pf_matrix_cols(M, i);
    const double *val = pf_matrix_vals(M, i);
    const double scale = 1.0 / val[0];
    uint64_t h = entry_hash(idx[0], extra * scale);
    for (int64_t k = 1; k < len; ++k) h += entry_hash(idx[k], val[k] * scale);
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

void pf_parallel_groups_free(PfParallelGroups *groups)
{
    free(groups->member);
    free(groups->start);
    memset(groups, 0, sizeof(*groups));
}

/* Whether a group holds a marked line; every group does without marks. */
static bool holds_marked(const uint8_t *marked, const int32_t *member, int64_t size)
{
    if (!marked) return true;
    for (int64_t k = 0; k < size; ++k)
        if (marked[member[k]]) return true;
    return false;
}

/* Splits a run of lines with equal hashes into groups: each line not yet grouped
 * leads a group of the later lines that are multiples of it. A run normally holds a
 * single group; distinct groups share a hash only by collision or near-parallelism.
 * A group without a marked line still takes its members, as it does without marks,
 * and is then dropped. */
static void group_run(const PfMatrix *M, const double *extra, const uint8_t *marked,
                      const Keyed *run, int64_t size, uint8_t *taken,
                      const PfNumerics *nm, PfParallelGroups *out)
{
    int64_t end = out->start[out->count];
    for (int64_t t = 0; t + 1 < size; ++t)
    {
        if (taken[t]) continue;
        const int64_t first = end;
        out->member[end++] = run[t].line;
        for (int64_t u = t + 1; u < size; ++u)
            if (!taken[u] && multiple_of(M, extra, run[u].line, run[t].line, nm))
            {
                taken[u] = 1;
                out->member[end++] = run[u].line;
            }
        if (end - first >= 2 &&
            holds_marked(marked, out->member + first, end - first))
            out->start[++out->count] = end;
        else
            end = first;
    }
}

/* Copies groups into `out` in increasing order of their leaders. `order` and
 * `scratch` hold from->count entries. */
static PfStatus by_leader(const PfParallelGroups *from, Keyed *order, Keyed *scratch,
                          PfParallelGroups *out)
{
    const int64_t count = from->count, members = from->start[count];
    out->member = malloc((size_t) (members > 0 ? members : 1) * sizeof(int32_t));
    out->start = malloc((size_t) (count + 1) * sizeof(int64_t));
    if (!out->member || !out->start) return PF_NO_MEMORY;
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
        out->start[k + 1] = out->start[k] + size;
    }
    out->count = count;
    return PF_OK;
}

PfStatus pf_parallel_groups(const PfMatrix *M, const double *extra,
                            const int32_t *lines, int64_t count,
                            const uint8_t *marked, const PfNumerics *nm,
                            PfParallelGroups *out)
{
    memset(out, 0, sizeof(*out));
    if (count < 2) return PF_OK;
    PfParallelGroups found = {0}; /* in the order of their hashes */
    Keyed *keyed = malloc((size_t) count * sizeof(Keyed));
    Keyed *scratch = malloc((size_t) count * sizeof(Keyed));
    uint8_t *taken = calloc((size_t) count, 1);
    found.member = malloc((size_t) count * sizeof(int32_t));
    found.start = malloc((size_t) (count / 2 + 2) * sizeof(int64_t));
    PfStatus status = PF_NO_MEMORY;
    if (keyed && scratch && taken && found.member && found.start)
    {
        for (int64_t t = 0; t < count; ++t)
        {
            const int32_t i = lines[t];
            keyed[t] = (Keyed) {line_hash(M, i, extra ? extra[i] : 0.0), i};
        }
        /* Stable: the lines of a run stay in increasing order. */
        sort_by_key(keyed, scratch, count);
        found.start[0] = 0;
        for (int64_t b = 0, e; b < count; b = e)
        {
            for (e = b + 1; e < count && keyed[e].key == keyed[b].key;) ++e;
            if (e - b >= 2)
                group_run(M, extra, marked, keyed + b, e - b, taken + b, nm, &found);
        }
        status = by_leader(&found, keyed, scratch, out);
    }
    free(keyed);
    free(scratch);
    free(taken);
    pf_parallel_groups_free(&found);
    if (status != PF_OK) pf_parallel_groups_free(out);
    return status;
}

PfStatus pf_parallel_find(const PfWorkspace *ws, const PfMatrix *M,
                          const double *extra, const int32_t *candidates,
                          int64_t count,
                          bool (*eligible)(const PfWorkspace *ws, int32_t line),
                          PfParallelGroups *groups)
{
    memset(groups, 0, sizeof(*groups));
    const size_t rows = (size_t) (M->rows > 0 ? M->rows : 1);
    uint8_t *marked = calloc(rows, 1);
    if (!marked) return PF_NO_MEMORY;
    bool any = false;
    for (int64_t k = 0; k < count; ++k)
        if (eligible(ws, candidates[k]))
        {
            marked[candidates[k]] = 1;
            any = true;
        }
    int32_t *lines = any ? malloc(rows * sizeof(int32_t)) : NULL;
    PfStatus status = any && !lines ? PF_NO_MEMORY : PF_OK;
    if (lines)
    {
        int64_t n = 0;
        for (int32_t i = 0; i < M->rows; ++i)
            if (eligible(ws, i)) lines[n++] = i;
        status = pf_parallel_groups(M, extra, lines, n, marked, &ws->nm, groups);
    }
    free(marked);
    free(lines);
    return status;
}

/* ---- The rule ----------------------------------------------------------- */

static bool enabled(const PfOptions *o)
{
    return o->rule_parallel_rows != 0.0;
}

static bool row_eligible(const PfWorkspace *ws, int32_t i)
{
    return pf_ws_row_live(ws, i) && pf_ws_row_len(ws, i) > 0;
}

/* The sides of r once the plans proposed so far commit. */
typedef struct
{
    double lo, hi;
} Sides;

/* Proposes side `side` of row r from row p when `value` tightens the sides r has
 * by then; mirrors the snapping of pf_side, so that a side within tolerance of the
 * other one makes r an equality. Returns false when the step proves infeasibility.
 */
static bool tighten(PfPlans *plans, const PfNumerics *nm, int32_t r, int32_t p,
                    double ratio, PfSide side, double value, Sides *sides)
{
    if (!pf_finite(value)) return true;
    double *current = side == PF_UPPER ? &sides->hi : &sides->lo;
    const double other = side == PF_UPPER ? sides->lo : sides->hi;
    if (side == PF_UPPER ? !(value < *current) : !(value > *current)) return true;
    const bool crosses =
        side == PF_UPPER ? pf_lt(value, other, nm) : pf_gt(value, other, nm);
    const double result = !crosses && pf_eq(value, other, nm) ? other : value;
    if (!crosses && result == *current) return true; /* already an equality */
    pf_plan_side(plans, r, side, value, p, ratio);
    *current = result;
    return !crosses;
}

/* The row of a group that stays: the first equality, else the first row. */
static int32_t kept_row(const PfWorkspace *ws, const int32_t *rows, int64_t size)
{
    for (int64_t k = 0; k < size; ++k)
        if (ws->row_tag[rows[k]] & PF_ROW_EQ) return rows[k];
    return rows[0];
}

static void propose(const PfContext *ctx, const int32_t *rows, int64_t size)
{
    const PfWorkspace *ws = ctx->ws;
    const int32_t r = kept_row(ws, rows, size);
    Sides sides = {ws->row_lo[r], ws->row_hi[r]};
    for (int64_t k = 0; k < size; ++k)
    {
        const int32_t p = rows[k];
        if (p == r) continue;
        /* The ratios the primitives receive, checked as they check them. */
        const double ratio =
            pf_matrix_vals(&ws->A, r)[0] / pf_matrix_vals(&ws->A, p)[0];
        const double back = 1.0 / ratio;
        if (!pf_parallel_multiple(&ws->A, r, p, ratio, &ws->nm) ||
            !pf_parallel_multiple(&ws->A, p, r, back, &ws->nm))
            continue;
        /* The sides of p in the scale of r, as pf_side computes them. */
        const double hi = ratio * (ratio > 0.0 ? ws->row_hi[p] : ws->row_lo[p]);
        const double lo = ratio * (ratio > 0.0 ? ws->row_lo[p] : ws->row_hi[p]);
        pf_plan_begin(ctx->plans);
        const bool feasible =
            tighten(ctx->plans, &ws->nm, r, p, ratio, PF_UPPER, hi, &sides) &&
            tighten(ctx->plans, &ws->nm, r, p, ratio, PF_LOWER, lo, &sides);
        pf_plan_drop_row(ctx->plans, p, PF_DROP_PARALLEL, r, back);
        pf_plan_end(ctx->plans);
        if (!feasible) return; /* the presolve ends at that step */
    }
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    PfParallelGroups groups;
    if (pf_parallel_find(ws, &ws->A, NULL, ctx->rows, ctx->n_rows, row_eligible,
                         &groups) != PF_OK)
        ctx->plans->failed = true;
    for (int64_t g = 0; g < groups.count; ++g)
        propose(ctx, groups.member + groups.start[g],
                groups.start[g + 1] - groups.start[g]);
    pf_parallel_groups_free(&groups);
}

const PfRule pf_rule_parallel_rows = {"parallel_rows", PF_MEDIUM,
                                      PF_CHANGE(PF_ROW_COEFS), enabled, find};
