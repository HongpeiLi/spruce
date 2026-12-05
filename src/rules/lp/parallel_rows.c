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
 * Finding the groups (design §12.2: hash, sort, verify). Each row is scaled so that
 * its largest coefficient is +1 or -1, with the sign of its first coefficient;
 * multiples of a row then have the same scaled coefficients up to rounding. The
 * length, the columns and the scaled coefficients rounded to multiples of 2^-20 are
 * hashed into 64 bits; rows are sorted by hash with a radix sort, and rows with
 * equal hashes are compared exactly with pf_proportional. Rounding can split a
 * group across hashes only when a scaled coefficient lies within rounding error of
 * a boundary (k + 1/2) 2^-20: a missed reduction, never a wrong one.
 *
 * Candidates are the rows whose coefficients changed. A multiple of a candidate
 * lies in the sparsest column of the candidate, so only the candidates and the rows
 * of the same length in those columns are hashed: a round costs the entries of the
 * rows it hashes (all rows on the first run), their sort, and a pass over one
 * marker byte per row. The same machinery finds parallel columns through A'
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

static uint64_t hash_step(uint64_t h, uint64_t v)
{
    h = (h ^ v) * 0x9e3779b97f4a7c15ull;
    return h ^ (h >> 32);
}

static uint64_t hash_final(uint64_t h)
{
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}

/* A scaled coefficient rounded to a multiple of 2^-20. Scaled matrix entries lie in
 * [-1, 1]; an extra coefficient may be larger and is clamped first, so that the
 * conversion is defined. */
static uint64_t rounded(double x)
{
    const double limit = 0x1p40;
    const double q = floor(fmin(fmax(x, -limit), limit) * 0x1p20 + 0.5);
    return (uint64_t) (int64_t) q;
}

/* The hash of a nonempty line; multiples of a line hash alike up to rounding. */
static uint64_t line_hash(const PfMatrix *M, int32_t i, double extra)
{
    const int64_t len = pf_matrix_len(M, i);
    const int32_t *idx = pf_matrix_cols(M, i);
    const double *val = pf_matrix_vals(M, i);
    double largest = 0.0;
    for (int64_t k = 0; k < len; ++k) largest = fmax(largest, fabs(val[k]));
    const double scale = (val[0] > 0.0 ? 1.0 : -1.0) / largest;
    uint64_t h = hash_step(0x2545f4914f6cdd1dull, (uint64_t) len);
    for (int64_t k = 0; k < len; ++k)
    {
        h = hash_step(h, (uint64_t) idx[k]);
        h = hash_step(h, rounded(val[k] * scale));
    }
    return hash_final(hash_step(h, rounded(extra * scale)));
}

/* ---- Sorting ------------------------------------------------------------ */

typedef struct
{
    uint64_t key;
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
    for (int shift = 0; shift < 64; shift += 8)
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

PfStatus pf_parallel_lines(const PfWorkspace *ws, const PfMatrix *M,
                           const PfMatrix *MT, const int32_t *candidates,
                           int64_t count,
                           bool (*eligible)(const PfWorkspace *ws, int32_t line),
                           uint8_t *mark, PfIntVec *lines)
{
    for (int64_t k = 0; k < count; ++k)
        if (eligible(ws, candidates[k])) mark[candidates[k]] = PF_PARALLEL_CANDIDATE;
    for (int64_t k = 0; k < count; ++k)
    {
        const int32_t i = candidates[k];
        if (mark[i] != PF_PARALLEL_CANDIDATE) continue;
        const int64_t len = pf_matrix_len(M, i);
        const int32_t *crossing = pf_matrix_cols(M, i);
        int32_t sparsest = crossing[0];
        for (int64_t c = 1; c < len; ++c)
            if (pf_matrix_len(MT, crossing[c]) < pf_matrix_len(MT, sparsest))
                sparsest = crossing[c];
        const int32_t *others = pf_matrix_cols(MT, sparsest);
        for (int64_t c = 0; c < pf_matrix_len(MT, sparsest); ++c)
        {
            const int32_t t = others[c];
            if (!mark[t] && pf_matrix_len(M, t) == len && eligible(ws, t))
                mark[t] = PF_PARALLEL_PARTNER;
        }
    }
    for (int32_t i = 0; i < M->rows; ++i)
        if (mark[i] && pf_int_push(lines, i) != PF_OK) return PF_NO_MEMORY;
    return PF_OK;
}

void pf_parallel_groups_free(PfParallelGroups *groups)
{
    free(groups->member);
    free(groups->start);
    memset(groups, 0, sizeof(*groups));
}

/* Splits a run of lines with equal hashes into groups: each line not yet grouped
 * leads a group of the later lines that are multiples of it. A run normally holds a
 * single group; distinct groups share a hash only by collision or near-parallelism.
 */
static void group_run(const PfMatrix *M, const double *extra, const Keyed *run,
                      int64_t size, uint8_t *taken, const PfNumerics *nm,
                      PfParallelGroups *out)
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
        if (end - first >= 2)
            out->start[++out->count] = end;
        else
            end = first;
    }
}

PfStatus pf_parallel_groups(const PfMatrix *M, const double *extra,
                            const int32_t *lines, int64_t count,
                            const PfNumerics *nm, PfParallelGroups *out)
{
    memset(out, 0, sizeof(*out));
    if (count < 2) return PF_OK;
    Keyed *keyed = malloc((size_t) count * sizeof(Keyed));
    Keyed *scratch = malloc((size_t) count * sizeof(Keyed));
    uint8_t *taken = calloc((size_t) count, 1);
    out->member = malloc((size_t) count * sizeof(int32_t));
    out->start = malloc((size_t) (count / 2 + 2) * sizeof(int64_t));
    PfStatus status = PF_NO_MEMORY;
    if (!keyed || !scratch || !taken || !out->member || !out->start) goto done;
    for (int64_t t = 0; t < count; ++t)
    {
        const int32_t i = lines[t];
        keyed[t] = (Keyed) {line_hash(M, i, extra ? extra[i] : 0.0), i};
    }
    sort_by_key(keyed, scratch, count); /* stable: lines stay in order in a run */
    out->start[0] = 0;
    for (int64_t b = 0, e; b < count; b = e)
    {
        for (e = b + 1; e < count && keyed[e].key == keyed[b].key;) ++e;
        if (e - b >= 2) group_run(M, extra, keyed + b, e - b, taken + b, nm, out);
    }
    status = PF_OK;
done:
    free(keyed);
    free(scratch);
    free(taken);
    if (status != PF_OK) pf_parallel_groups_free(out);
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

static bool has_candidate(const uint8_t *mark, const int32_t *members, int64_t size)
{
    for (int64_t k = 0; k < size; ++k)
        if (mark[members[k]] == PF_PARALLEL_CANDIDATE) return true;
    return false;
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    uint8_t *mark = calloc((size_t) (ws->m > 0 ? ws->m : 1), 1);
    PfIntVec rows = {0};
    PfParallelGroups groups = {0};
    PfStatus status = mark ? PF_OK : PF_NO_MEMORY;
    if (status == PF_OK)
        status = pf_parallel_lines(ws, &ws->A, &ws->AT, ctx->rows, ctx->n_rows,
                                   row_eligible, mark, &rows);
    if (status == PF_OK)
        status = pf_parallel_groups(&ws->A, NULL, rows.data, rows.count, &ws->nm,
                                    &groups);
    /* Groups without a candidate were seen, unchanged, on an earlier run. */
    for (int64_t g = 0; status == PF_OK && g < groups.count; ++g)
    {
        const int32_t *members = groups.member + groups.start[g];
        const int64_t size = groups.start[g + 1] - groups.start[g];
        if (has_candidate(mark, members, size)) propose(ctx, members, size);
    }
    if (status != PF_OK) ctx->plans->failed = true;
    pf_parallel_groups_free(&groups);
    pf_int_free(&rows);
    free(mark);
}

const PfRule pf_rule_parallel_rows = {"parallel_rows", PF_MEDIUM,
                                      PF_CHANGE(PF_ROW_COEFS), enabled, find};
