/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Elimination (design §8, EXHAUSTIVE): proposes pf_eliminate(j, i, 0) for the
 * pairs of an equality row i and a substitutable column x_j of it that the row
 * removes entirely: x_j is implied free (pf_implied_free), each finite bound
 * implied by one of its rows, so that no bound row is left. The pivot passes the
 * shared test of pf_substitution_pivot against the row (size, growth, the Hessian)
 * and reaches nm.pivot of the largest entry of column j. The primitive checks all
 * of it again at commit, with the exact fill.
 *
 * Candidates. A pair depends on row i (its sides and entries), on the rows of x_j
 * (their entries, and the activities by which they imply its bounds) and on the
 * terms of x_j in Q and R. The rule takes the columns that changed and the columns
 * of the rows that changed, in increasing order, and screens each with its
 * equality rows: one pass over the column for its largest entry and its implied
 * bounds, and one over each of its rows, once per run, for the row's largest entry
 * and the sum of its magnitudes. A change in any row of x_j therefore makes its
 * pairs candidates again. Rows of two entries and columns of one belong to the
 * doubleton and singleton rules (FAST), which try them first, and are left out.
 * A column keeps its best PF_ELIMINATION_TRIES pairs.
 *
 * Order. Markowitz: (|row i| - 1)(|col j| - 1) + (|row i| - 1) |Q_j|, then the
 * column outside Q and R, then the larger pivot relative to its row (order_key);
 * then the lower column, and the order of the rows within it. A stable radix sort
 * of the keys gives it in a few passes over the pairs.
 *
 * Selection. In that order, a row or a column is tried at most PF_ELIMINATION_TRIES
 * times per run and is the pivot of one plan at most. A pair is counted first:
 * its fill in A exactly as the primitive counts it, cancellations included, which
 * structured rows have often, less the entries of Q_j, and whether it writes an
 * entry below nm.tiny times the largest of its row; the update of Q is left to the
 * primitive. A pair that fails is passed over, and its row and column stay free for
 * their next pairs. The footprint of a plan, the lines its commit writes, is the
 * rows of x_j (in A), the columns of row i and of Q_j (their lines of A' and Q,
 * costs and locks) and the rows of R that hold x_j. A plan's batch is one more than
 * the latest batch of any line of its footprint (level scheduling): the plans of a
 * batch have disjoint footprints, and of two plans that share a line, the earlier
 * in Markowitz order commits first. Plans go out batch by batch and commit in that
 * order; one that an earlier batch made stale rejects itself in the primitive
 * (design §12.6).
 *
 * Work. Counting a pair reads row i and the rows of x_j. Committing it costs about
 * |row i| + |row r| for each other row r of x_j, and, in Q, (|row i| - 1)(|row i|
 * - 1 + |Q_j|). A run spends up to elimination_work times nnz(A) + nnz(Q) on both;
 * the pairs beyond wait until they change again. */

#include "schedule/rule.h"

#include <stdlib.h>
#include <string.h>

static int32_t later(int32_t a, int32_t b)
{
    return a > b ? a : b;
}

static bool enabled(const PfOptions *o)
{
    return o->rule_elimination != 0.0;
}

/* A candidate pair. `key` orders the pairs (order_key); pairs are made column by
 * column in increasing order, so that a stable sort by key breaks the remaining
 * ties by column, then by the rank of the row within its column. */
typedef struct
{
    uint64_t key;
    double pivot; /* a_ij */
    int32_t row, col;
} Pair;

typedef struct
{
    int64_t order;
    int32_t row, col, batch;
} Choice;

/* Pairs tried per row and per column in one run. */
#define PF_ELIMINATION_TRIES 2

enum
{
    SEEN = 1, /* a candidate column, or a row read, in this run */
    USED = 2, /* a row or column that is the pivot of a plan */
    TRY = 4   /* bits 2 and up count the pairs of a line tried */
};

/* Counts a try of the line with this flag; false once it has had its tries. */
static bool try_line(uint8_t *flag)
{
    if (*flag / TRY >= PF_ELIMINATION_TRIES) return false;
    *flag = (uint8_t) (*flag + TRY);
    return true;
}

/* The scratch of one run. Rows cover ws->m; largest[i] and sum[i] hold once row i
 * has SEEN. Only the flags and the levels start cleared: a run touches the rest
 * only where it reads. */
typedef struct
{
    const PfWorkspace *ws;
    uint8_t *row_flag, *col_flag;
    double *largest, *sum; /* per row: its largest |entry| and its sum of them */
    int32_t *row_level, *col_level, *factor_level; /* latest batch per line */
    int32_t *mark, stamp; /* per column: the stamp of the row last scattered */
    double *value;        /* per column: its entry in that row */
    Pair *pairs;
    int64_t n_pairs, pair_capacity;
    Choice *choices;
    int64_t n_choices;
} Scan;

static void close_scan(Scan *s)
{
    free(s->row_flag);
    free(s->col_flag);
    free(s->mark);
    free(s->value);
    free(s->largest);
    free(s->sum);
    free(s->row_level);
    free(s->col_level);
    free(s->factor_level);
    free(s->pairs);
    free(s->choices);
}

static bool open_scan(Scan *s, const PfWorkspace *ws)
{
    memset(s, 0, sizeof(*s));
    s->ws = ws;
    const size_t m = (size_t) (ws->m > 0 ? ws->m : 1);
    const size_t n = (size_t) (ws->n > 0 ? ws->n : 1);
    const size_t r = (size_t) (ws->R.rows > 0 ? ws->R.rows : 1);
    s->row_flag = calloc(m, 1);
    s->col_flag = calloc(n, 1);
    s->mark = calloc(n, sizeof(int32_t));
    s->value = malloc(n * sizeof(double));
    s->largest = malloc(m * sizeof(double));
    s->sum = malloc(m * sizeof(double));
    s->row_level = calloc(m, sizeof(int32_t));
    s->col_level = calloc(n, sizeof(int32_t));
    s->factor_level = calloc(r, sizeof(int32_t));
    return s->row_flag && s->col_flag && s->mark && s->value && s->largest &&
           s->sum && s->row_level && s->col_level && s->factor_level;
}

/* Reads row i once per run: its largest |entry| and the sum of them, in the order
 * pf_substitute's own pivot test sums them. */
static void read_row(Scan *s, int32_t i)
{
    if (s->row_flag[i] & SEEN) return;
    s->row_flag[i] |= SEEN;
    const double *vals = pf_matrix_vals(&s->ws->A, i);
    double largest = 0.0, sum = 0.0;
    for (int64_t k = 0; k < pf_ws_row_len(s->ws, i); ++k)
    {
        largest = pf_max(largest, fabs(vals[k]));
        sum += fabs(vals[k]);
    }
    s->largest[i] = largest;
    s->sum[i] = sum;
}

static bool push_pair(Scan *s, Pair pair)
{
    if (pf_grow((void **) &s->pairs, &s->pair_capacity, s->n_pairs + 1,
                sizeof(Pair)) != PF_OK)
        return false;
    s->pairs[s->n_pairs++] = pair;
    return true;
}

/* Whether pf_eliminate would accept x_j, implied free with coefficient a, and row
 * i, the fill aside: an equality of three entries or more whose pivot test x_j
 * passes, against the row and against `largest`, the largest entry of column j. */
static bool acceptable(Scan *s, int32_t i, int32_t j, double a, double largest)
{
    const PfWorkspace *ws = s->ws;
    if (!(ws->row_tag[i] & PF_ROW_EQ) || !pf_finite(ws->row_lo[i]) ||
        pf_ws_row_len(ws, i) < 3 || fabs(a) < ws->nm.pivot * largest)
        return false;
    read_row(s, i);
    return pf_substitution_pivot(ws, j, a, s->largest[i], s->sum[i] - fabs(a));
}

/* The order of the pairs as one key: the Markowitz count (|row i| - 1)(|col j| -
 * 1) + (|row i| - 1) |Q_j|, then columns outside Q and R, then the larger pivot
 * relative to its row, in 23 bits. Counts beyond 2^40 compare as equal. */
static uint64_t order_key(int64_t count, bool quadratic, double ratio)
{
    const uint64_t limit = ((uint64_t) 1 << 40) - 1,
                   steps = ((uint64_t) 1 << 23) - 1;
    const uint64_t capped = count < (int64_t) limit ? (uint64_t) count : limit;
    const uint64_t ratio_steps = (uint64_t) (pf_min(ratio, 1.0) * (double) steps);
    return capped << 24 | (uint64_t) quadratic << 23 | (steps - ratio_steps);
}

/* Screens column j with each of its rows and keeps its best PF_ELIMINATION_TRIES
 * pairs (no pair after them is tried, below); false when memory runs out. */
static bool screen(Scan *s, int32_t j)
{
    const PfWorkspace *ws = s->ws;
    const int64_t len = pf_ws_col_len(ws, j);
    if (!pf_ws_col_live(ws, j) || !pf_col_substitutable(ws->col_tag[j]) || len < 2)
        return true;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    double largest = 0.0;
    bool equality = false;
    for (int64_t p = 0; p < len; ++p)
    {
        largest = pf_max(largest, fabs(a[p]));
        equality = equality || ((ws->row_tag[rows[p]] & PF_ROW_EQ) &&
                                pf_ws_row_len(ws, rows[p]) >= 3);
    }
    if (!equality || !pf_implied_free(ws, j)) return true;
    const int64_t in_q = ws->Q.rows > 0 ? pf_matrix_len(&ws->Q, j) : 0;
    const bool quadratic = pf_col_quadratic(ws->col_tag[j]);
    Pair best[PF_ELIMINATION_TRIES];
    int kept = 0;
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t i = rows[p];
        if (!acceptable(s, i, j, a[p], largest)) continue;
        const int64_t others = pf_ws_row_len(ws, i) - 1;
        Pair pair = {order_key(others * (len - 1) + others * in_q, quadratic,
                               fabs(a[p]) / s->largest[i]),
                     a[p], i, j};
        for (int t = 0; t < kept; ++t) /* into the best, in order of key and row */
            if (pair.key < best[t].key ||
                (pair.key == best[t].key && i < best[t].row))
            {
                const Pair next = best[t];
                best[t] = pair;
                pair = next;
            }
        if (kept < PF_ELIMINATION_TRIES) best[kept++] = pair;
    }
    for (int t = 0; t < kept; ++t)
        if (!push_pair(s, best[t])) return false;
    return true;
}

/* Stable sort of the pairs by key: an LSD radix sort over bytes that skips the bytes
 * every key shares. */
static bool sort_pairs(Scan *s)
{
    const int64_t n = s->n_pairs;
    if (n < 2) return true;
    Pair *from = s->pairs, *to = malloc((size_t) n * sizeof(Pair));
    if (!to) return false;
    Pair *const scratch = to;
    for (int shift = 0; shift < 64; shift += 8)
    {
        int64_t count[256] = {0};
        for (int64_t k = 0; k < n; ++k) ++count[(from[k].key >> shift) & 0xff];
        if (count[(from[0].key >> shift) & 0xff] == n) continue;
        int64_t sum = 0;
        for (int d = 0; d < 256; ++d)
        {
            const int64_t c = count[d];
            count[d] = sum;
            sum += c;
        }
        for (int64_t k = 0; k < n; ++k)
            to[count[(from[k].key >> shift) & 0xff]++] = from[k];
        Pair *swap = from;
        from = to;
        to = swap;
    }
    if (from != s->pairs) memcpy(s->pairs, from, (size_t) n * sizeof(Pair));
    free(scratch);
    return true;
}

static int by_index(const void *x, const void *y)
{
    const int32_t a = *(const int32_t *) x, b = *(const int32_t *) y;
    return (a > b) - (a < b);
}

/* Marks column j a candidate and lists it, once. */
static void add_candidate(Scan *s, int32_t j, int32_t *list, int64_t *count)
{
    if (s->col_flag[j] & SEEN) return;
    s->col_flag[j] |= SEEN;
    list[(*count)++] = j;
}

/* The columns that changed and those of the rows that changed, each once and in
 * increasing order: the list sorted, or, when it holds more than a sixteenth of
 * the columns (as on the first run, when the rows' columns are skipped because every
 * live column is a candidate already), the marks scanned. */
static bool screen_candidates(Scan *s, const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    int64_t entries = ctx->n_cols, live = 0;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
        live += pf_ws_col_live(ws, ctx->cols[k]);
    const bool every = live >= ws->live_cols;
    for (int64_t k = 0; k < ctx->n_rows && !every; ++k)
        if (pf_ws_row_live(ws, ctx->rows[k]))
            entries += pf_ws_row_len(ws, ctx->rows[k]);
    if (entries > ws->n) entries = ws->n;
    int32_t *list = malloc((size_t) (entries > 0 ? entries : 1) * sizeof(int32_t));
    if (!list) return false;
    int64_t count = 0;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
        add_candidate(s, ctx->cols[k], list, &count);
    for (int64_t k = 0; k < ctx->n_rows && !every; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!pf_ws_row_live(ws, i)) continue;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        for (int64_t q = 0; q < pf_ws_row_len(ws, i); ++q)
            add_candidate(s, cols[q], list, &count);
    }
    bool ok = true;
    if (16 * count > ws->n)
        for (int32_t j = 0; j < ws->n && ok; ++j)
            ok = !(s->col_flag[j] & SEEN) || screen(s, j);
    else
    {
        qsort(list, (size_t) count, sizeof(int32_t), by_index);
        for (int64_t k = 0; k < count && ok; ++k) ok = screen(s, list[k]);
    }
    free(list);
    return ok && sort_pairs(s);
}

/* The latest batch among the lines that `line` of `matrix` names in `level`, or,
 * with `batch` > 0, puts them in that batch. */
static int32_t levels(int32_t *level, const PfMatrix *matrix, int32_t line,
                      int32_t batch)
{
    const int32_t *ids = pf_matrix_cols(matrix, line);
    int32_t latest = 0;
    for (int64_t p = 0; p < pf_matrix_len(matrix, line); ++p)
        if (batch > 0)
            level[ids[p]] = batch;
        else if (level[ids[p]] > latest)
            latest = level[ids[p]];
    return latest;
}

/* The latest batch of the lines in the footprint of pivot (i, j), and, with
 * `batch` > 0, puts them in that batch. */
static int32_t footprint(Scan *s, int32_t i, int32_t j, int32_t batch)
{
    const PfWorkspace *ws = s->ws;
    int32_t latest = levels(s->row_level, &ws->AT, j, batch);
    latest = later(latest, levels(s->col_level, &ws->A, i, batch));
    if (ws->Q.rows > 0)
        latest = later(latest, levels(s->col_level, &ws->Q, j, batch));
    if (ws->R.rows > 0)
        latest = later(latest, levels(s->factor_level, &ws->RT, j, batch));
    return latest;
}

/* Stamps the columns of row r in the mark, with their entries. */
static void mark_row(Scan *s, int32_t r)
{
    const PfWorkspace *ws = s->ws;
    if (s->stamp == INT32_MAX)
    {
        memset(s->mark, 0, (size_t) ws->n * sizeof(int32_t));
        s->stamp = 0;
    }
    ++s->stamp;
    const int32_t *cols = pf_matrix_cols(&ws->A, r);
    const double *vals = pf_matrix_vals(&ws->A, r);
    for (int64_t k = 0; k < pf_ws_row_len(ws, r); ++k)
    {
        s->mark[cols[k]] = s->stamp;
        s->value[cols[k]] = vals[k];
    }
}

/* The change of nnz(A) that row r undergoes when it takes `scale` times row i and
 * loses x_j, counted as pf_ws_combine_fill counts it, entry by entry through
 * pf_combine; false, with the count, when it would write an entry below nm.tiny
 * times the largest entry of row r, which pf_eliminate refuses. */
static bool combination(Scan *s, int32_t r, int32_t i, int32_t j, double scale,
                        int64_t *fill)
{
    const PfWorkspace *ws = s->ws;
    mark_row(s, r);
    double smallest = PF_INF, largest = 0.0;
    const double *in_r = pf_matrix_vals(&ws->A, r);
    for (int64_t k = 0; k < pf_ws_row_len(ws, r); ++k)
        largest = pf_max(largest, fabs(in_r[k]));
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    *fill -= 1; /* x_j */
    for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
    {
        if (cols[k] == j) continue;
        const bool shared = s->mark[cols[k]] == s->stamp;
        const double old = shared ? s->value[cols[k]] : 0.0;
        const double value = pf_combine(old, scale, vals[k], &ws->nm);
        *fill += (value != 0.0) - (old != 0.0);
        if (value == 0.0 || value == old) continue;
        smallest = pf_min(smallest, fabs(value));
        largest = pf_max(largest, fabs(value));
    }
    return !(smallest < ws->nm.tiny * largest);
}

/* The change of nnz(A) + nnz(Q) that eliminating x_j, with coefficient `pivot`,
 * through row i makes, the update of Q aside, at which the primitive may still
 * refuse it: each other row of x_j combines with row i (combination), row i goes,
 * and so do the entries of Q_j. A combination that writes a tiny entry makes the
 * count INT64_MAX. One pass over row i and over each row of x_j per row of x_j,
 * which is added to *work. */
static int64_t fill_of(Scan *s, int32_t i, int32_t j, double pivot, double *work)
{
    const PfWorkspace *ws = s->ws;
    const int64_t len = pf_ws_row_len(ws, i);
    int64_t fill = -len - (ws->Q.rows > 0 ? pf_matrix_len(&ws->Q, j) : 0);
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
    {
        if (rows[p] == i) continue;
        *work += (double) (len + pf_ws_row_len(ws, rows[p]));
        if (!combination(s, rows[p], i, j, -a[p] / pivot, &fill)) return INT64_MAX;
    }
    return fill;
}

/* The work of committing pivot (i, j), or of finding that its fill is refused. */
static int64_t work_of(const PfWorkspace *ws, int32_t i, int32_t j)
{
    const int64_t len = pf_ws_row_len(ws, i);
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    int64_t work = 0;
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
        if (rows[p] != i) work += len + pf_ws_row_len(ws, rows[p]);
    const int64_t in_q = ws->Q.rows > 0 ? pf_matrix_len(&ws->Q, j) : 0;
    return work + (in_q > 0 ? (len - 1) * (len - 1 + in_q) : 0);
}

static int by_batch(const void *x, const void *y)
{
    const Choice *a = x, *b = y;
    if (a->batch != b->batch) return a->batch < b->batch ? -1 : 1;
    return (a->order > b->order) - (a->order < b->order);
}

/* Takes the pairs in Markowitz order, one per row and per column, whose fill in A,
 * less the entries of Q_j, is not positive, until the work reaches the budget, and
 * gives each its batch. */
static bool select_pivots(Scan *s, double budget)
{
    s->choices = malloc((size_t) (s->n_pairs > 0 ? s->n_pairs : 1) * sizeof(Choice));
    if (!s->choices) return false;
    double work = 0.0;
    for (int64_t k = 0; k < s->n_pairs && work <= budget; ++k)
    {
        const int32_t i = s->pairs[k].row, j = s->pairs[k].col;
        if ((s->row_flag[i] & USED) || (s->col_flag[j] & USED) ||
            !try_line(&s->row_flag[i]) || !try_line(&s->col_flag[j]) ||
            fill_of(s, i, j, s->pairs[k].pivot, &work) > 0)
            continue;
        const int32_t batch = footprint(s, i, j, 0) + 1;
        s->row_flag[i] |= USED;
        s->col_flag[j] |= USED;
        footprint(s, i, j, batch);
        work += (double) work_of(s->ws, i, j);
        s->choices[s->n_choices++] = (Choice) {k, i, j, batch};
    }
    if (s->n_choices > 1)
        qsort(s->choices, (size_t) s->n_choices, sizeof(Choice), by_batch);
    return true;
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    Scan s;
    const double budget =
        ctx->options->elimination_work * (double) (ws->A.nnz + ws->Q.nnz);
    bool ok =
        open_scan(&s, ws) && screen_candidates(&s, ctx) && select_pivots(&s, budget);
    for (int64_t k = 0; ok && k < s.n_choices; ++k)
        pf_plan_eliminate(ctx->plans, s.choices[k].col, s.choices[k].row, 0);
    if (!ok) ctx->plans->failed = true;
    close_scan(&s);
}

const PfRule pf_rule_elimination = {
    "elimination", PF_EXHAUSTIVE,
    PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_COEFS) | PF_CHANGE(PF_ROW_SIDES) |
        PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_COL_SIZE) |
        PF_CHANGE(PF_COL_BOUNDS) | PF_CHANGE(PF_COL_LOCKS),
    enabled, find};
