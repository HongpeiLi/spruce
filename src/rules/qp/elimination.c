/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Elimination (design §8, EXHAUSTIVE): proposes pf_eliminate(j, i, 0) for pairs of
 * an equality row i and a substitutable column x_j of it whose substitution does
 * not grow nnz(A) + nnz(Q). When x_j is implied free (pf_implied_free) the row
 * goes; otherwise the bounds that its rows do not imply stay as sides of what is
 * left of the row, a bound row, which the count keeps. The pivot passes the shared
 * test of pf_substitution_pivot against the row (size, growth, the Hessian) and
 * reaches nm.pivot of the largest entry of column j. The primitive checks all of
 * it again at commit, with the exact fill.
 *
 * What a pair depends on. Its count of fill in A and its test of tiny entries
 * depend on the coefficients of row i and of the other rows of x_j, and on |Q_j|:
 * they change only when one of these lines changes its entries or Q_j its length
 * (`alters`: sizes, coefficients and sides of rows, sizes and locks of columns).
 * The credit of the row, removed or kept, depends on implied freeness, that is on
 * the activities of the rows of x_j and on the bounds of x_j. The rule keeps, per
 * column, a memo of what the coefficients alone settle (design §2, principle 6):
 * MEMO_REFUSED, its pairs grow the problem even with the row removed or write a
 * tiny entry; MEMO_BOUNDED, they grow it with the row kept but not removed. A run
 * first clears the memo of the columns of the altered lines. A refused column is
 * then skipped until its lines change; a bounded one is counted again only once it
 * is implied free. Activities that move, which propagation makes everywhere, cost
 * a look at each candidate column and nothing more.
 *
 * Candidates are the columns that changed and the columns of the rows that
 * changed, screened in index order: a column of two entries or more in an equality
 * row of three or more, with each row whose pivot passes. Rows of two entries and
 * columns of one belong to the doubleton and singleton rules (FAST). A column keeps
 * its best PF_ELIMINATION_TRIES pairs.
 *
 * Order. The implied-free columns, whose row goes, before the others; then
 * Markowitz: (|row i| - 1)(|col j| - 1) + (|row i| - 1) |Q_j|; then the columns
 * outside Q and R, then the larger pivot relative to its row (order_key); then the
 * lower column, and the order of the rows within it. A stable radix sort of the
 * keys gives it. Bound rows thus take only the rows and columns that removed rows
 * leave: interleaved by count, they took rows from better pivots (CONT-300 lost
 * 296 nonzeros that way).
 *
 * Selection. In that order, a row or a column is tried at most
 * PF_ELIMINATION_TRIES times per run and pivots once at most. A pair is counted as
 * the primitive counts it, entry by entry through pf_combine, less the entries of
 * Q_j and the credit of its row; the update of Q is left to the primitive. A pair
 * that fails is passed over, and its row and column stay free for their next
 * pairs. The footprint of a plan, the lines its commit writes, is the rows of
 * x_j (in A), the columns of row i and of Q_j (their lines of A' and Q, costs and
 * locks) and the rows of R that hold x_j. A plan's batch is one more than the
 * latest batch of any line of its footprint (level scheduling, design §12.6);
 * plans go out batch by batch. A plan of a later batch was counted on rows an
 * earlier batch may rewrite, and rejects itself at commit if it no longer holds;
 * half do on grid models, at the cost of one count each. Leaving them to the next
 * run instead lost reductions: FAST acts on the rewritten rows in between.
 *
 * Work. Counting a pair reads row i and the rows of x_j. Committing it costs about
 * |row i| + |row r| for each other row r of x_j, and, in Q, (|row i| - 1)(|row i|
 * - 1 + |Q_j|). A run spends up to elimination_work times nnz(A) + nnz(Q) on both;
 * the pairs beyond wait until they change again. */

#include "schedule/rule.h"

#include <stdlib.h>
#include <string.h>

/* Pairs kept per column, and tried per row and per column, in one run. */
#define PF_ELIMINATION_TRIES 2

enum
{
    MEMO_REFUSED = 1, /* grows the problem, or writes a tiny entry, row removed */
    MEMO_BOUNDED = 2  /* grows the problem with the row kept, not removed */
};

enum
{
    SEEN = 1, /* a candidate column, or a row read, in this run */
    USED = 2, /* a row or column that is the pivot of a plan */
    TRY = 4   /* bits 2 and up count the pairs of a line tried */
};

/* A column's pairs refused in this run, and whether one was refused only because
 * its row stays. */
#define REFUSED_COUNT 0x7f
#define REFUSED_BOUNDED 0x80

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
    uint32_t key;
    int32_t row, col;
    uint8_t free;  /* x_j implied free: the row goes */
    uint8_t pairs; /* pairs of the column */
} Pair;

typedef struct
{
    int64_t order;
    int32_t row, col, batch;
} Choice;

/* Counts a try of the line with this flag; false once it has had its tries. */
static bool try_line(uint8_t *flag)
{
    if (*flag / TRY >= PF_ELIMINATION_TRIES) return false;
    *flag = (uint8_t) (*flag + TRY);
    return true;
}

/* The scratch of one run. Rows cover ws->m; largest[i] and sum[i] hold once row i
 * has SEEN. Only the flags, the counts of refusals and the levels start cleared: a
 * run touches the rest only where it reads. */
typedef struct
{
    const PfWorkspace *ws;
    uint8_t *memo; /* the rule's, per column, from run to run */
    uint8_t *row_flag, *col_flag, *refused;
    double *largest, *sum; /* per row: its largest |entry| and its sum of them */
    int32_t *row_level, *col_level, *factor_level; /* latest batch per line */
    int32_t *mark, stamp; /* per column: the stamp of the row last marked */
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
    free(s->refused);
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

static bool open_scan(Scan *s, const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    memset(s, 0, sizeof(*s));
    s->ws = ws;
    s->memo = ctx->memo;
    const size_t m = (size_t) (ws->m > 0 ? ws->m : 1);
    const size_t n = (size_t) (ws->n > 0 ? ws->n : 1);
    const size_t r = (size_t) (ws->R.rows > 0 ? ws->R.rows : 1);
    s->row_flag = calloc(m, 1);
    s->col_flag = calloc(n, 1);
    s->refused = calloc(n, 1);
    s->mark = calloc(n, sizeof(int32_t));
    s->value = malloc(n * sizeof(double));
    s->largest = malloc(m * sizeof(double));
    s->sum = malloc(m * sizeof(double));
    s->row_level = calloc(m, sizeof(int32_t));
    s->col_level = calloc(n, sizeof(int32_t));
    s->factor_level = calloc(r, sizeof(int32_t));
    return s->memo && s->row_flag && s->col_flag && s->refused && s->mark &&
           s->value && s->largest && s->sum && s->row_level && s->col_level &&
           s->factor_level;
}

/* Clears the memo of the altered columns and of the columns of the altered rows:
 * what their coefficients settled may no longer hold. */
static void forget(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_altered_cols; ++k)
        ctx->memo[ctx->altered_cols[k]] = 0;
    for (int64_t k = 0; k < ctx->n_altered_rows; ++k)
    {
        const int32_t i = ctx->altered_rows[k];
        if (!pf_ws_row_live(ws, i)) continue;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        for (int64_t q = 0; q < pf_ws_row_len(ws, i); ++q) ctx->memo[cols[q]] = 0;
    }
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

/* Whether pf_eliminate would accept x_j, with coefficient a, and row i, the fill
 * aside: an equality of three entries or more whose pivot test x_j passes, against
 * the row and against `largest`, the largest entry of column j. */
static bool acceptable(Scan *s, int32_t i, int32_t j, double a, double largest)
{
    const PfWorkspace *ws = s->ws;
    if (!(ws->row_tag[i] & PF_ROW_EQ) || !pf_finite(ws->row_lo[i]) ||
        pf_ws_row_len(ws, i) < 3 || fabs(a) < ws->nm.pivot * largest)
        return false;
    read_row(s, i);
    return pf_substitution_pivot(ws, j, a, s->largest[i], s->sum[i] - fabs(a));
}

/* The order of the pairs as one key: the implied-free columns, whose row goes,
 * before the others, so that bound rows take only what removed rows leave; then
 * the Markowitz count (|row i| - 1)(|col j| - 1) + (|row i| - 1) |Q_j|, then the
 * columns outside Q and R, then the larger pivot relative to its row, in 8 bits.
 * Counts beyond 2^22 compare as equal. */
static uint32_t order_key(int64_t count, bool free, bool quadratic, double ratio)
{
    const int64_t limit = ((int64_t) 1 << 22) - 1;
    const uint32_t capped = (uint32_t) (count < limit ? count : limit);
    const uint32_t steps = (uint32_t) (pf_min(ratio, 1.0) * 255.0);
    return (uint32_t) !free << 31 | capped << 9 | (uint32_t) quadratic << 8 |
           (255 - steps);
}

/* Screens column j with each of its rows and keeps its best PF_ELIMINATION_TRIES
 * pairs (no pair after them is tried, below), unless its memo settles it; false
 * when memory runs out. */
static bool screen(Scan *s, int32_t j)
{
    const PfWorkspace *ws = s->ws;
    const int64_t len = pf_ws_col_len(ws, j);
    if (s->memo[j] == MEMO_REFUSED || !pf_ws_col_live(ws, j) ||
        !pf_col_substitutable(ws->col_tag[j]) || len < 2)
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
    if (!equality) return true;
    const bool free = pf_implied_free(ws, j);
    if (s->memo[j] == MEMO_BOUNDED && !free) return true;
    const int64_t in_q = ws->Q.rows > 0 ? pf_matrix_len(&ws->Q, j) : 0;
    const bool quadratic = pf_col_quadratic(ws->col_tag[j]);
    Pair best[PF_ELIMINATION_TRIES];
    int kept = 0;
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t i = rows[p];
        if (!acceptable(s, i, j, a[p], largest)) continue;
        const int64_t others = pf_ws_row_len(ws, i) - 1;
        Pair pair = {order_key(others * (len - 1) + others * in_q, free, quadratic,
                               fabs(a[p]) / s->largest[i]),
                     i, j, free, 0};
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
    {
        best[t].pairs = (uint8_t) kept;
        if (!push_pair(s, best[t])) return false;
    }
    return true;
}

/* Stable sort of the pairs by key: an LSD radix sort over digits of 8 bits, or of
 * 16 for many pairs, that skips the digits every key shares. */
static bool sort_pairs(Scan *s)
{
    const int64_t n = s->n_pairs;
    if (n < 2) return true;
    const int bits = n > (1 << 16) ? 16 : 8;
    const uint32_t mask = (1u << bits) - 1u;
    Pair *from = s->pairs, *to = malloc((size_t) n * sizeof(Pair));
    int64_t *count = malloc(((size_t) mask + 1) * sizeof(int64_t));
    if (!to || !count)
    {
        free(to);
        free(count);
        return false;
    }
    Pair *const scratch = to;
    for (int shift = 0; shift < 32; shift += bits)
    {
        memset(count, 0, ((size_t) mask + 1) * sizeof(int64_t));
        for (int64_t k = 0; k < n; ++k) ++count[(from[k].key >> shift) & mask];
        if (count[(from[0].key >> shift) & mask] == n) continue;
        int64_t sum = 0;
        for (uint32_t d = 0; d <= mask; ++d)
        {
            const int64_t c = count[d];
            count[d] = sum;
            sum += c;
        }
        for (int64_t k = 0; k < n; ++k)
            to[count[(from[k].key >> shift) & mask]++] = from[k];
        Pair *swap = from;
        from = to;
        to = swap;
    }
    if (from != s->pairs) memcpy(s->pairs, from, (size_t) n * sizeof(Pair));
    free(scratch);
    free(count);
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
 * the columns (as on the first run, when the rows' columns are skipped because
 * every live column is a candidate already), the marks scanned. */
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

/* Marks row i, with its entries, and gives its smallest and largest |entry| other
 * than x_j. */
static void mark_row(Scan *s, int32_t i, int32_t j, double *low, double *high)
{
    const PfWorkspace *ws = s->ws;
    if (s->stamp == INT32_MAX)
    {
        memset(s->mark, 0, (size_t) ws->n * sizeof(int32_t));
        s->stamp = 0;
    }
    ++s->stamp;
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    *low = PF_INF;
    *high = 0.0;
    for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
    {
        s->mark[cols[k]] = s->stamp;
        s->value[cols[k]] = vals[k];
        if (cols[k] == j) continue;
        *low = pf_min(*low, fabs(vals[k]));
        *high = pf_max(*high, fabs(vals[k]));
    }
}

/* The smallest and largest |scale a_ik| over the entries of row i, other than x_j,
 * that row r lacks: one pass over row i, each looked up in row r. */
static void gained_extremes(const Scan *s, int32_t r, int32_t i, int32_t j,
                            double scale, double *low, double *high)
{
    const PfWorkspace *ws = s->ws;
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    *low = PF_INF;
    *high = 0.0;
    for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
        if (cols[k] != j && pf_matrix_find(&ws->A, &ws->AT, r, cols[k]) < 0)
        {
            *low = pf_min(*low, fabs(scale * vals[k]));
            *high = pf_max(*high, fabs(scale * vals[k]));
        }
}

/* The change of nnz(A) that row r undergoes when it takes `scale` times row i, which
 * the mark holds, and loses x_j, counted as pf_ws_combine_fill counts it, entry by
 * entry through pf_combine, in one pass over row r; false, with the count, when it
 * would write an entry below nm.tiny times the largest entry of row r afterwards,
 * which pf_eliminate refuses. The entries row r gains, |scale a_ik|, lie within
 * |scale| [low, high], the extremes of row i; they are looked at one by one only
 * when those bounds do not settle the test. */
static bool combination(const Scan *s, int32_t r, int32_t i, int32_t j, double scale,
                        double low, double high, int64_t *fill)
{
    const PfWorkspace *ws = s->ws;
    const int32_t *at = pf_matrix_cols(&ws->A, r);
    const double *v = pf_matrix_vals(&ws->A, r);
    double smallest = PF_INF, largest = 0.0;
    int64_t shared = 0;
    for (int64_t k = 0; k < pf_ws_row_len(ws, r); ++k)
    {
        largest = pf_max(largest, fabs(v[k]));
        if (at[k] == j || s->mark[at[k]] != s->stamp) continue;
        ++shared;
        const double value = pf_combine(v[k], scale, s->value[at[k]], &ws->nm);
        if (value == 0.0)
            *fill -= 1;
        else if (value != v[k])
        {
            smallest = pf_min(smallest, fabs(value));
            largest = pf_max(largest, fabs(value));
        }
    }
    const int64_t gained = pf_ws_row_len(ws, i) - 1 - shared;
    *fill += gained - 1; /* the entries row r lacks join it, and x_j leaves */
    const double tiny = ws->nm.tiny;
    if (smallest < tiny * largest) return false;
    if (gained == 0) return true;
    const double a = fabs(scale);
    if (pf_min(smallest, a * low) >= tiny * pf_max(largest, a * high)) return true;
    double gained_low, gained_high;
    gained_extremes(s, r, i, j, scale, &gained_low, &gained_high);
    return !(pf_min(smallest, gained_low) < tiny * pf_max(largest, gained_high));
}

/* The structural fill of eliminating x_j through row i: the change of nnz(A) the
 * combinations make, less the entries of Q_j, before the credit of the row; the
 * update of Q is left to the primitive. INT64_MAX when a combination writes a tiny
 * entry. The rows read go to *work. */
static int64_t fill_of(Scan *s, int32_t i, int32_t j, double *work)
{
    const PfWorkspace *ws = s->ws;
    double low, high;
    mark_row(s, i, j, &low, &high);
    const double pivot = s->value[j];
    int64_t fill = -(ws->Q.rows > 0 ? pf_matrix_len(&ws->Q, j) : 0);
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    *work += (double) pf_ws_row_len(ws, i);
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
    {
        if (rows[p] == i) continue;
        *work += (double) pf_ws_row_len(ws, rows[p]);
        if (!combination(s, rows[p], i, j, -a[p] / pivot, low, high, &fill))
            return INT64_MAX;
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

/* Records a refused pair; once every pair of its column is refused, the memo keeps
 * why: refused with the row removed, or, for a column that is not implied free,
 * for one of them only with the row kept. */
static void refuse(Scan *s, const Pair *pair, bool removed_too)
{
    uint8_t *r = &s->refused[pair->col];
    const uint8_t bounded =
        (uint8_t) ((*r | (removed_too ? 0 : REFUSED_BOUNDED)) & REFUSED_BOUNDED);
    *r = (uint8_t) (((*r & REFUSED_COUNT) + 1) | bounded);
    if ((*r & REFUSED_COUNT) == pair->pairs)
        s->memo[pair->col] = bounded ? MEMO_BOUNDED : MEMO_REFUSED;
}

static int by_batch(const void *x, const void *y)
{
    const Choice *a = x, *b = y;
    if (a->batch != b->batch) return a->batch < b->batch ? -1 : 1;
    return (a->order > b->order) - (a->order < b->order);
}

/* Takes the pairs in Markowitz order, one per row and per column, whose fill, less
 * the credit of the row (all of it when the row goes, x_j's entry when it stays),
 * is not positive, until the work reaches the budget, and gives each its batch. */
static bool select_pivots(Scan *s, double budget)
{
    s->choices = malloc((size_t) (s->n_pairs > 0 ? s->n_pairs : 1) * sizeof(Choice));
    if (!s->choices) return false;
    double work = 0.0;
    for (int64_t k = 0; k < s->n_pairs && work <= budget; ++k)
    {
        const Pair *pair = &s->pairs[k];
        const int32_t i = pair->row, j = pair->col;
        if ((s->row_flag[i] & USED) || (s->col_flag[j] & USED) ||
            !try_line(&s->row_flag[i]) || !try_line(&s->col_flag[j]))
            continue;
        const int64_t len = pf_ws_row_len(s->ws, i);
        const int64_t fill = fill_of(s, i, j, &work);
        if (fill > (pair->free ? len : 1))
        {
            refuse(s, pair, fill > len);
            continue;
        }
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
    bool ok = open_scan(&s, ctx);
    if (ok) forget(ctx);
    ok = ok && screen_candidates(&s, ctx) && select_pivots(&s, budget);
    for (int64_t k = 0; ok && k < s.n_choices; ++k)
        pf_plan_eliminate(ctx->plans, s.choices[k].col, s.choices[k].row, 0);
    if (!ok) ctx->plans->failed = true;
    close_scan(&s);
}

/* The changes that alter what the memo holds: the entries of a row or a column,
 * the sides of a row (whether it is an equality), the terms of a column in Q or
 * R (reported as its locks). */
#define PF_ELIMINATION_ALTERS                                                       \
    (PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_COEFS) | PF_CHANGE(PF_ROW_SIDES) |   \
     PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_LOCKS))

const PfRule pf_rule_elimination = {
    "elimination", PF_EXHAUSTIVE,
    PF_ELIMINATION_ALTERS | PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_COL_BOUNDS) |
        PF_ALTERS(PF_ELIMINATION_ALTERS),
    enabled, find};
