/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Block elimination (design §8, STALLED): proposes pf_eliminate_block for
 * eliminations that grow the problem one at a time and shrink it together. Each
 * puts the other columns of its row into Q, and where the rows share columns the
 * updates overlap: on DPKLO1 one clique of the shared columns serves every row.
 *
 * When. Only once the other levels find nothing more (design §9): a block takes
 * rows and columns that per-step eliminations might use better a few rounds later
 * (on QSCORPIO and QPLIB 8616 blocks of two or three members, each saving a few
 * entries, left the result 14 and 27 entries larger), and where nothing else
 * makes progress it preempts nothing. After a block the loop starts again.
 *
 * Candidates. Pairs of an equality row i and a column x_j of Q, by structure: x_j
 * substitutable, row i its shortest equality row of two entries or more (then the
 * one with the larger pivot). Only columns of Q: the members of a block combine
 * into rows no other member touches, so outside Q a block changes nnz(A) by the
 * sum of its members' changes, and elimination takes those one at a time.
 * Candidates are the columns that changed and the columns of the rows that
 * changed, those of Q. The tests that need values, pf_eliminate's precondition but
 * for its count (the pivot against the row, pf_substitution_pivot, and against
 * column j; x_j implied free; no tiny entry written), run only for the members of
 * components of two or more, which drop the members that fail: on bdry3, 998,001
 * columns of Q pass them and every component has one member, and running them on
 * every candidate read all of A, 0.15 s of the rule's 0.2 s.
 *
 * Independence. In the order of the columns, a pair joins unless a row of its
 * column, in A or in G, holds a column taken before or its column shares an entry
 * of Q with one: the condition of pf_eliminate_block.
 *
 * Components. Members whose updates of Q may meet, those whose rows or rows of Q
 * share a column, form a component (union-find over the columns). A component of
 * one member is left to elimination or to the singleton columns.
 *
 * Prediction. Per component: the change of nnz(A) + nnz(G) of each member, counted
 * as the primitive counts it;
 * less the members' entries of Q; plus what the updates e_i q_i' + q_i e_i' + q_jj
 * e_i e_i' add to Q, symbolically, without the cancellations, which only lower the
 * count. First a bound: the updates reach C columns, whose C (C + 1) / 2 pairs,
 * less those Q holds, hold all they can add; it settles a component like DPKLO1's
 * in time linear in its rows. Otherwise the union itself: per row k of Q reached,
 * the columns the members' updates give it that it lacks. A component predicted
 * to shrink the problem is proposed with fill limit -1; the primitive counts it
 * again exactly and applies the Hessian bounds, which need values. A block that
 * leaves the size as it was only rearranges the problem: on QPLIB 8602 the one
 * such block, two rows of three entries, left the dependent rows three fewer to
 * find and the result 11 entries larger.
 *
 * Work. Screening reads each candidate column; a component costs its members'
 * tests and combinations, the bound, and, when the union is counted, about sum
 * (|row i| + |Q_j|)^2; a proposed block costs the pairs of its commit. A run
 * spends up to elimination_work times nnz(A) + nnz(Q), the last component taken
 * possibly beyond; a union is counted only within it; the budget counts nnz(G)
 * with them. Without Q the rule does nothing. */

#include "schedule/rule.h"

#include <stdlib.h>
#include <string.h>

static bool enabled(const PfOptions *o)
{
    return o->rule_block_elimination != 0.0;
}

/* A candidate pair, and once taken a member. */
typedef struct
{
    int32_t col, row;
    double pivot;
    int64_t linear; /* the change of nnz(A) that eliminating it makes */
} Pair;

/* A row k of Q that member `member`'s update reaches: from its row (in_row), with
 * an entry of Q joining x_k to the pivot or not (with_q), or from its row of Q
 * alone. */
typedef struct
{
    int32_t k, member;
    bool in_row, with_q;
} Reach;

/* The scratch of one run. Per column: flags, the member whose pivot it is and the
 * first member reaching it (components), each as its index plus one, zero for
 * none; a stamp and a value, allocated when a component is predicted. Per row:
 * the member whose column holds it, plus one. Zeroed allocations cost nothing
 * until a line is touched. */
typedef struct
{
    const PfWorkspace *ws;
    uint8_t *col_flag;
    int32_t *col_owner, *row_owner, *first;
    int32_t *affine_owner; /* per row of G: the member whose column holds it */
    int64_t *mark, stamp;
    double *value;
    Pair *pairs;
    int64_t n_pairs, pair_capacity;
    int32_t *parent; /* union-find over the members */
    double work, budget;
} Scan;

enum
{
    SEEN = 1, /* a candidate column, or a row read, in this run */
};

static void close_scan(Scan *s)
{
    free(s->col_flag);
    free(s->col_owner);
    free(s->row_owner);
    free(s->affine_owner);
    free(s->first);
    free(s->mark);
    free(s->value);
    free(s->pairs);
    free(s->parent);
}

static bool open_scan(Scan *s, const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    memset(s, 0, sizeof(*s));
    s->ws = ws;
    s->budget = ctx->options->elimination_work *
                (double) (ws->A.nnz + ws->Q.nnz + ws->G.nnz);
    const size_t m = (size_t) (ws->m > 0 ? ws->m : 1);
    const size_t n = (size_t) (ws->n > 0 ? ws->n : 1);
    const size_t g = (size_t) (ws->G.rows > 0 ? ws->G.rows : 1);
    s->col_flag = calloc(n, 1);
    s->col_owner = calloc(n, sizeof(int32_t));
    s->row_owner = calloc(m, sizeof(int32_t));
    s->affine_owner = calloc(g, sizeof(int32_t));
    s->first = calloc(n, sizeof(int32_t));
    return s->col_flag && s->col_owner && s->row_owner && s->affine_owner &&
           s->first;
}

/* The marks and values over the columns, for predicting components. */
static bool open_marks(Scan *s)
{
    const size_t n = (size_t) (s->ws->n > 0 ? s->ws->n : 1);
    if (!s->mark) s->mark = calloc(n, sizeof(int64_t));
    if (!s->value) s->value = malloc(n * sizeof(double));
    return s->mark && s->value;
}

/* A fresh stamp for the marks over the columns. */
static int64_t next_stamp(Scan *s)
{
    return ++s->stamp;
}

/* ---- Candidates --------------------------------------------------------- */

/* Whether pf_eliminate's precondition holds for the pair but for its count: the
 * pivot test against the row (pf_substitution_pivot, with the row's largest entry
 * and the sum of the others in the order pf_substitute sums them) and against the
 * largest entry of column j, and x_j implied free. */
static bool admitted(Scan *s, const Pair *p)
{
    const PfWorkspace *ws = s->ws;
    const double *in_col = pf_matrix_vals(&ws->AT, p->col);
    const double *in_row = pf_matrix_vals(&ws->A, p->row);
    double column = 0.0, largest = 0.0, sum = 0.0;
    for (int64_t q = 0; q < pf_ws_col_len(ws, p->col); ++q)
        column = pf_max(column, fabs(in_col[q]));
    for (int64_t k = 0; k < pf_ws_row_len(ws, p->row); ++k)
    {
        largest = pf_max(largest, fabs(in_row[k]));
        sum += fabs(in_row[k]);
    }
    s->work += (double) (pf_ws_col_len(ws, p->col) + pf_ws_row_len(ws, p->row));
    return fabs(p->pivot) >= ws->nm.pivot * column &&
           pf_substitution_pivot(ws, p->col, p->pivot, largest,
                                 sum - fabs(p->pivot)) &&
           pf_implied_free(ws, p->col);
}

/* The change of nnz(A), or nnz(G), that row r of M (A or G) undergoes when it
 * takes `scale` times row i and loses x_j, entry by entry through pf_combine as
 * pf_ws_combine_fill and pf_ws_affine_fill count it; false when it would write an
 * entry below nm.tiny times the largest of row r. */
static inline bool combination(Scan *s, const PfMatrix *M, int32_t r, int32_t i,
                               int32_t j, double scale, int64_t *fill)
{
    const PfWorkspace *ws = s->ws;
    const int64_t stamp = next_stamp(s);
    const int32_t *in_r = pf_matrix_cols(M, r);
    const double *v_r = pf_matrix_vals(M, r);
    double smallest = PF_INF, largest = 0.0;
    for (int64_t k = 0; k < pf_matrix_len(M, r); ++k)
    {
        s->mark[in_r[k]] = stamp;
        s->value[in_r[k]] = v_r[k];
        largest = pf_max(largest, fabs(v_r[k]));
    }
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    *fill -= 1; /* x_j */
    for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
    {
        if (cols[k] == j) continue;
        const double old = s->mark[cols[k]] == stamp ? s->value[cols[k]] : 0.0;
        const double value = pf_combine(old, scale, vals[k], &ws->nm);
        *fill += (value != 0.0) - (old != 0.0);
        if (value == 0.0 || value == old) continue;
        smallest = pf_min(smallest, fabs(value));
        largest = pf_max(largest, fabs(value));
    }
    return !(smallest < ws->nm.tiny * largest);
}

/* The change of nnz(A) + nnz(G) of eliminating x_j through row i: the row goes and
 * combines into the other rows of x_j and into its rows of G. False when a
 * combination writes a tiny entry. */
static bool linear_change(Scan *s, int32_t i, int32_t j, double pivot, int64_t *fill)
{
    const PfWorkspace *ws = s->ws;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    *fill = -pf_ws_row_len(ws, i);
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
    {
        if (rows[p] == i) continue;
        s->work += (double) (pf_ws_row_len(ws, i) + pf_ws_row_len(ws, rows[p]));
        if (!combination(s, &ws->A, rows[p], i, j, -a[p] / pivot, fill))
            return false;
    }
    for (int64_t p = 0; p < pf_ws_col_affine_len(ws, j); ++p)
    {
        const int32_t *in_g = pf_matrix_cols(&ws->GT, j);
        const double *g = pf_matrix_vals(&ws->GT, j);
        s->work += (double) (pf_ws_row_len(ws, i) + pf_ws_affine_len(ws, in_g[p]));
        if (!combination(s, &ws->G, in_g[p], i, j, -g[p] / pivot, fill))
            return false;
    }
    return true;
}

static bool push_pair(Scan *s, Pair pair)
{
    if (pf_grow((void **) &s->pairs, &s->pair_capacity, s->n_pairs + 1,
                sizeof(Pair)) != PF_OK)
        return false;
    s->pairs[s->n_pairs++] = pair;
    return true;
}

/* Screens column j by structure: its shortest equality row with a finite side and
 * two entries or more, then the one with the larger pivot. False when memory runs
 * out. */
static bool screen(Scan *s, int32_t j)
{
    const PfWorkspace *ws = s->ws;
    const int64_t len = pf_ws_col_len(ws, j);
    if (!pf_ws_col_live(ws, j) || !pf_col_substitutable(ws->col_tag[j]) ||
        !(ws->col_tag[j] & PF_COL_IN_Q) || len < 1)
        return true;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    int64_t best = -1, shortest = 0;
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t i = rows[p];
        const int64_t length = pf_ws_row_len(ws, i);
        if (!(ws->row_tag[i] & PF_ROW_EQ) || !pf_finite(ws->row_lo[i]) || length < 2)
            continue;
        if (best >= 0 && (length > shortest ||
                          (length == shortest && fabs(a[p]) <= fabs(a[best]))))
            continue;
        best = p;
        shortest = length;
    }
    s->work += (double) len;
    return best < 0 || push_pair(s, (Pair) {j, rows[best], a[best], 0});
}

static int by_index(const void *x, const void *y)
{
    const int32_t a = *(const int32_t *) x, b = *(const int32_t *) y;
    return (a > b) - (a < b);
}

/* The columns that changed and those of the rows that changed (none more when
 * every live column changed), each once and in increasing order, screened: on the
 * first run the columns as handed, which are every one that can act and so
 * ordered (design §9); otherwise the list sorted, or, when it holds more than a
 * sixteenth of the columns, the marks scanned. */
static bool screen_candidates(Scan *s, const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    if (ctx->first)
    {
        bool ok = true;
        for (int64_t k = 0; k < ctx->n_cols && ok; ++k) ok = screen(s, ctx->cols[k]);
        return ok;
    }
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
        if (!(s->col_flag[ctx->cols[k]] & SEEN))
        {
            s->col_flag[ctx->cols[k]] |= SEEN;
            list[count++] = ctx->cols[k];
        }
    for (int64_t k = 0; k < ctx->n_rows && !every; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!pf_ws_row_live(ws, i)) continue;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        for (int64_t q = 0; q < pf_ws_row_len(ws, i); ++q)
            if (!(s->col_flag[cols[q]] & SEEN))
            {
                s->col_flag[cols[q]] |= SEEN;
                list[count++] = cols[q];
            }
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
    return ok;
}

/* ---- Independence and components ---------------------------------------- */

/* Keeps the pairs, in order, whose column's rows hold no column kept before and
 * whose column shares no entry of Q with one. */
static void independent(Scan *s)
{
    const PfWorkspace *ws = s->ws;
    int64_t kept = 0;
    for (int64_t k = 0; k < s->n_pairs; ++k)
    {
        const int32_t j = s->pairs[k].col;
        const int32_t *rows = pf_matrix_cols(&ws->AT, j);
        const int32_t *partners = pf_matrix_cols(&ws->Q, j);
        const int64_t affine = pf_ws_col_affine_len(ws, j);
        const int32_t *in_g = affine > 0 ? pf_matrix_cols(&ws->GT, j) : NULL;
        bool free_ = true;
        for (int64_t p = 0; p < pf_ws_col_len(ws, j) && free_; ++p)
            free_ = s->row_owner[rows[p]] == 0;
        for (int64_t p = 0; p < affine && free_; ++p)
            free_ = s->affine_owner[in_g[p]] == 0;
        for (int64_t p = 0; p < pf_matrix_len(&ws->Q, j) && free_; ++p)
            free_ = s->col_owner[partners[p]] == 0;
        if (!free_) continue;
        for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
            s->row_owner[rows[p]] = (int32_t) kept + 1;
        for (int64_t p = 0; p < affine; ++p)
            s->affine_owner[in_g[p]] = (int32_t) kept + 1;
        s->col_owner[j] = (int32_t) kept + 1;
        s->pairs[kept++] = s->pairs[k];
    }
    s->n_pairs = kept;
}

static int32_t root(int32_t *parent, int32_t x)
{
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
}

/* Joins member k with the first member that reached column c. */
static void reach(Scan *s, int32_t k, int32_t c)
{
    if (s->first[c] == 0)
    {
        s->first[c] = k + 1;
        return;
    }
    const int32_t a = root(s->parent, k), b = root(s->parent, s->first[c] - 1);
    if (a != b) s->parent[a < b ? b : a] = a < b ? a : b;
}

/* The columns an update reaches: those of its row and of its row of Q. */
static void for_reached(Scan *s, int32_t k, bool clear)
{
    const PfWorkspace *ws = s->ws;
    const Pair *p = &s->pairs[k];
    const PfMatrix *lines[2] = {&ws->A, &ws->Q};
    const int32_t of[2] = {p->row, p->col};
    for (int t = 0; t < 2; ++t)
    {
        const int32_t *cols = pf_matrix_cols(lines[t], of[t]);
        for (int64_t q = 0; q < pf_matrix_len(lines[t], of[t]); ++q)
        {
            if (cols[q] == p->col) continue;
            if (clear)
                s->first[cols[q]] = 0;
            else
                reach(s, (int32_t) k, cols[q]);
        }
    }
}

/* The members grouped by component, in the order of their first members, and in
 * order within each: `order` lists them, component c from start[c] to start[c +
 * 1]. A component's root is its first member. */
static bool components(Scan *s, int32_t **order, int32_t **start, int32_t *count)
{
    const int32_t n = (int32_t) s->n_pairs;
    s->parent = malloc((size_t) n * sizeof(int32_t));
    int32_t *at = calloc((size_t) n + 1, sizeof(int32_t));
    *order = malloc((size_t) n * sizeof(int32_t));
    *start = malloc(((size_t) n + 1) * sizeof(int32_t));
    if (!s->parent || !at || !*order || !*start)
    {
        free(at);
        return false;
    }
    for (int32_t k = 0; k < n; ++k) s->parent[k] = k;
    for (int32_t k = 0; k < n; ++k) for_reached(s, k, false);
    for (int32_t k = 0; k < n; ++k) for_reached(s, k, true);
    for (int32_t k = 0; k < n; ++k) ++at[root(s->parent, k) + 1];
    *count = 0;
    for (int32_t k = 0; k < n; ++k)
    {
        if (at[k + 1] > 0) (*start)[(*count)++] = at[k];
        at[k + 1] += at[k];
    }
    (*start)[*count] = n;
    for (int32_t k = 0; k < n; ++k) (*order)[at[root(s->parent, k)]++] = k;
    free(at);
    return true;
}

/* ---- Prediction --------------------------------------------------------- */

/* A component being predicted. Per member: whether its update fills e e' (q_jj or
 * a partner in its row), and per entry of its row whether Q joins it to the
 * pivot (qe), per entry of its row of Q whether the row lacks it (only); each
 * aligned with its line. The reaches list the rows of Q the updates change. */
typedef struct
{
    int32_t *member;
    int32_t count;
    bool *square;
    int64_t *qe_at, *only_at; /* offsets per member */
    bool *qe, *only;
    Reach *reach;
    int64_t n_reach;
} Component;

static void free_component(Component *c)
{
    free(c->square);
    free(c->qe_at);
    free(c->only_at);
    free(c->qe);
    free(c->only);
    free(c->reach);
}

static int by_column(const void *x, const void *y)
{
    const Reach *a = x, *b = y;
    if (a->k != b->k) return (a->k > b->k) - (a->k < b->k);
    return (a->member > b->member) - (a->member < b->member);
}

/* Prepares each member's row against its row of Q, and lists the rows of Q its
 * update reaches, sorted by column. */
static bool prepare(Scan *s, Component *c)
{
    const PfWorkspace *ws = s->ws;
    int64_t ne = 0, nq = 0;
    for (int32_t t = 0; t < c->count; ++t)
    {
        const Pair *p = &s->pairs[c->member[t]];
        ne += pf_ws_row_len(ws, p->row);
        nq += pf_matrix_len(&ws->Q, p->col);
    }
    const size_t members = (size_t) c->count;
    c->square = malloc(members * sizeof(bool));
    c->qe_at = malloc((members + 1) * sizeof(int64_t));
    c->only_at = malloc((members + 1) * sizeof(int64_t));
    c->qe = malloc((size_t) (ne > 0 ? ne : 1) * sizeof(bool));
    c->only = malloc((size_t) (nq > 0 ? nq : 1) * sizeof(bool));
    c->reach = malloc((size_t) (ne + nq > 0 ? ne + nq : 1) * sizeof(Reach));
    if (!c->square || !c->qe_at || !c->only_at || !c->qe || !c->only || !c->reach)
        return false;
    c->qe_at[0] = c->only_at[0] = 0;
    for (int32_t t = 0; t < c->count; ++t)
    {
        const Pair *p = &s->pairs[c->member[t]];
        const int32_t *row = pf_matrix_cols(&ws->A, p->row);
        const int32_t *partner = pf_matrix_cols(&ws->Q, p->col);
        const int64_t len = pf_ws_row_len(ws, p->row);
        const int64_t nq_t = pf_matrix_len(&ws->Q, p->col);
        const int64_t in_q = next_stamp(s), in_row = next_stamp(s);
        c->square[t] = false;
        for (int64_t r = 0; r < nq_t; ++r)
            if (partner[r] == p->col)
                c->square[t] = true; /* q_jj */
            else
                s->mark[partner[r]] = in_q;
        bool *qe = c->qe + c->qe_at[t];
        for (int64_t r = 0; r < len; ++r)
        {
            qe[r] = row[r] != p->col && s->mark[row[r]] == in_q;
            if (row[r] == p->col) continue;
            s->mark[row[r]] = in_row;
            c->reach[c->n_reach++] = (Reach) {row[r], t, true, qe[r]};
        }
        bool *only = c->only + c->only_at[t];
        for (int64_t r = 0; r < nq_t; ++r)
        {
            only[r] = partner[r] != p->col && s->mark[partner[r]] != in_row;
            if (only[r])
                c->reach[c->n_reach++] = (Reach) {partner[r], t, false, true};
        }
        c->qe_at[t + 1] = c->qe_at[t] + len;
        c->only_at[t + 1] = c->only_at[t] + nq_t;
    }
    qsort(c->reach, (size_t) c->n_reach, sizeof(Reach), by_column);
    return true;
}

/* The entries no update can add: with C columns reached, the union of the updates
 * lies among their C (C + 1) / 2 pairs, less those Q already holds. */
static int64_t clique_bound(Scan *s, const Component *c)
{
    const PfWorkspace *ws = s->ws;
    const int64_t stamp = next_stamp(s);
    int64_t columns = 0, held = 0, diagonal = 0;
    for (int64_t r = 0; r < c->n_reach; ++r)
        if (s->mark[c->reach[r].k] != stamp)
        {
            s->mark[c->reach[r].k] = stamp;
            ++columns;
        }
    for (int64_t r = 0; r < c->n_reach; ++r)
    {
        const int32_t k = c->reach[r].k;
        if (r > 0 && c->reach[r - 1].k == k) continue;
        const int32_t *cols = pf_matrix_cols(&ws->Q, k);
        for (int64_t q = 0; q < pf_matrix_len(&ws->Q, k); ++q)
            if (s->mark[cols[q]] == stamp)
            {
                ++held;
                diagonal += cols[q] == k;
            }
        s->work += (double) pf_matrix_len(&ws->Q, k);
    }
    return columns * (columns + 1) / 2 - (held + diagonal) / 2;
}

/* The rows of Q while the union of the updates is counted: entries present
 * before, and entries added. */
typedef struct
{
    int64_t present, added;
    int64_t new_entries, new_diagonal;
} RowCount;

static void touch(Scan *s, RowCount *rc, int32_t k, int32_t l)
{
    if (s->mark[l] == rc->present || s->mark[l] == rc->added) return;
    s->mark[l] = rc->added;
    ++rc->new_entries;
    rc->new_diagonal += l == k;
}

/* The entries member r->member's update gives row k: (k, l) for l in its row when
 * the update fills e e' there (q_jj, or q_k, or q_l), and for l in its row of Q
 * outside the row; row k of a partner outside the row gets the row. */
static void member_row(Scan *s, const Component *c, RowCount *rc, const Reach *r)
{
    const PfWorkspace *ws = s->ws;
    const Pair *p = &s->pairs[c->member[r->member]];
    const int32_t *row = pf_matrix_cols(&ws->A, p->row);
    const bool *qe = c->qe + c->qe_at[r->member];
    const bool whole = !r->in_row || r->with_q || c->square[r->member];
    for (int64_t t = 0; t < pf_ws_row_len(ws, p->row); ++t)
        if (row[t] != p->col && (whole || qe[t])) touch(s, rc, r->k, row[t]);
    if (!r->in_row) return;
    const int32_t *partner = pf_matrix_cols(&ws->Q, p->col);
    const bool *only = c->only + c->only_at[r->member];
    for (int64_t t = 0; t < pf_matrix_len(&ws->Q, p->col); ++t)
        if (only[t]) touch(s, rc, r->k, partner[t]);
}

/* The entries the union of the updates adds to Q, symbolically: per row k of Q
 * reached, the columns the updates give it that it lacks. */
static int64_t union_count(Scan *s, const Component *c)
{
    const PfWorkspace *ws = s->ws;
    int64_t added = 0, diagonal = 0;
    for (int64_t r = 0; r < c->n_reach;)
    {
        const int32_t k = c->reach[r].k;
        RowCount rc = {next_stamp(s), next_stamp(s), 0, 0};
        const int32_t *cols = pf_matrix_cols(&ws->Q, k);
        for (int64_t q = 0; q < pf_matrix_len(&ws->Q, k); ++q)
            s->mark[cols[q]] = rc.present;
        for (; r < c->n_reach && c->reach[r].k == k; ++r)
            member_row(s, c, &rc, &c->reach[r]);
        added += rc.new_entries;
        diagonal += rc.new_diagonal;
    }
    return (added + diagonal) / 2;
}

/* What counting the union costs, and what the primitive's count and commit cost:
 * the pairs of its walk of Q. */
static void costs(const Scan *s, const Component *c, double *count, double *commit)
{
    const PfWorkspace *ws = s->ws;
    *count = *commit = 0.0;
    for (int64_t r = 0; r < c->n_reach; ++r)
    {
        const Pair *p = &s->pairs[c->member[c->reach[r].member]];
        *count +=
            (double) (pf_ws_row_len(ws, p->row) +
                      (c->reach[r].in_row ? pf_matrix_len(&ws->Q, p->col) : 0));
    }
    for (int32_t t = 0; t < c->count; ++t)
    {
        const Pair *p = &s->pairs[c->member[t]];
        const double e = (double) (pf_ws_row_len(ws, p->row) - 1);
        *commit += e * (e + 1.0) / 2.0 + e * (double) pf_matrix_len(&ws->Q, p->col);
    }
}

/* Whether the component's block is predicted to shrink the problem. Members that
 * fail pf_eliminate's precondition, or whose combinations write a tiny entry,
 * leave it first. The bound of the clique
 * settles most components; the union is counted when it does not and the count
 * fits the budget. False also when memory runs out (*failed). */
static bool predict(Scan *s, Component *c, bool *failed)
{
    const PfWorkspace *ws = s->ws;
    int64_t fill = 0;
    int32_t kept = 0;
    if (!open_marks(s))
    {
        *failed = true;
        return false;
    }
    for (int32_t t = 0; t < c->count && s->work <= s->budget; ++t)
    {
        Pair *p = &s->pairs[c->member[t]];
        if (!admitted(s, p) ||
            !linear_change(s, p->row, p->col, p->pivot, &p->linear))
            continue;
        fill += p->linear - pf_matrix_len(&ws->Q, p->col);
        c->member[kept++] = c->member[t];
    }
    c->count = kept;
    if (kept < 2 || s->work > s->budget) return false;
    if (!prepare(s, c))
    {
        *failed = true;
        return false;
    }
    double count, commit;
    costs(s, c, &count, &commit);
    if (fill + clique_bound(s, c) >= 0)
    {
        if (s->work + count > s->budget) return false;
        s->work += count;
        if (fill + union_count(s, c) >= 0) return false;
    }
    s->work += commit;
    return true;
}

/* ---- The rule ----------------------------------------------------------- */

static void propose(const PfContext *ctx, Scan *s, const Component *c)
{
    int32_t *cols = malloc((size_t) c->count * 2 * sizeof(int32_t));
    if (!cols)
    {
        ctx->plans->failed = true;
        return;
    }
    int32_t *rows = cols + c->count;
    for (int32_t t = 0; t < c->count; ++t)
    {
        cols[t] = s->pairs[c->member[t]].col;
        rows[t] = s->pairs[c->member[t]].row;
    }
    pf_plan_eliminate_block(ctx->plans, c->count, cols, rows, -1);
    free(cols);
}

static void find(const PfContext *ctx)
{
    if (ctx->ws->Q.rows == 0) return;
    Scan s;
    int32_t *order = NULL, *start = NULL, count = 0;
    bool failed = !open_scan(&s, ctx) || !screen_candidates(&s, ctx);
    if (!failed) independent(&s);
    if (!failed && s.n_pairs > 1) failed = !components(&s, &order, &start, &count);
    for (int32_t g = 0; !failed && s.n_pairs > 1 && g < count; ++g)
    {
        Component c = {0};
        c.member = order + start[g];
        c.count = start[g + 1] - start[g];
        if (c.count > 1 && s.work <= s.budget && predict(&s, &c, &failed))
            propose(ctx, &s, &c);
        free_component(&c);
    }
    if (failed) ctx->plans->failed = true;
    free(order);
    free(start);
    close_scan(&s);
}

const PfRule pf_rule_block_elimination = {
    "block_elimination", PF_STALLED,
    PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_COEFS) | PF_CHANGE(PF_ROW_SIDES) |
        PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_COL_SIZE) |
        PF_CHANGE(PF_COL_BOUNDS) | PF_CHANGE(PF_COL_LOCKS),
    enabled, find};
