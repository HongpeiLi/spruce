/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Fourier–Motzkin projection (design §8, EXHAUSTIVE): proposes pf_project for the
 * linear columns of zero cost whose rows are all inequalities, those that fill
 * least first.
 *
 * Candidates are the columns whose entries, cost, locks or bounds changed, and the
 * columns of the rows whose size or sides changed, since the rule last ran: what
 * makes a column eligible or its projection smaller. A pass over a candidate's
 * column classes its rows by the sides of x_j they bound, which gives the number of
 * pairs of rows that make a generated row; for a column these leave in, a second
 * pass judges the row each row makes with the bounds of x_j (the row without x_j)
 * through the maintained activities, as the primitive will. With the pairs with
 * the bounds that are not implied, this gives the rows P the projection generates
 * unless a pair of rows is implied, and the fill if no generated row cancelled,
 * shared a column or were implied,
 *
 *     E = sum over the pairs (|S| + |T| - 2) - sum over the rows |S|,
 *
 * the bounds counting as a row of one entry: an upper bound of the exact count the
 * primitive makes. Candidates go in increasing E, ties by index. E > 0 is no
 * verdict, as generated rows of structured models share most of their columns; but
 * a generated row keeps at least the entries in which its two rows differ in
 * number, ||S| - |T||, and a candidate whose rows differ by more than the entries
 * removed, summed over the pairs, is left out. On the regression models no such
 * column projects, and they made most of the rejections (a long row paired with
 * several short ones is copied into each pair).
 *
 * Rows: option projection_rows, the rows a projection may add per row it removes.
 * The interior-point preset adds none; the first-order preset may add as many rows
 * as it removes. A candidate whose P exceeds the rows removed and those allowed is
 * left out. Every plan passes a fill limit of zero, the row limit, and twice the
 * pairs as screened, and eight, as a bound of its work; the primitive counts
 * exactly at commit, after the projections before it in the run, which may have
 * given the column new rows.
 *
 * Work: one pass over each candidate column, and for each proposed column the
 * pairs the primitive combines, sum over the pairs (|S| + |T|), up to
 * PF_PROJECTION_WORK times nnz(A) per run. Columns beyond the budget wait until
 * they change again. */

#include "schedule/rule.h"

#include <stdlib.h>

/* The work a run may propose, in units of the nonzeros of A: enough for every
 * candidate of the regression models in one run (app1-2 needs 8). */
#define PF_PROJECTION_WORK 8

static bool enabled(const PfOptions *o)
{
    return o->rule_projection != 0.0;
}

typedef struct
{
    int32_t j, max_rows, max_pairs;
    int64_t fill, work;
} Candidate;

/* The rows of column j by the sides of x_j they bound: above only, below only,
 * both. */
typedef struct
{
    int64_t count[3], length[3];
} Classes;

/* Whether the bounds of the other columns imply the row that pairing row i with the
 * bounds of x_j generates: row i without x_j, its sides moved by -a [l_j, u_j]. The
 * maintained activities judge it here; the primitive judges it exactly. */
static bool box_pair_implied(const PfWorkspace *ws, int32_t i, int32_t j, double a)
{
    const double l = ws->col_lo[j], u = ws->col_hi[j];
    const double lo = ws->row_lo[i] - (a > 0.0 ? a * u : a * l);
    const double hi = ws->row_hi[i] - (a > 0.0 ? a * l : a * u);
    return (!pf_finite(lo) ||
            pf_ge(pf_ws_min_activity_without(ws, i, j, a), lo, &ws->nm)) &&
           (!pf_finite(hi) ||
            pf_le(pf_ws_max_activity_without(ws, i, j, a), hi, &ws->nm));
}

/* The pairs with the bounds of x_j of the rows of column j: their number, those the
 * bounds of the other columns do not imply, the entries these keep, and the work. */
typedef struct
{
    int64_t pairs, kept, fill, work;
} BoxPairs;

static BoxPairs box_pairs(const PfWorkspace *ws, int32_t j)
{
    const bool lower = pf_finite(ws->col_lo[j]), upper = pf_finite(ws->col_hi[j]);
    BoxPairs box = {0, 0, 0, 0};
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    for (int64_t r = 0; (lower || upper) && r < pf_ws_col_len(ws, j); ++r)
    {
        const int32_t i = rows[r];
        const bool above = pf_finite(a[r] > 0.0 ? ws->row_hi[i] : ws->row_lo[i]),
                   below = pf_finite(a[r] > 0.0 ? ws->row_lo[i] : ws->row_hi[i]);
        if (!(above && lower) && !(below && upper)) continue;
        const int64_t length = pf_ws_row_len(ws, i);
        ++box.pairs;
        box.work += length + 1;
        if (box_pair_implied(ws, i, j, a[r])) continue;
        ++box.kept;
        box.fill += length - 1;
    }
    return box;
}

/* Screens column j: eligible, and within the row policy. One pass over the column
 * classes its rows; the pairs with the bounds of x_j, which take the activities of
 * the rows, are judged only for a column the pairs of rows leave in. */
static bool screen(const PfWorkspace *ws, int32_t j, double rows_per_row,
                   Candidate *out)
{
    if (!pf_ws_col_live(ws, j) || !pf_col_linear(ws->col_tag[j]) ||
        !(fabs(ws->c[j]) <= ws->nm.zero))
        return false;
    const int64_t k = pf_ws_col_len(ws, j);
    if (k == 0) return false;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    Classes c = {{0, 0, 0}, {0, 0, 0}};
    int64_t removed = 0;
    for (int64_t r = 0; r < k; ++r)
    {
        const int32_t i = rows[r];
        if (ws->row_tag[i] & PF_ROW_EQ) return false;
        const int64_t length = pf_ws_row_len(ws, i);
        const bool above = pf_finite(a[r] > 0.0 ? ws->row_hi[i] : ws->row_lo[i]),
                   below = pf_finite(a[r] > 0.0 ? ws->row_lo[i] : ws->row_hi[i]);
        removed += length;
        if (!above && !below) continue;
        const int class = above && below ? 2 : above ? 0 : 1;
        ++c.count[class];
        c.length[class] += length;
    }
    const int64_t na = c.count[0], nb = c.count[1], nr = c.count[2];
    const int64_t la = c.length[0], lb = c.length[1], lr = c.length[2];
    const int64_t row_pairs = na * nb + nr * (na + nb) + nr * (nr - 1) / 2;
    const double allowed = rows_per_row * (double) k;
    const int64_t max_rows =
        allowed < (double) INT32_MAX ? (int64_t) allowed : INT32_MAX;
    /* A row of a pair keeps the entries the other lacks, at least ||S| - |T||, and
     * a sum over the pairs of two classes is at least the difference of their
     * sums. */
    const int64_t apart = nb * la - na * lb,
                  inside = (na + nb) * lr - nr * (la + lb);
    const int64_t differ =
        (apart > 0 ? apart : -apart) + (inside > 0 ? inside : -inside);
    if (row_pairs > k + max_rows || differ > removed) return false;
    const BoxPairs box = box_pairs(ws, j);
    /* The pairs the primitive may combine: those screened, with room for the
     * projections committed before it in the run, which may give x_j new rows. */
    const int64_t pairs = 2 * (row_pairs + box.pairs) + 8;
    if (row_pairs + box.kept > k + max_rows || differ + box.fill > removed ||
        pairs > INT32_MAX)
        return false;
    /* sum over the pairs of rows of |S| + |T| */
    const int64_t touched = nb * la + na * lb + (na + nb) * lr + nr * (la + lb) +
                            (nr > 0 ? (nr - 1) * lr : 0);
    *out = (Candidate) {j, (int32_t) max_rows, (int32_t) pairs,
                        touched - 2 * row_pairs + box.fill - removed,
                        touched + box.work};
    return true;
}

static int by_fill(const void *a, const void *b)
{
    const Candidate *x = a, *y = b;
    if (x->fill != y->fill) return x->fill < y->fill ? -1 : 1;
    return (x->j > y->j) - (x->j < y->j);
}

/* Marks column j; returns whether it was marked before. */
static bool seen(uint8_t *mark, int32_t j)
{
    const uint8_t bit = (uint8_t) (1u << (j & 7));
    const bool before = (mark[j >> 3] & bit) != 0;
    mark[j >> 3] |= bit;
    return before;
}

/* Screens column j unless `mark` (when given) has it marked already. */
static void consider(const PfWorkspace *ws, int32_t j, double rows_per_row,
                     uint8_t *mark, Candidate *list, int64_t *count)
{
    if (!(mark && seen(mark, j)) && screen(ws, j, rows_per_row, &list[*count]))
        ++*count;
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    const double rows_per_row = ctx->options->projection_rows;
    /* The columns of the changed rows, unless every live column that can act is a
     * candidate already: on the first run (design §9), or when every live column
     * changed. The lists hold no line twice: the marks are needed only with the
     * rows' columns. */
    int64_t live = 0;
    for (int64_t k = 0; k < ctx->n_cols && !ctx->first; ++k)
        live += pf_ws_col_live(ws, ctx->cols[k]);
    const bool rows = !ctx->first && live < ws->live_cols;
    int64_t entries = ctx->n_cols;
    for (int64_t k = 0; k < ctx->n_rows && rows; ++k)
        if (pf_ws_row_live(ws, ctx->rows[k]))
            entries += pf_ws_row_len(ws, ctx->rows[k]);
    if (entries > ws->n) entries = ws->n;
    uint8_t *mark = rows ? calloc((size_t) ws->n / 8 + 1, 1) : NULL;
    Candidate *list =
        malloc((size_t) (entries > 0 ? entries : 1) * sizeof(Candidate));
    if ((rows && !mark) || !list)
    {
        ctx->plans->failed = true;
        free(mark);
        free(list);
        return;
    }
    int64_t count = 0;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
        consider(ws, ctx->cols[k], rows_per_row, mark, list, &count);
    for (int64_t k = 0; k < ctx->n_rows && rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!pf_ws_row_live(ws, i)) continue;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        for (int64_t q = 0; q < pf_ws_row_len(ws, i); ++q)
            consider(ws, cols[q], rows_per_row, mark, list, &count);
    }
    if (count > 1) qsort(list, (size_t) count, sizeof(Candidate), by_fill);
    const int64_t budget = PF_PROJECTION_WORK * (ws->A.nnz > 0 ? ws->A.nnz : 1);
    int64_t work = 0;
    for (int64_t k = 0; k < count && work <= budget; ++k)
    {
        pf_plan_project(ctx->plans, list[k].j, 0, list[k].max_rows,
                        list[k].max_pairs);
        work += list[k].work;
    }
    free(mark);
    free(list);
}

const PfRule pf_rule_projection = {
    "projection", PF_EXHAUSTIVE,
    PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_COST) | PF_CHANGE(PF_COL_LOCKS) |
        PF_CHANGE(PF_COL_BOUNDS) | PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_SIDES),
    enabled, find};
