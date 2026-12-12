/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* eliminate_block(members, fill_limit): eliminates the pivot columns of several
 * equality rows as one decision (design §8). Member k is column cols[k] and row
 * rows[k], which pf_eliminate(cols[k], rows[k]) would take on its own, x_j implied
 * free so that nothing of the row is left: a block keeps no bound rows.
 *
 * A block is for eliminations that grow the problem one at a time and shrink it
 * together: each puts the other columns of its row into Q as a clique, and the
 * cliques of rows that share columns overlap (DPKLO1). Single steps cannot take
 * them, in any order, without growing the problem on the way, and a plan of single
 * steps that stops halfway leaves it grown. The block decides everything before it
 * writes anything, so it commits whole or not at all.
 *
 * Independence. No row of a pivot column, in A or in G, holds another pivot column,
 * so no pivot lies in another member's row and no other row is combined by two
 * members; and no two pivot columns share an entry of Q. A member then reads
 * nothing another writes before its turn: its row, the rows of its column with
 * their activities (by which it is implied free) and the bounds of their columns,
 * its entries of Q, R and G, and its cost. Its precondition, that of pf_eliminate
 * but for the count, is checked once against the workspace as it is, and still
 * holds at its turn.
 *
 * Count. The change of nnz(A) + nnz(upper triangle of Q) + nnz(G) of the whole
 * block, exactly. Each member removes its row and its entries of Q, and combines
 * its row into the other rows of its column and into its rows of G, which no other
 * member touches: each combination is counted as pf_eliminate counts it, with its
 * guard against tiny entries. In Q the members' updates overlap; they are composed
 * in order in an overlay (pf_ws_quad_compose) with the arithmetic of the commit,
 * cancellations included, so the count is that of the commit. R is not counted
 * (design §7).
 *
 * Hessian. Each member passes the bound of a single step (pf_substitution_pivot);
 * the composition must stay within nm.hessian_growth as well. In Q, the magnitude
 * of every entry it changes, that of the entry before plus those of all the terms
 * the members add to it, is at most hessian_growth times the largest entry of Q it
 * combines
 * (the entries it changes, and the members' own). R'DR becomes (RT)'D(RT), with T
 * the composition: its entry (k, l) grows by at most s_k s_l times the largest it
 * combines, s_k = 1 + sum |e_ik| over the members with a pivot in R whose row holds
 * x_k, and max s_k^2 must stay within hessian_growth, as (1 + max |e_k|)^2 must for
 * one step. Neither reads D.
 *
 * Commit. The members in order, each through the commit of pf_eliminate, which
 * records it as a substitution: recovery inverts the records as it would those of
 * single steps, since each is an equivalence on the problem its turn finds. */

#include "substitute.h"

#include <assert.h>

typedef struct
{
    int32_t count;
    const int32_t *col, *row;
} Block;

static void clear_rows(PfWorkspace *ws, const PfMatrix *T, int32_t j)
{
    const int32_t *rows = pf_matrix_cols(T, j);
    for (int64_t p = 0; p < pf_matrix_len(T, j); ++p) ws->scatter[rows[p]] = -1;
}

/* Whether the lines of the pivot columns in T, A' or G', are disjoint: no row of A,
 * or of G, holds two pivot columns. Marks through the scratch, cleared again. */
static bool rows_disjoint(PfWorkspace *ws, const PfMatrix *T, const Block *b)
{
    int32_t *mark = ws->scatter;
    bool disjoint = true;
    int32_t marked = 0;
    for (; marked < b->count && disjoint; ++marked)
    {
        const int32_t j = b->col[marked];
        const int32_t *rows = pf_matrix_cols(T, j);
        for (int64_t p = 0; p < pf_matrix_len(T, j) && disjoint; ++p)
        {
            disjoint = mark[rows[p]] < 0;
            if (disjoint) mark[rows[p]] = marked;
        }
    }
    for (int32_t k = 0; k < marked; ++k) clear_rows(ws, T, b->col[k]);
    return disjoint;
}

/* No row of a pivot column, in A or in G, holds another (the rows of the pivot
 * columns are disjoint), and no entry of Q joins two pivot columns. */
static bool independent(PfWorkspace *ws, const Block *b)
{
    int32_t *mark = ws->scatter;
    const bool disjoint = rows_disjoint(ws, &ws->AT, b) &&
                          (ws->GT.rows == 0 || rows_disjoint(ws, &ws->GT, b));
    if (!disjoint || ws->Q.rows == 0) return disjoint;
    for (int32_t k = 0; k < b->count; ++k) mark[b->col[k]] = k;
    bool apart = true;
    for (int32_t k = 0; k < b->count && apart; ++k)
    {
        const int32_t j = b->col[k];
        const int32_t *partners = pf_matrix_cols(&ws->Q, j);
        for (int64_t p = 0; p < pf_matrix_len(&ws->Q, j) && apart; ++p)
            apart = partners[p] == j || mark[partners[p]] < 0;
    }
    for (int32_t k = 0; k < b->count; ++k) mark[b->col[k]] = -1;
    return apart;
}

/* The change of nnz(A) + nnz(G): each member's row goes, and combines into the
 * other rows of its column and into its rows of G. False when a combination would
 * write an entry below nm.tiny times the largest of its row, which pf_eliminate
 * refuses. */
static bool linear_part(PfWorkspace *ws, const Block *b, int64_t *fill)
{
    for (int32_t k = 0; k < b->count; ++k)
    {
        const int32_t j = b->col[k], row = b->row[k];
        const double pivot = pf_ws_coef(ws, row, j);
        const int32_t *rows = pf_matrix_cols(&ws->AT, j);
        const double *a = pf_matrix_vals(&ws->AT, j);
        *fill -= pf_ws_row_len(ws, row);
        for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
        {
            if (rows[p] == row) continue;
            PfWritten written = {PF_INF, 0.0};
            *fill +=
                pf_ws_combine_fill(ws, rows[p], -a[p] / pivot, row, j, &written);
            if (written.smallest < ws->nm.tiny * written.largest) return false;
        }
        if (pf_ws_col_affine_len(ws, j) == 0) continue;
        const PfSubstitution u = pf_live_substitution(ws, j, row, pivot);
        const int64_t affine = pf_ws_affine_fill(ws, &u, ws->nm.tiny);
        if (affine == INT64_MAX) return false;
        *fill += affine;
    }
    return true;
}

/* The most the update of Q can lower its count: the members' own entries go, and
 * each entry of the rows of their rows' columns may cancel. */
static int64_t quadratic_room(const PfWorkspace *ws, const Block *b)
{
    if (ws->Q.rows == 0) return 0;
    int64_t room = 0;
    for (int32_t k = 0; k < b->count; ++k)
    {
        const int32_t *cols = pf_matrix_cols(&ws->A, b->row[k]);
        room += pf_matrix_len(&ws->Q, b->col[k]);
        for (int64_t p = 0; p < pf_ws_row_len(ws, b->row[k]); ++p)
            room += pf_matrix_len(&ws->Q, cols[p]);
    }
    return room;
}

/* The change of nnz(upper triangle of Q): the members' entries go, and their
 * updates, composed in order, change the rest; *bounded says whether the
 * composition keeps the entries of Q within hessian_growth times the largest it
 * combines. */
static PfStatus quadratic_part(PfWorkspace *ws, const Block *b, int64_t *fill,
                               bool *bounded)
{
    *bounded = true;
    if (ws->Q.rows == 0) return PF_OK;
    PfQuadOverlay overlay = {0};
    double largest = 0.0; /* of the members' own entries */
    for (int32_t k = 0; k < b->count && !ws->failed; ++k)
    {
        const int32_t j = b->col[k];
        const double *q = pf_matrix_vals(&ws->Q, j);
        for (int64_t p = 0; p < pf_matrix_len(&ws->Q, j); ++p)
            largest = pf_max(largest, fabs(q[p]));
        *fill -= pf_matrix_len(&ws->Q, j);
        const PfSubstitution u =
            pf_live_substitution(ws, j, b->row[k], pf_ws_coef(ws, b->row[k], j));
        *fill += pf_ws_quad_compose(ws, &u, &overlay);
    }
    largest = pf_max(largest, overlay.largest_read);
    *bounded = overlay.largest <= ws->nm.hessian_growth * largest;
    pf_quad_overlay_free(&overlay);
    return ws->failed ? PF_NO_MEMORY : PF_OK;
}

/* Whether (RT)'D(RT) stays within hessian_growth: max s_k^2, s_k = 1 + sum |e_ik|
 * over the members with a pivot in R whose row holds x_k. The scratch numbers the
 * columns. */
static PfStatus factor_part(PfWorkspace *ws, const Block *b, bool *bounded)
{
    *bounded = true;
    if (ws->R.rows == 0) return PF_OK;
    int32_t *slot = ws->scatter;
    PfDblVec sum = {0};
    PfIntVec cols = {0};
    PfStatus status = PF_OK;
    for (int32_t k = 0; k < b->count && status == PF_OK; ++k)
    {
        const int32_t j = b->col[k], row = b->row[k];
        if (pf_matrix_len(&ws->RT, j) == 0) continue;
        const double pivot = fabs(pf_ws_coef(ws, row, j));
        const int32_t *in_row = pf_matrix_cols(&ws->A, row);
        const double *a = pf_matrix_vals(&ws->A, row);
        for (int64_t p = 0; p < pf_ws_row_len(ws, row) && status == PF_OK; ++p)
        {
            if (in_row[p] == j) continue;
            if (slot[in_row[p]] < 0)
            {
                status = pf_int_push(&cols, in_row[p]);
                if (status == PF_OK) status = pf_dbl_push(&sum, 0.0);
                if (status != PF_OK) break;
                slot[in_row[p]] = (int32_t) (sum.count - 1);
            }
            sum.data[slot[in_row[p]]] += fabs(a[p]) / pivot;
        }
    }
    double spread = 0.0;
    for (int64_t s = 0; s < sum.count; ++s) spread = pf_max(spread, sum.data[s]);
    for (int64_t s = 0; s < cols.count; ++s) slot[cols.data[s]] = -1;
    *bounded = (1.0 + spread) * (1.0 + spread) <= ws->nm.hessian_growth;
    pf_dbl_free(&sum);
    pf_int_free(&cols);
    return status;
}

PfStatus pf_eliminate_block(PfWorkspace *ws, int32_t count, const int32_t *cols,
                            const int32_t *rows, int64_t fill_limit)
{
    const Block b = {count, cols, rows};
    if (count < 1) return PF_REJECTED;
    for (int32_t k = 0; k < count; ++k)
        if (!pf_eliminate_admits(ws, cols[k], rows[k])) return PF_REJECTED;
    int64_t fill = 0;
    if (!independent(ws, &b) || !linear_part(ws, &b, &fill) ||
        fill - quadratic_room(ws, &b) > fill_limit)
        return PF_REJECTED;
    bool bounded;
    PfStatus status = factor_part(ws, &b, &bounded);
    if (status != PF_OK || !bounded) return status != PF_OK ? status : PF_REJECTED;
    status = quadratic_part(ws, &b, &fill, &bounded);
    if (status != PF_OK) return status;
    if (!bounded || fill > fill_limit) return PF_REJECTED;
    for (int32_t k = 0; k < count; ++k)
    {
        status = pf_eliminate_settled(ws, cols[k], rows[k]);
        assert(status != PF_REJECTED); /* independence keeps every precondition */
        if (status == PF_NO_MEMORY) return status;
    }
    return PF_OK;
}
