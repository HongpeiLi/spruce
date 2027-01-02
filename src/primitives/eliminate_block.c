/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* eliminate_block(members, fill_limit): eliminates the pivot columns of several
 * equality rows as one decision. Member k is column cols[k] and row rows[k], which
 * sp_eliminate(cols[k], rows[k]) would take on its own, x_j implied free so that
 * nothing of the row is left: a block keeps no bound rows.
 *
 * A block is for eliminations that grow the problem one at a time and shrink it
 * together: each puts the other columns of its row into Q as a clique, and the
 * cliques of rows that share columns overlap. Single steps, in any order, grow the
 * problem on the way, and a plan of single steps that stops halfway leaves it
 * grown. The block decides everything before it writes anything.
 *
 * Independence: no row of a pivot column, in A or in G, holds another pivot column,
 * and no two pivot columns share an entry of Q. A member then reads nothing another
 * writes before its turn (its row, the rows of its column with their activities and
 * the bounds of their columns, its entries of Q, R and G, its cost), so its
 * precondition, checked once on the workspace as it is, still holds at its turn.
 * The count of the whole block is exact, the updates of Q composed in an overlay
 * with the arithmetic of the commit, and the composition must keep the Hessian
 * within nm.hessian_growth as each member does alone. The commit applies the
 * members in order through sp_eliminate's commit, one substitution record each,
 * which recovery inverts as it would single steps. */

#include "substitute.h"

#include <assert.h>

typedef struct
{
    int32_t count;
    const int32_t *col, *row;
} Block;

static void clear_rows(SpWorkspace *ws, const SpMatrix *T, int32_t j)
{
    const int32_t *rows = sp_matrix_cols(T, j);
    for (int64_t p = 0; p < sp_matrix_len(T, j); ++p) ws->scatter[rows[p]] = -1;
}

/* Whether the lines of the pivot columns in T, A' or G', are disjoint: no row of A,
 * or of G, holds two pivot columns. Marks through the scratch, cleared again. */
static bool rows_disjoint(SpWorkspace *ws, const SpMatrix *T, const Block *b)
{
    int32_t *mark = ws->scatter;
    bool disjoint = true;
    int32_t marked = 0;
    for (; marked < b->count && disjoint; ++marked)
    {
        const int32_t j = b->col[marked];
        const int32_t *rows = sp_matrix_cols(T, j);
        for (int64_t p = 0; p < sp_matrix_len(T, j) && disjoint; ++p)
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
static bool independent(SpWorkspace *ws, const Block *b)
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
        const int32_t *partners = sp_matrix_cols(&ws->Q, j);
        for (int64_t p = 0; p < sp_matrix_len(&ws->Q, j) && apart; ++p)
            apart = partners[p] == j || mark[partners[p]] < 0;
    }
    for (int32_t k = 0; k < b->count; ++k) mark[b->col[k]] = -1;
    return apart;
}

/* The change of nnz(A) + nnz(G): each member's row goes, and combines into the
 * other rows of its column and into its rows of G. False when a combination would
 * write an entry below nm.tiny times the largest of its row, or when a member would
 * add entries to the rows of G, which sp_eliminate refuses. */
static bool linear_part(SpWorkspace *ws, const Block *b, int64_t *fill)
{
    for (int32_t k = 0; k < b->count; ++k)
    {
        const int32_t j = b->col[k], row = b->row[k];
        const double pivot = sp_ws_coef(ws, row, j);
        *fill -= sp_ws_row_len(ws, row);
        const int64_t combined = sp_ws_plan_rows(
            ws, row, j, pivot, sp_ws_col_len(ws, j), sp_matrix_cols(&ws->AT, j),
            sp_matrix_vals(&ws->AT, j), row, ws->nm.tiny);
        if (combined == INT64_MAX) return false;
        *fill += combined;
        if (sp_ws_col_affine_len(ws, j) == 0) continue;
        const SpSubstitution u = sp_live_substitution(ws, j, row, pivot);
        const int64_t affine = sp_ws_affine_fill(ws, &u, ws->nm.tiny);
        if (affine > 0) return false; /* INT64_MAX for a tiny entry */
        *fill += affine;
    }
    return true;
}

/* The most the update of Q can lower its count: the members' own entries go, and
 * each entry of the rows of their rows' columns may cancel. */
static int64_t quadratic_room(const SpWorkspace *ws, const Block *b)
{
    if (ws->Q.rows == 0) return 0;
    int64_t room = 0;
    for (int32_t k = 0; k < b->count; ++k)
    {
        const int32_t *cols = sp_matrix_cols(&ws->A, b->row[k]);
        room += sp_matrix_len(&ws->Q, b->col[k]);
        for (int64_t p = 0; p < sp_ws_row_len(ws, b->row[k]); ++p)
            room += sp_matrix_len(&ws->Q, cols[p]);
    }
    return room;
}

/* The change of nnz(upper triangle of Q): the members' entries go, and their
 * updates, composed in order, change the rest; *bounded says whether the
 * composition keeps the entries of Q within hessian_growth times the largest it
 * combines. */
static SpStatus quadratic_part(SpWorkspace *ws, const Block *b, int64_t *fill,
                               bool *bounded)
{
    *bounded = true;
    if (ws->Q.rows == 0) return SP_OK;
    SpQuadOverlay overlay = {0};
    double largest = 0.0; /* of the members' own entries */
    for (int32_t k = 0; k < b->count && !ws->failed; ++k)
    {
        const int32_t j = b->col[k];
        const double *q = sp_matrix_vals(&ws->Q, j);
        for (int64_t p = 0; p < sp_matrix_len(&ws->Q, j); ++p)
            largest = sp_max(largest, fabs(q[p]));
        *fill -= sp_matrix_len(&ws->Q, j);
        const SpSubstitution u =
            sp_live_substitution(ws, j, b->row[k], sp_ws_coef(ws, b->row[k], j));
        *fill += sp_ws_quad_compose(ws, &u, &overlay);
    }
    largest = sp_max(largest, overlay.largest_read);
    *bounded = overlay.largest <= ws->nm.hessian_growth * largest;
    sp_quad_overlay_free(&overlay);
    return ws->failed ? SP_NO_MEMORY : SP_OK;
}

/* Whether (RT)'D(RT) stays within hessian_growth: max s_k^2, s_k = 1 + sum |e_ik|
 * over the members with a pivot in R whose row holds x_k. The scratch numbers the
 * columns. */
static SpStatus factor_part(SpWorkspace *ws, const Block *b, bool *bounded)
{
    *bounded = true;
    if (ws->R.rows == 0) return SP_OK;
    int32_t *slot = ws->scatter;
    SpDblVec sum = {0};
    SpIntVec cols = {0};
    SpStatus status = SP_OK;
    for (int32_t k = 0; k < b->count && status == SP_OK; ++k)
    {
        const int32_t j = b->col[k], row = b->row[k];
        if (sp_matrix_len(&ws->RT, j) == 0) continue;
        const double pivot = fabs(sp_ws_coef(ws, row, j));
        const int32_t *in_row = sp_matrix_cols(&ws->A, row);
        const double *a = sp_matrix_vals(&ws->A, row);
        for (int64_t p = 0; p < sp_ws_row_len(ws, row) && status == SP_OK; ++p)
        {
            if (in_row[p] == j) continue;
            if (slot[in_row[p]] < 0)
            {
                status = sp_int_push(&cols, in_row[p]);
                if (status == SP_OK) status = sp_dbl_push(&sum, 0.0);
                if (status != SP_OK) break;
                slot[in_row[p]] = (int32_t) (sum.count - 1);
            }
            sum.data[slot[in_row[p]]] += fabs(a[p]) / pivot;
        }
    }
    double spread = 0.0;
    for (int64_t s = 0; s < sum.count; ++s) spread = sp_max(spread, sum.data[s]);
    for (int64_t s = 0; s < cols.count; ++s) slot[cols.data[s]] = -1;
    *bounded = (1.0 + spread) * (1.0 + spread) <= ws->nm.hessian_growth;
    sp_dbl_free(&sum);
    sp_int_free(&cols);
    return status;
}

SpStatus sp_eliminate_block(SpWorkspace *ws, int32_t count, const int32_t *cols,
                            const int32_t *rows, int64_t fill_limit)
{
    const Block b = {count, cols, rows};
    if (count < 1) return SP_REJECTED;
    for (int32_t k = 0; k < count; ++k)
        if (!sp_eliminate_admits(ws, cols[k], rows[k])) return SP_REJECTED;
    int64_t fill = 0;
    if (!independent(ws, &b) || !linear_part(ws, &b, &fill) ||
        fill - quadratic_room(ws, &b) > fill_limit)
        return SP_REJECTED;
    bool bounded;
    SpStatus status = factor_part(ws, &b, &bounded);
    if (status != SP_OK || !bounded) return status != SP_OK ? status : SP_REJECTED;
    status = quadratic_part(ws, &b, &fill, &bounded);
    if (status != SP_OK) return status;
    if (!bounded || fill > fill_limit) return SP_REJECTED;
    for (int32_t k = 0; k < count; ++k)
    {
        status = sp_eliminate_settled(ws, cols[k], rows[k]);
        assert(status != SP_REJECTED); /* independence keeps every precondition */
        if (status == SP_NO_MEMORY) return status;
    }
    return SP_OK;
}
