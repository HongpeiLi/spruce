/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What substitute.c shares with the block elimination (eliminate_block.c): the
 * substitution of the live lines, the precondition of sp_eliminate without its
 * count, and its commit. */

#ifndef SP_SUBSTITUTE_H
#define SP_SUBSTITUTE_H

#include "primitives.h"

/* The substitution of x_j through `row`, whose entry of x_j is `pivot`, from the
 * live lines: the row, and the lines of column j in Q (none without Q) and G. Its
 * arrays are those of the workspace: valid until it changes. */
static inline SpSubstitution sp_live_substitution(const SpWorkspace *ws, int32_t j,
                                                  int32_t row, double pivot)
{
    SpSubstitution u = {0};
    u.j = j;
    u.pivot = pivot;
    u.ne = sp_ws_row_len(ws, row);
    u.col_e = sp_matrix_cols(&ws->A, row);
    u.a = sp_matrix_vals(&ws->A, row);
    u.ng = sp_ws_col_affine_len(ws, j);
    if (u.ng > 0)
    {
        u.row_g = sp_matrix_cols(&ws->GT, j);
        u.g = sp_matrix_vals(&ws->GT, j);
    }
    if (ws->Q.rows == 0) return u;
    u.qjj = sp_ws_quad(ws, j, j);
    u.nq = sp_matrix_len(&ws->Q, j);
    u.col_q = sp_matrix_cols(&ws->Q, j);
    u.q = sp_matrix_vals(&ws->Q, j);
    return u;
}

/* Whether sp_eliminate's precondition holds for x_j and `row`, but for what its
 * count decides (the fill, and the tiny entries of the combinations), and whether
 * nothing of the row would be left: `row` an equality holding x_j, x_j
 * substitutable and implied free (no bound row), its pivot acceptable against the
 * row (sp_substitution_pivot) and against column j. */
bool sp_eliminate_admits(const SpWorkspace *ws, int32_t j, int32_t row);

/* sp_eliminate, x_j implied free, whose count the caller has settled: checks the
 * rest of the precondition again (SP_REJECTED, nothing changed), then records the
 * substitution, which leaves nothing of the row, and applies it. */
SpStatus sp_eliminate_settled(SpWorkspace *ws, int32_t j, int32_t row);

#endif
