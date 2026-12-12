/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What substitute.c shares with the block elimination (eliminate_block.c): the
 * substitution of the live lines, the precondition of pf_eliminate without its
 * count, and its commit. */

#ifndef PF_SUBSTITUTE_H
#define PF_SUBSTITUTE_H

#include "primitives.h"

/* The substitution of x_j through `row`, whose entry of x_j is `pivot`, from the
 * live lines: the row, and the lines of column j in Q (none without Q) and G. Its
 * arrays are those of the workspace: valid until it changes. */
static inline PfSubstitution pf_live_substitution(const PfWorkspace *ws, int32_t j,
                                                  int32_t row, double pivot)
{
    PfSubstitution u = {0};
    u.j = j;
    u.pivot = pivot;
    u.ne = pf_ws_row_len(ws, row);
    u.col_e = pf_matrix_cols(&ws->A, row);
    u.a = pf_matrix_vals(&ws->A, row);
    u.ng = pf_ws_col_affine_len(ws, j);
    if (u.ng > 0)
    {
        u.row_g = pf_matrix_cols(&ws->GT, j);
        u.g = pf_matrix_vals(&ws->GT, j);
    }
    if (ws->Q.rows == 0) return u;
    u.qjj = pf_ws_quad(ws, j, j);
    u.nq = pf_matrix_len(&ws->Q, j);
    u.col_q = pf_matrix_cols(&ws->Q, j);
    u.q = pf_matrix_vals(&ws->Q, j);
    return u;
}

/* Whether pf_eliminate's precondition holds for x_j and `row`, but for what its
 * count decides (the fill, and the tiny entries of the combinations), and whether
 * nothing of the row would be left: `row` an equality holding x_j, x_j
 * substitutable and implied free (no bound row), its pivot acceptable against the
 * row (pf_substitution_pivot) and against column j. */
bool pf_eliminate_admits(const PfWorkspace *ws, int32_t j, int32_t row);

/* pf_eliminate, x_j implied free, whose count the caller has settled: checks the
 * rest of the precondition again (PF_REJECTED, nothing changed), then records the
 * substitution, which leaves nothing of the row, and applies it. */
PfStatus pf_eliminate_settled(PfWorkspace *ws, int32_t j, int32_t row);

#endif
