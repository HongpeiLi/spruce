/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Doubleton equations (PSLP's DtonsEq): equality rows a_p x_p + a_q x_q = b.
 *
 * One of the columns is substituted through the row (pf_substitute): its bounds move
 * to the other column and the row disappears. The eliminated column must be
 * substitutable and pass the pivot and growth tests of the primitive. Among those,
 * the column with fewer entries goes: its fill is its entries in rows without the
 * other column, and since the rows the two columns share count for both, the
 * shorter column always fills less (a singleton column fills nothing). Ties go to
 * the larger pivot, then to the lower column, whatever the order of the row's
 * entries. A column of Q takes its quadratic terms to the other column, with a fill
 * limit of zero (design §8): if the primitive refuses it, a second plan offers the
 * other column, which a committed first plan leaves without its row.
 *
 * Candidates: rows whose size, sides or coefficients changed. A doubleton whose two
 * columns are not substitutable is tried again when the row changes. */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_doubleton_equations != 0.0;
}

/* Whether pf_substitute accepts x_j, with coefficient a, against the other
 * coefficient of the row. */
static bool eligible(const PfWorkspace *ws, int32_t j, double a, double other)
{
    if (!pf_col_substitutable(ws->col_tag[j]) ||
        fabs(a) < ws->nm.pivot * pf_max(fabs(a), fabs(other)))
        return false;
    const bool received =
        pf_ws_col_len(ws, j) > 1 || pf_col_quadratic(ws->col_tag[j]);
    return !received || fabs(other) <= ws->nm.growth * fabs(a);
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!pf_ws_row_live(ws, i) || pf_ws_row_len(ws, i) != 2 ||
            !(ws->row_tag[i] & PF_ROW_EQ) || !pf_finite(ws->row_lo[i]))
            continue;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        const double *vals = pf_matrix_vals(&ws->A, i);
        const bool first_ok = eligible(ws, cols[0], vals[0], vals[1]);
        const bool second_ok = eligible(ws, cols[1], vals[1], vals[0]);
        if (!first_ok && !second_ok) continue;
        const int64_t first_len = pf_ws_col_len(ws, cols[0]);
        const int64_t second_len = pf_ws_col_len(ws, cols[1]);
        const double first_pivot = fabs(vals[0]), second_pivot = fabs(vals[1]);
        const bool first =
            first_ok && (!second_ok || first_len < second_len ||
                         (first_len == second_len &&
                          (first_pivot > second_pivot ||
                           (first_pivot == second_pivot && cols[0] < cols[1]))));
        const int32_t j = first ? cols[0] : cols[1];
        pf_plan_substitute(ctx->plans, j, i, 0);
        if ((ws->col_tag[j] & PF_COL_IN_Q) && (first ? second_ok : first_ok))
            pf_plan_substitute(ctx->plans, first ? cols[1] : cols[0], i, 0);
    }
}

const PfRule pf_rule_doubleton_equations = {
    "doubleton_equations", PF_FAST,
    PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_SIDES) | PF_CHANGE(PF_ROW_COEFS),
    enabled, find};
