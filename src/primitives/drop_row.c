/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* drop_row(i, why, proof): removes a row the remaining problem implies.
 *
 * Record: (i, why). The row's multiplier is zero in the recovered solution: a row
 * implied by the others needs no normal. A REDUNDANT row is judged on its extent
 * (design §6.8): the bounds of its box columns and the supports of its slices,
 * facts about the cones, which stay; nothing in it comes from another row. The same
 * holds for certificates and rays: y_i = 0 leaves A'y + z and the support value as
 * they are, and a direction that the remaining rows allow keeps the rows they imply.
 *
 * A DEPENDENT row d is the combination sum_k w_k row k of equality rows, up to a
 * residual r = row d - sum_k w_k row k of at most `dependency` times the largest
 * term of the combination in any column, and its sides hold sum_k w_k b_k up to
 * `dependency` times the largest of 1 and the terms of that sum. A point that
 * meets the remaining rows within e_k meets row d within
 *
 *     sum_k |w_k| e_k + |r'x| + the disagreement of the right-hand sides,
 *
 * so a weight multiplies the error of its row, and weights beyond nm.weight (1e3)
 * are refused: a solver's residual of 1e-9 then costs the dropped row at most
 * 1e-6 per row of its proof. v1 saw recovered residuals grow with weights in the
 * hundreds, where an order of rows that kept nearly dependent rows produced them;
 * in model order they are mostly +-1, and at most 6 on the corpora. */

#include "primitives.h"

#include <stdlib.h>

static SpStatus check_empty(const SpWorkspace *ws, int32_t i)
{
    if (sp_ws_row_len(ws, i) > 0) return SP_REJECTED;
    return sp_le(ws->row_lo[i], 0.0, &ws->nm) && sp_le(0.0, ws->row_hi[i], &ws->nm)
               ? SP_OK
               : SP_INFEASIBLE;
}

static SpStatus check_redundant(const SpWorkspace *ws, int32_t i)
{
    const bool lower = !sp_finite(ws->row_lo[i]) ||
                       sp_ge(sp_extent_min(ws, i), ws->row_lo[i], &ws->nm);
    const bool upper = !sp_finite(ws->row_hi[i]) ||
                       sp_le(sp_extent_max(ws, i), ws->row_hi[i], &ws->nm);
    return lower && upper ? SP_OK : SP_REJECTED;
}

/* Row i is ratio * row p and the sides of p, scaled, lie within those of i. */
static SpStatus check_parallel(const SpWorkspace *ws, int32_t i,
                               const SpCombination *proof)
{
    if (!proof || proof->count != 1) return SP_REJECTED;
    const int32_t p = proof->row[0];
    const double ratio = proof->weight[0];
    if (p < 0 || p >= ws->m || p == i || !sp_ws_row_live(ws, p) ||
        !sp_matrix_multiple(&ws->A, i, p, ratio, ws->scatter, &ws->nm))
        return SP_REJECTED;
    const double lo = ratio * (ratio > 0.0 ? ws->row_lo[p] : ws->row_hi[p]);
    const double hi = ratio * (ratio > 0.0 ? ws->row_hi[p] : ws->row_lo[p]);
    const bool lower =
        !sp_finite(ws->row_lo[i]) || sp_ge(lo, ws->row_lo[i], &ws->nm);
    const bool upper =
        !sp_finite(ws->row_hi[i]) || sp_le(hi, ws->row_hi[i], &ws->nm);
    return lower && upper ? SP_OK : SP_REJECTED;
}

/* A combination of rows summed by column: the value and the magnitude of the
 * terms of each column it touches. */
typedef struct
{
    int32_t *slot; /* the workspace's position map: column -> its sums */
    int32_t *col;  /* per sum: its column, to clear the map */
    double *sum, *terms;
    int32_t used;
} Sums;

static void add_row(Sums *s, const SpWorkspace *ws, int32_t row, double weight)
{
    const int32_t *cols = sp_matrix_cols(&ws->A, row);
    const double *vals = sp_matrix_vals(&ws->A, row);
    for (int64_t k = 0; k < sp_ws_row_len(ws, row); ++k)
    {
        int32_t t = s->slot[cols[k]];
        if (t < 0)
        {
            t = s->used++;
            s->slot[cols[k]] = t;
            s->col[t] = cols[k];
            s->sum[t] = s->terms[t] = 0.0;
        }
        const double term = weight * vals[k];
        s->sum[t] += term;
        s->terms[t] += fabs(term);
    }
}

/* Whether row i - sum_k w_k row k vanishes: its largest entry is at most
 * `dependency` times the largest term in any column. `size`, the sum of the
 * lengths of the rows, bounds the number of columns. */
static SpStatus combination_vanishes(const SpWorkspace *ws, int32_t i,
                                     const SpCombination *proof, int64_t size)
{
    const size_t room = (size_t) (size > 0 ? size : 1);
    Sums s = {ws->scatter, malloc(room * sizeof(int32_t)),
              malloc(room * sizeof(double)), malloc(room * sizeof(double)), 0};
    SpStatus status = SP_NO_MEMORY;
    if (s.col && s.sum && s.terms)
    {
        add_row(&s, ws, i, 1.0);
        for (int32_t k = 0; k < proof->count; ++k)
            add_row(&s, ws, proof->row[k], -proof->weight[k]);
        double residual = 0.0, scale = 0.0;
        for (int32_t t = 0; t < s.used; ++t)
        {
            residual = sp_max(residual, fabs(s.sum[t]));
            scale = sp_max(scale, s.terms[t]);
            s.slot[s.col[t]] = -1;
        }
        status = residual <= ws->nm.dependency * scale ? SP_OK : SP_REJECTED;
    }
    free(s.col);
    free(s.sum);
    free(s.terms);
    return status;
}

/* Row i is sum_k w_k row r_k, over live equality rows r_k other than i with
 * |w_k| <= nm.weight, and its sides hold sum_k w_k b_k. */
static SpStatus check_dependent(const SpWorkspace *ws, int32_t i,
                                const SpCombination *proof)
{
    const SpNumerics *nm = &ws->nm;
    if (!proof || proof->count < 1) return SP_REJECTED;
    int64_t size = sp_ws_row_len(ws, i);
    double rhs = 0.0, terms = 0.0;
    for (int32_t k = 0; k < proof->count; ++k)
    {
        const int32_t r = proof->row[k];
        const double w = proof->weight[k];
        if (r < 0 || r >= ws->m || r == i || !sp_ws_row_live(ws, r) ||
            !(ws->row_tag[r] & SP_ROW_EQ) || !sp_finite(ws->row_lo[r]) ||
            !(fabs(w) <= nm->weight))
            return SP_REJECTED;
        rhs += w * ws->row_lo[r];
        terms += fabs(w * ws->row_lo[r]);
        size += sp_ws_row_len(ws, r);
    }
    const double slack = nm->dependency * sp_max(1.0, terms);
    if ((sp_finite(ws->row_lo[i]) && rhs < ws->row_lo[i] - slack) ||
        (sp_finite(ws->row_hi[i]) && rhs > ws->row_hi[i] + slack))
        return SP_REJECTED;
    return combination_vanishes(ws, i, proof, size);
}

SpStatus sp_drop_row(SpWorkspace *ws, int32_t i, SpDropReason why,
                     const SpCombination *proof)
{
    if (i < 0 || i >= ws->m || !sp_ws_row_live(ws, i)) return SP_REJECTED;
    SpStatus status = SP_REJECTED;
    switch (why)
    {
        case SP_DROP_EMPTY:
            status = check_empty(ws, i);
            break;
        case SP_DROP_REDUNDANT:
            status = check_redundant(ws, i);
            break;
        case SP_DROP_PARALLEL:
            status = check_parallel(ws, i, proof);
            break;
        case SP_DROP_DEPENDENT:
            status = check_dependent(ws, i, proof);
            break;
    }
    if (status != SP_OK) return status;
    sp_tape_begin(ws->tape, SP_REC_DROP_ROW);
    sp_tape_push(ws->tape, i, (double) why);
    sp_tape_end(ws->tape);
    sp_ws_remove_row(ws, i);
    return SP_OK;
}

/* Row r of G, with e_r in K_k*: g_r'x + h_r >= 0 on the cone, which its extent
 * cannot meet. */
static SpStatus prove_infeasible_affine(const SpWorkspace *ws, int32_t r)
{
    if (r >= ws->G.rows || !sp_ws_affine_live(ws, r) || !sp_support_unit(ws, r))
        return SP_REJECTED;
    return sp_lt(sp_affine_extent_max(ws, r), sp_affine_side(ws, r), &ws->nm)
               ? SP_INFEASIBLE
               : SP_REJECTED;
}

SpStatus sp_prove_infeasible_row(const SpWorkspace *ws, int32_t i)
{
    if (i <= -2) return prove_infeasible_affine(ws, -2 - i);
    if (i < 0 || i >= ws->m || !sp_ws_row_live(ws, i)) return SP_REJECTED;
    return sp_gt(sp_extent_min(ws, i), ws->row_hi[i], &ws->nm) ||
                   sp_lt(sp_extent_max(ws, i), ws->row_lo[i], &ws->nm)
               ? SP_INFEASIBLE
               : SP_REJECTED;
}

static void undo_multiplier(const SpRecord *record, SpRecoverState *s)
{
    s->y[record->idx[0]] = 0.0;
}

const SpRecordOps sp_drop_row_ops = {"drop_row",
                                     SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS |
                                         SP_CAN_RAY,
                                     NULL,
                                     undo_multiplier,
                                     undo_multiplier,
                                     NULL};
