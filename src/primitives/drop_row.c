/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* drop_row(i, why): removes a row the remaining problem implies.
 *
 * Record: (i, why). The row's multiplier is zero in the recovered solution: a row
 * implied by the others needs no normal. */

#include "primitives.h"

static PfStatus check_empty(const PfWorkspace *ws, int32_t i)
{
    if (pf_ws_row_len(ws, i) > 0) return PF_REJECTED;
    return pf_le(ws->row_lo[i], 0.0, &ws->nm) && pf_le(0.0, ws->row_hi[i], &ws->nm)
               ? PF_OK
               : PF_INFEASIBLE;
}

static PfStatus check_redundant(const PfWorkspace *ws, int32_t i)
{
    const bool lower = !pf_finite(ws->row_lo[i]) ||
                       pf_ge(pf_ws_min_activity(ws, i), ws->row_lo[i], &ws->nm);
    const bool upper = !pf_finite(ws->row_hi[i]) ||
                       pf_le(pf_ws_max_activity(ws, i), ws->row_hi[i], &ws->nm);
    return lower && upper ? PF_OK : PF_REJECTED;
}

/* Row i is ratio * row p and the sides of p, scaled, lie within those of i. */
static PfStatus check_parallel(const PfWorkspace *ws, int32_t i, int32_t p,
                               double ratio)
{
    if (p < 0 || p >= ws->m || p == i || !pf_ws_row_live(ws, p) || ratio == 0.0 ||
        !pf_finite(ratio) || pf_ws_row_len(ws, i) != pf_ws_row_len(ws, p))
        return PF_REJECTED;
    const int32_t *ci = pf_matrix_cols(&ws->A, i), *cp = pf_matrix_cols(&ws->A, p);
    const double *vi = pf_matrix_vals(&ws->A, i), *vp = pf_matrix_vals(&ws->A, p);
    for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
        if (ci[k] != cp[k] || !pf_proportional(vi[k], ratio, vp[k], &ws->nm))
            return PF_REJECTED;
    const double lo = ratio * (ratio > 0.0 ? ws->row_lo[p] : ws->row_hi[p]);
    const double hi = ratio * (ratio > 0.0 ? ws->row_hi[p] : ws->row_lo[p]);
    const bool lower =
        !pf_finite(ws->row_lo[i]) || pf_ge(lo, ws->row_lo[i], &ws->nm);
    const bool upper =
        !pf_finite(ws->row_hi[i]) || pf_le(hi, ws->row_hi[i], &ws->nm);
    return lower && upper ? PF_OK : PF_REJECTED;
}

PfStatus pf_drop_row(PfWorkspace *ws, int32_t i, PfDropReason why, int32_t proof,
                     double ratio)
{
    if (i < 0 || i >= ws->m || !pf_ws_row_live(ws, i)) return PF_REJECTED;
    const PfStatus status = why == PF_DROP_EMPTY ? check_empty(ws, i)
                            : why == PF_DROP_REDUNDANT
                                ? check_redundant(ws, i)
                                : check_parallel(ws, i, proof, ratio);
    if (status != PF_OK) return status;
    pf_tape_begin(ws->tape, PF_REC_DROP_ROW);
    pf_tape_push(ws->tape, i, (double) why);
    pf_tape_end(ws->tape);
    pf_ws_remove_rows(ws, &i, 1);
    return PF_OK;
}

PfStatus pf_prove_infeasible_row(const PfWorkspace *ws, int32_t i)
{
    if (i < 0 || i >= ws->m || !pf_ws_row_live(ws, i)) return PF_REJECTED;
    return pf_gt(pf_ws_min_activity(ws, i), ws->row_hi[i], &ws->nm) ||
                   pf_lt(pf_ws_max_activity(ws, i), ws->row_lo[i], &ws->nm)
               ? PF_INFEASIBLE
               : PF_REJECTED;
}

static void undo_multiplier(const PfRecord *record, PfRecoverState *s)
{
    s->y[record->idx[0]] = 0.0;
}

const PfRecordOps pf_drop_row_ops = {"drop_row",
                                     PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS |
                                         PF_CAN_RAY,
                                     NULL,
                                     undo_multiplier,
                                     undo_multiplier,
                                     NULL};
