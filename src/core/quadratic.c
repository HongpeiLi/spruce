/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance of Q under a substitution x_j = e_0 + e'x (design §6.5, §7):
 *
 *     Q += e q' + q e' + qjj e e',
 *
 * with q column j of Q off the diagonal. Entry (k, l) changes by e_k q_l + q_k e_l
 * + qjj e_k e_l, so only the pairs with k in supp(e) and l in supp(e) ∪ supp(q)
 * change. Each pair is visited once, from row k of Q, which is scattered into the
 * position map: the pairs of supp(e) x supp(e) from the earlier of their two columns
 * in e, the others from their column in e. The twin of each changed entry, in row l,
 * follows in constant time. Counting the fill and applying the update walk the same
 * pairs with the same arithmetic, so the count is exact. */

#include "maintain.h"

/* Prepares the scratch: qe[t], the entry of q in the column of e's entry t; eq, the
 * entries of e with a nonzero qe; only, the entries of q whose column e lacks. One
 * pass over q through the position map. */
static PfStatus prepare(PfWorkspace *ws, const PfQuadUpdate *u)
{
    if (pf_dbl_reserve(&ws->quad_qe, u->ne) != PF_OK ||
        pf_int_reserve(&ws->quad_eq, u->ne) != PF_OK ||
        pf_int_reserve(&ws->quad_only, u->nq) != PF_OK)
        return PF_NO_MEMORY;
    int32_t *map = ws->scatter;
    double *qe = ws->quad_qe.data;
    ws->quad_eq.count = ws->quad_only.count = 0;
    for (int64_t s = 0; s < u->nq; ++s)
        if (u->col_q[s] != u->j) map[u->col_q[s]] = (int32_t) s;
    for (int64_t t = 0; t < u->ne; ++t)
    {
        const int32_t k = u->col_e[t], at = k == u->j ? -1 : map[k];
        qe[t] = at >= 0 ? u->q[at] : 0.0;
        if (at >= 0)
        {
            ws->quad_eq.data[ws->quad_eq.count++] = (int32_t) t;
            map[k] = -2; /* in e */
        }
    }
    for (int64_t s = 0; s < u->nq; ++s)
    {
        const int32_t l = u->col_q[s];
        if (l == u->j) continue;
        if (map[l] != -2) ws->quad_only.data[ws->quad_only.count++] = (int32_t) s;
        map[l] = -1;
    }
    return PF_OK;
}

/* Marks that column k's entries of Q changed, and keeps its tag. */
static void quad_changed(PfWorkspace *ws, int32_t k)
{
    if (pf_matrix_len(&ws->Q, k) > 0)
        ws->col_tag[k] |= PF_COL_IN_Q;
    else
        ws->col_tag[k] &= (PfColTag) ~PF_COL_IN_Q;
    pf_changes_emit(&ws->changes, PF_COL_LOCKS, k);
}

/* Pair (k, l), with row k of Q scattered: the entry, absent or at offset map[l],
 * changes by the terms t1 + t2 + t3 and is removed if the sum cancels to within
 * `cancellation` of its terms. Returns the change of the number of entries of the
 * upper triangle; writes only with `apply`. */
static int32_t pair(PfWorkspace *ws, int32_t k, int32_t l, double t1, double t2,
                    double t3, bool apply)
{
    if (t1 == 0.0 && t2 == 0.0 && t3 == 0.0) return 0;
    PfMatrix *Q = &ws->Q;
    int32_t *map = ws->scatter;
    const int32_t at = map[l];
    const double old = at >= 0 ? Q->val[Q->span[k].start + at] : 0.0;
    PfAcc acc = pf_acc(old);
    pf_acc_add(&acc, t1);
    pf_acc_add(&acc, t2);
    pf_acc_add(&acc, t3);
    const double value = pf_acc_value(&acc, &ws->nm);
    if (value == old) return 0;
    const int32_t fill = (value != 0.0) - (old != 0.0);
    if (!apply) return fill;
    if (value == 0.0)
    {
        map[Q->col[Q->span[k].end - 1]] = at;
        map[l] = -1;
        pf_matrix_remove(Q, Q, k, Q->span[k].start + at);
    }
    else if (at >= 0)
        pf_matrix_update(Q, Q, Q->span[k].start + at, value);
    else if (pf_matrix_insert(Q, Q, k, l, value) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return 0;
    }
    else
        map[l] = (int32_t) (pf_matrix_len(Q, k) - 1);
    quad_changed(ws, k);
    if (l != k) quad_changed(ws, l);
    return fill;
}

/* The pairs of row k, the column of e's entry t: those of supp(e) from t on (only
 * the entries with a q when neither qjj nor q_k contributes), then those of q
 * outside e. */
static int64_t walk_row(PfWorkspace *ws, const PfQuadUpdate *u, int64_t t,
                        bool apply)
{
    const double *qe = ws->quad_qe.data;
    const int32_t k = u->col_e[t];
    const double ek = -u->a[t] / u->pivot, qk = qe[t];
    int64_t fill = 0;
    if (u->qjj != 0.0 || qk != 0.0)
        for (int64_t s = t; s < u->ne; ++s)
        {
            if (u->col_e[s] == u->j) continue;
            const double el = -u->a[s] / u->pivot;
            fill += pair(ws, k, u->col_e[s], ek * qe[s], qk * el, u->qjj * ek * el,
                         apply);
        }
    else
        for (int64_t r = 0; r < ws->quad_eq.count; ++r)
        {
            const int64_t s = ws->quad_eq.data[r];
            if (s > t) fill += pair(ws, k, u->col_e[s], ek * qe[s], 0.0, 0.0, apply);
        }
    for (int64_t r = 0; r < ws->quad_only.count; ++r)
    {
        const int64_t s = ws->quad_only.data[r];
        fill += pair(ws, k, u->col_q[s], ek * u->q[s], 0.0, 0.0, apply);
    }
    return fill;
}

/* Walks the rows of supp(e). Counting, it stops once the change is sure to exceed
 * `budget`: each pair still to come removes at most one entry, one of the rows still
 * to come. */
static int64_t walk(PfWorkspace *ws, const PfQuadUpdate *u, bool apply,
                    int64_t budget)
{
    if (prepare(ws, u) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return apply ? 0 : budget + 1;
    }
    int64_t fill = 0, rest = 0;
    for (int64_t t = 0; !apply && t < u->ne; ++t)
        if (u->col_e[t] != u->j) rest += pf_matrix_len(&ws->Q, u->col_e[t]);
    for (int64_t t = 0; t < u->ne; ++t)
    {
        const int32_t k = u->col_e[t];
        if (k == u->j) continue;
        rest -= pf_matrix_len(&ws->Q, k);
        pf_matrix_scatter(&ws->Q, k, ws->scatter);
        fill += walk_row(ws, u, t, apply);
        pf_matrix_gather(&ws->Q, k, ws->scatter);
        if (!apply && fill - rest > budget) return fill - rest;
    }
    return fill;
}

int64_t pf_ws_quad_fill(PfWorkspace *ws, const PfQuadUpdate *u, int64_t budget)
{
    if (ws->Q.rows == 0 || (u->qjj == 0.0 && u->nq == 0)) return 0;
    return walk(ws, u, false, budget);
}

void pf_ws_update_quad(PfWorkspace *ws, const PfQuadUpdate *u)
{
    if (ws->Q.rows == 0 || (u->qjj == 0.0 && u->nq == 0)) return;
    walk(ws, u, true, 0);
}
