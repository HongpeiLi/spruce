/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance of the quadratic terms under a substitution x_j = e_0 + e'x
 * (design §6.5, §7).
 *
 * Q += e q' + q e' + qjj e e', with q column j of Q off the diagonal. Entry (k, l)
 * changes by e_k q_l + q_k e_l + qjj e_k e_l, so only the pairs with k in supp(e)
 * and l in supp(e) ∪ supp(q) change. Each pair is visited once, from row k of Q,
 * which is scattered into the position map: the pairs of supp(e) x supp(e) from the
 * earlier of their two columns in e, the others from their column in e. The twin of
 * each changed entry, in row l, follows in constant time. Counting the fill and
 * applying the update walk the same pairs with the same arithmetic, so the count is
 * exact. Composing several substitutions (pf_ws_quad_compose) walks the same pairs
 * once more with the same arithmetic, into an overlay that holds the entries they
 * change, so that a block of substitutions is counted exactly before any is
 * applied.
 *
 * R += r e' and h_R += e_0 r, with r column j of R: each row of R that holds x_j
 * combines with the row of the substitution, as the rows of A do. Fill in R is not
 * counted (design §8). */

#include "maintain.h"

#include <string.h>

/* Prepares the scratch: qe[t], the entry of q in the column of e's entry t; eq, the
 * entries of e with a nonzero qe; only, the entries of q whose column e lacks. One
 * pass over q through the position map. */
static PfStatus prepare(PfWorkspace *ws, const PfSubstitution *u)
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

/* ---- The overlay of a composition ---------------------------------------- */

static uint64_t hash_key(int64_t key)
{
    const uint64_t h = (uint64_t) key * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}

/* The slot of `key`, or the free slot where it goes. */
static int64_t slot_of(const PfQuadOverlay *o, int64_t key)
{
    const uint64_t mask = (uint64_t) o->capacity - 1;
    uint64_t s = hash_key(key) & mask;
    while (o->key[s] >= 0 && o->key[s] != key) s = (s + 1) & mask;
    return (int64_t) s;
}

/* Room for one more entry, at most half the slots taken; false when memory runs
 * out, the overlay as it was. */
static bool overlay_room(PfQuadOverlay *o)
{
    if (2 * (o->count + 1) <= o->capacity) return true;
    PfQuadOverlay grown = *o;
    grown.capacity = o->capacity > 0 ? 2 * o->capacity : 1024;
    const size_t slots = (size_t) grown.capacity;
    grown.key = malloc(slots * sizeof(int64_t));
    grown.value = malloc(slots * sizeof(double));
    grown.magnitude = malloc(slots * sizeof(double));
    if (!grown.key || !grown.value || !grown.magnitude)
    {
        free(grown.key);
        free(grown.value);
        free(grown.magnitude);
        return false;
    }
    memset(grown.key, 0xff, slots * sizeof(int64_t)); /* -1: free */
    for (int64_t s = 0; s < o->capacity; ++s)
        if (o->key[s] >= 0)
        {
            const int64_t at = slot_of(&grown, o->key[s]);
            grown.key[at] = o->key[s];
            grown.value[at] = o->value[s];
            grown.magnitude[at] = o->magnitude[s];
        }
    pf_quad_overlay_free(o);
    *o = grown;
    return true;
}

void pf_quad_overlay_free(PfQuadOverlay *o)
{
    free(o->key);
    free(o->value);
    free(o->magnitude);
    memset(o, 0, sizeof(*o));
}

/* Pair (k, l) of a composition, with row k of Q scattered: as pair() below, on the
 * value the overlay holds, or, before the first substitution that changes it, on
 * the entry of Q. Adds the magnitudes of the terms to the entry's. */
static int32_t compose_pair(PfWorkspace *ws, PfQuadOverlay *o, int32_t k, int32_t l,
                            double t1, double t2, double t3)
{
    if (!overlay_room(o))
    {
        ws->failed = PF_NO_MEMORY;
        return 0;
    }
    const int64_t key = k <= l ? (int64_t) k * ws->n + l : (int64_t) l * ws->n + k;
    const int64_t s = slot_of(o, key);
    if (o->key[s] < 0)
    {
        const int32_t at = ws->scatter[l];
        const double entry = at >= 0 ? ws->Q.val[ws->Q.span[k].start + at] : 0.0;
        o->key[s] = key;
        o->value[s] = entry;
        o->magnitude[s] = fabs(entry);
        o->largest_read = pf_max(o->largest_read, fabs(entry));
        ++o->count;
    }
    const double old = o->value[s];
    PfAcc acc = pf_acc(old);
    pf_acc_add(&acc, t1);
    pf_acc_add(&acc, t2);
    pf_acc_add(&acc, t3);
    o->value[s] = pf_acc_value(&acc, &ws->nm);
    o->magnitude[s] += fabs(t1) + fabs(t2) + fabs(t3);
    o->largest = pf_max(o->largest, o->magnitude[s]);
    return (o->value[s] != 0.0) - (old != 0.0);
}

/* ---- The walk ----------------------------------------------------------- */

/* Pair (k, l), with row k of Q scattered: the entry, absent or at offset map[l],
 * changes by the terms t1 + t2 + t3 and is removed if the sum cancels to within
 * `cancellation` of its terms. Returns the change of the number of entries of the
 * upper triangle; writes only with `apply`, and to the overlay instead of Q when
 * there is one. */
static int32_t pair(PfWorkspace *ws, int32_t k, int32_t l, double t1, double t2,
                    double t3, bool apply, PfQuadOverlay *overlay)
{
    if (t1 == 0.0 && t2 == 0.0 && t3 == 0.0) return 0;
    if (overlay) return compose_pair(ws, overlay, k, l, t1, t2, t3);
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
static int64_t walk_row(PfWorkspace *ws, const PfSubstitution *u, int64_t t,
                        bool apply, PfQuadOverlay *overlay)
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
                         apply, overlay);
        }
    else
        for (int64_t r = 0; r < ws->quad_eq.count; ++r)
        {
            const int64_t s = ws->quad_eq.data[r];
            if (s > t)
                fill +=
                    pair(ws, k, u->col_e[s], ek * qe[s], 0.0, 0.0, apply, overlay);
        }
    for (int64_t r = 0; r < ws->quad_only.count; ++r)
    {
        const int64_t s = ws->quad_only.data[r];
        fill += pair(ws, k, u->col_q[s], ek * u->q[s], 0.0, 0.0, apply, overlay);
    }
    return fill;
}

/* Walks the rows of supp(e). Counting, it stops once the change is sure to exceed
 * `budget`: each pair still to come removes at most one entry, one of the rows still
 * to come. Composing, it walks them all. */
static int64_t walk(PfWorkspace *ws, const PfSubstitution *u, bool apply,
                    int64_t budget, PfQuadOverlay *overlay)
{
    const bool counting = !apply && !overlay;
    if (prepare(ws, u) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return counting ? budget + 1 : 0;
    }
    int64_t fill = 0, rest = 0;
    for (int64_t t = 0; counting && t < u->ne; ++t)
        if (u->col_e[t] != u->j) rest += pf_matrix_len(&ws->Q, u->col_e[t]);
    for (int64_t t = 0; t < u->ne; ++t)
    {
        const int32_t k = u->col_e[t];
        if (k == u->j) continue;
        rest -= pf_matrix_len(&ws->Q, k);
        pf_matrix_scatter(&ws->Q, k, ws->scatter);
        fill += walk_row(ws, u, t, apply, overlay);
        pf_matrix_gather(&ws->Q, k, ws->scatter);
        if (counting && fill - rest > budget) return fill - rest;
    }
    return fill;
}

int64_t pf_ws_quad_fill(PfWorkspace *ws, const PfSubstitution *u, int64_t budget)
{
    if (ws->Q.rows == 0 || (u->qjj == 0.0 && u->nq == 0)) return 0;
    return walk(ws, u, false, budget, NULL);
}

void pf_ws_update_quad(PfWorkspace *ws, const PfSubstitution *u)
{
    if (ws->Q.rows == 0 || (u->qjj == 0.0 && u->nq == 0)) return;
    walk(ws, u, true, 0, NULL);
}

int64_t pf_ws_quad_compose(PfWorkspace *ws, const PfSubstitution *u,
                           PfQuadOverlay *overlay)
{
    if (ws->Q.rows == 0 || (u->qjj == 0.0 && u->nq == 0)) return 0;
    return walk(ws, u, false, 0, overlay);
}

/* ---- The factor term ---------------------------------------------------- */

/* Marks that column k's entries of R changed, and keeps its tag. */
static void factor_changed(PfWorkspace *ws, int32_t k)
{
    if (pf_matrix_len(&ws->RT, k) > 0)
        ws->col_tag[k] |= PF_COL_IN_R;
    else
        ws->col_tag[k] &= (PfColTag) ~PF_COL_IN_R;
    pf_changes_emit(&ws->changes, PF_COL_LOCKS, k);
}

/* Row t of R += scale * (the row of the substitution, x_j left out), in one pass
 * through the position map, with the cancellation of a combination of rows. */
static void factor_row(PfWorkspace *ws, const PfSubstitution *u, int32_t t,
                       double scale)
{
    PfMatrix *R = &ws->R, *RT = &ws->RT;
    int32_t *map = ws->scatter;
    pf_matrix_scatter(R, t, map);
    for (int64_t s = 0; s < u->ne && !ws->failed; ++s)
    {
        const int32_t k = u->col_e[s], at = k == u->j ? -1 : map[k];
        if (k == u->j) continue;
        const double old = at >= 0 ? R->val[R->span[t].start + at] : 0.0;
        const double value = pf_combine(old, scale, u->a[s], &ws->nm);
        if (value == old) continue;
        if (value == 0.0)
        {
            map[R->col[R->span[t].end - 1]] = at;
            map[k] = -1;
            pf_matrix_remove(R, RT, t, R->span[t].start + at);
        }
        else if (at >= 0)
            pf_matrix_update(R, RT, R->span[t].start + at, value);
        else if (pf_matrix_insert(R, RT, t, k, value) != PF_OK)
            ws->failed = PF_NO_MEMORY;
        else
            map[k] = (int32_t) (pf_matrix_len(R, t) - 1);
        factor_changed(ws, k);
    }
    pf_matrix_gather(R, t, map);
}

void pf_ws_update_factor(PfWorkspace *ws, const PfSubstitution *u)
{
    if (ws->R.rows == 0) return;
    const double e0 = u->rhs / u->pivot;
    for (int64_t p = 0; p < u->nr; ++p)
    {
        const int32_t t = u->row_r[p];
        factor_row(ws, u, t, -u->r[p] / u->pivot);
        if (e0 != 0.0) ws->h_R[t] = pf_combine(ws->h_R[t], u->r[p], e0, &ws->nm);
    }
}

void pf_ws_fold_factor(PfWorkspace *ws, int32_t j, double value)
{
    if (ws->R.rows == 0 || value == 0.0) return;
    const int32_t *rows = pf_matrix_cols(&ws->RT, j);
    const double *r = pf_matrix_vals(&ws->RT, j);
    for (int64_t p = 0; p < pf_matrix_len(&ws->RT, j); ++p)
        ws->h_R[rows[p]] = pf_combine(ws->h_R[rows[p]], value, r[p], &ws->nm);
}
