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
 * exact. The count also notes the entries each row gains, the pair's row and, off
 * the diagonal, its twin's, so that the update reserves the room of every row it
 * adds to once, before it writes (pf_matrix_reserve_lines): from the substitution's
 * own count when its precondition made one on Q as it is, from a count made first
 * otherwise. The pairs, their order and so the order of the entries in each row are
 * those of an update that reserves entry by entry. Composing several substitutions
 * (pf_ws_quad_compose) walks the same pairs once more with the same arithmetic, into
 * an overlay that holds the entries they change, so that a block of substitutions
 * is counted exactly before any is applied.
 *
 * R += r e' and h_R += e_0 r, with r column j of R: each row of R that holds x_j
 * combines with the row of the substitution, as the rows of A do, planned and then
 * written (pf_combination_plan, matrix.h). Fill in R is not counted (design §8). */

#include "maintain.h"

#include <string.h>

/* A walk of the update: the workspace, read, and written only when `out` is set
 * (applying); the position map over the columns and the scratch it uses; and,
 * composing, the overlay written instead of Q. */
typedef struct
{
    const PfWorkspace *ws;
    PfWorkspace *out;
    int32_t *map;
    PfQuadScratch *scratch;
    const PfSubstitution *u;
    PfQuadOverlay *overlay;
    bool gains;  /* counting, note the entries each row gains */
    bool failed; /* the overlay could not grow */
} Walk;

/* Prepares the scratch: qe[t], the entry of q in the column of e's entry t; eq, the
 * entries of e with a nonzero qe; only, the entries of q whose column e lacks; and,
 * noting gains, zero gains. One pass over q through the position map. */
static PfStatus prepare(Walk *w)
{
    const PfSubstitution *u = w->u;
    PfQuadScratch *q = w->scratch;
    if (pf_dbl_reserve(&q->qe, u->ne) != PF_OK ||
        pf_int_reserve(&q->eq, u->ne) != PF_OK ||
        pf_int_reserve(&q->only, u->nq) != PF_OK)
        return PF_NO_MEMORY;
    if (w->gains)
    {
        q->grow.count = q->more.count = 0;
        if (pf_int_reserve(&q->gain, u->ne + u->nq) != PF_OK ||
            pf_int_reserve(&q->grow, u->ne + u->nq) != PF_OK ||
            pf_int_reserve(&q->more, u->ne + u->nq) != PF_OK)
            return PF_NO_MEMORY;
        memset(q->gain.data, 0, (size_t) (u->ne + u->nq) * sizeof(int32_t));
    }
    int32_t *map = w->map;
    double *qe = q->qe.data;
    q->eq.count = q->only.count = 0;
    for (int64_t s = 0; s < u->nq; ++s)
        if (u->col_q[s] != u->j) map[u->col_q[s]] = (int32_t) s;
    for (int64_t t = 0; t < u->ne; ++t)
    {
        const int32_t k = u->col_e[t], at = k == u->j ? -1 : map[k];
        qe[t] = at >= 0 ? u->q[at] : 0.0;
        if (at >= 0)
        {
            q->eq.data[q->eq.count++] = (int32_t) t;
            map[k] = -2; /* in e */
        }
    }
    for (int64_t s = 0; s < u->nq; ++s)
    {
        const int32_t l = u->col_q[s];
        if (l == u->j) continue;
        if (map[l] != -2) q->only.data[q->only.count++] = (int32_t) s;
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
static int32_t compose_pair(Walk *w, int32_t k, int32_t l, double t1, double t2,
                            double t3)
{
    PfQuadOverlay *o = w->overlay;
    if (!overlay_room(o))
    {
        w->failed = true;
        return 0;
    }
    const PfWorkspace *ws = w->ws;
    const int64_t key = k <= l ? (int64_t) k * ws->n + l : (int64_t) l * ws->n + k;
    const int64_t s = slot_of(o, key);
    if (o->key[s] < 0)
    {
        const int32_t at = w->map[l];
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
 * upper triangle; writes only when applying, and to the overlay instead of Q when
 * composing. */
static int32_t pair(Walk *w, int32_t k, int32_t l, double t1, double t2, double t3)
{
    if (t1 == 0.0 && t2 == 0.0 && t3 == 0.0) return 0;
    if (w->overlay) return compose_pair(w, k, l, t1, t2, t3);
    const PfMatrix *Q = &w->ws->Q;
    int32_t *map = w->map;
    const int32_t at = map[l];
    const double old = at >= 0 ? Q->val[Q->span[k].start + at] : 0.0;
    PfAcc acc = pf_acc(old);
    pf_acc_add(&acc, t1);
    pf_acc_add(&acc, t2);
    pf_acc_add(&acc, t3);
    const double value = pf_acc_value(&acc, &w->ws->nm);
    if (value == old) return 0;
    const int32_t fill = (value != 0.0) - (old != 0.0);
    PfWorkspace *ws = w->out;
    if (!ws) return fill;
    if (value == 0.0)
    {
        map[Q->col[Q->span[k].end - 1]] = at;
        map[l] = -1;
        pf_matrix_remove(&ws->Q, &ws->Q, k, Q->span[k].start + at);
    }
    else if (at >= 0)
        pf_matrix_update(&ws->Q, &ws->Q, Q->span[k].start + at, value);
    else
    {
        /* rows k and l reserved for what the count found they gain */
        pf_matrix_append(&ws->Q, &ws->Q, k, l, value);
        map[l] = (int32_t) (pf_matrix_len(Q, k) - 1);
    }
    quad_changed(ws, k);
    if (l != k) quad_changed(ws, l);
    return fill;
}

/* Notes, counting, that the pair of rows a and b of the scratch's gains gained an
 * entry (fill 1): row a, and row b unless the entry is on the diagonal (a = b). */
static inline void gained(Walk *w, int32_t fill, int64_t a, int64_t b)
{
    if (!w->gains || fill <= 0) return;
    int32_t *gain = w->scratch->gain.data;
    ++gain[a];
    gain[b] += a != b;
}

/* The pairs of row k, the column of e's entry t: those of supp(e) from t on (only
 * the entries with a q when neither qjj nor q_k contributes), then those of q
 * outside e. Gains are noted per entry of e, then per entry of q. */
static int64_t walk_row(Walk *w, int64_t t)
{
    const PfSubstitution *u = w->u;
    const PfQuadScratch *q = w->scratch;
    const double *qe = q->qe.data;
    const int32_t k = u->col_e[t];
    const double ek = -u->a[t] / u->pivot, qk = qe[t];
    int64_t fill = 0;
    if (u->qjj != 0.0 || qk != 0.0)
        for (int64_t s = t; s < u->ne; ++s)
        {
            if (u->col_e[s] == u->j) continue;
            const double el = -u->a[s] / u->pivot;
            const int32_t f =
                pair(w, k, u->col_e[s], ek * qe[s], qk * el, u->qjj * ek * el);
            gained(w, f, t, s);
            fill += f;
        }
    else
        for (int64_t r = 0; r < q->eq.count; ++r)
        {
            const int64_t s = q->eq.data[r];
            if (s <= t) continue;
            const int32_t f = pair(w, k, u->col_e[s], ek * qe[s], 0.0, 0.0);
            gained(w, f, t, s);
            fill += f;
        }
    for (int64_t r = 0; r < q->only.count; ++r)
    {
        const int64_t s = q->only.data[r];
        const int32_t f = pair(w, k, u->col_q[s], ek * u->q[s], 0.0, 0.0);
        gained(w, f, t, u->ne + s);
        fill += f;
    }
    return fill;
}

/* The rows of Q that a count found gaining entries, and how many each: those of
 * e's columns, then those of q's. */
static void list_gains(Walk *w)
{
    const PfSubstitution *u = w->u;
    PfQuadScratch *q = w->scratch;
    for (int64_t s = 0; s < u->ne + u->nq; ++s)
    {
        if (q->gain.data[s] == 0) continue;
        q->grow.data[q->grow.count++] =
            s < u->ne ? u->col_e[s] : u->col_q[s - u->ne];
        q->more.data[q->more.count++] = q->gain.data[s];
    }
}

/* Walks the rows of supp(e). Counting, it stops once the change is sure to exceed
 * `budget`: each pair still to come removes at most one entry, one of the rows still
 * to come. Composing, it walks them all. */
static PfStatus walk(Walk *w, int64_t budget, int64_t *fill)
{
    *fill = 0;
    if (prepare(w) != PF_OK) return PF_NO_MEMORY;
    const PfSubstitution *u = w->u;
    const PfMatrix *Q = &w->ws->Q;
    const bool counting = !w->out && !w->overlay;
    int64_t rest = 0;
    for (int64_t t = 0; counting && t < u->ne; ++t)
        if (u->col_e[t] != u->j) rest += pf_matrix_len(Q, u->col_e[t]);
    for (int64_t t = 0; t < u->ne; ++t)
    {
        const int32_t k = u->col_e[t];
        if (k == u->j) continue;
        rest -= pf_matrix_len(Q, k);
        pf_matrix_scatter(Q, k, w->map);
        *fill += walk_row(w, t);
        pf_matrix_gather(Q, k, w->map);
        if (counting && *fill - rest > budget)
        {
            *fill -= rest;
            return w->failed ? PF_NO_MEMORY : PF_OK;
        }
    }
    if (w->gains) list_gains(w);
    return w->failed ? PF_NO_MEMORY : PF_OK;
}

static bool updates_quad(const PfWorkspace *ws, const PfSubstitution *u)
{
    return ws->Q.rows > 0 && (u->qjj != 0.0 || u->nq > 0);
}

int64_t pf_ws_quad_fill(PfWorkspace *ws, const PfSubstitution *u, int64_t budget)
{
    if (!updates_quad(ws, u)) return 0;
    Walk w = {ws, NULL, ws->scatter, &ws->quad, u, NULL, true, false};
    int64_t fill;
    if (walk(&w, budget, &fill) == PF_OK) return fill;
    ws->failed = PF_NO_MEMORY;
    return budget + 1;
}

PfStatus pf_quad_fill(const PfWorkspace *ws, int32_t *map, PfQuadScratch *scratch,
                      const PfSubstitution *u, int64_t budget, int64_t *fill)
{
    *fill = 0;
    if (!updates_quad(ws, u)) return PF_OK;
    Walk w = {ws, NULL, map, scratch, u, NULL, false, false};
    return walk(&w, budget, fill);
}

void pf_quad_scratch_free(PfQuadScratch *scratch)
{
    pf_dbl_free(&scratch->qe);
    pf_int_free(&scratch->eq);
    pf_int_free(&scratch->only);
    pf_int_free(&scratch->gain);
    pf_int_free(&scratch->grow);
    pf_int_free(&scratch->more);
}

void pf_ws_update_quad(PfWorkspace *ws, const PfSubstitution *u, bool counted)
{
    if (!updates_quad(ws, u)) return;
    int64_t fill;
    if (!counted)
    {
        Walk count = {ws, NULL, ws->scatter, &ws->quad, u, NULL, true, false};
        if (walk(&count, INT64_MAX, &fill) != PF_OK)
        {
            ws->failed = PF_NO_MEMORY;
            return;
        }
    }
    const PfQuadScratch *q = &ws->quad;
    if (pf_matrix_reserve_lines(&ws->Q, q->grow.count, q->grow.data, q->more.data) !=
        PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return;
    }
    Walk w = {ws, ws, ws->scatter, &ws->quad, u, NULL, false, false};
    if (walk(&w, 0, &fill) != PF_OK) ws->failed = PF_NO_MEMORY;
}

int64_t pf_ws_quad_compose(PfWorkspace *ws, const PfSubstitution *u,
                           PfQuadOverlay *overlay)
{
    if (!updates_quad(ws, u)) return 0;
    Walk w = {ws, NULL, ws->scatter, &ws->quad, u, overlay, false, false};
    int64_t fill;
    if (walk(&w, 0, &fill) == PF_OK) return fill;
    ws->failed = PF_NO_MEMORY;
    return 0;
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

void pf_ws_update_factor(PfWorkspace *ws, const PfSubstitution *u)
{
    if (ws->R.rows == 0 || u->nr == 0) return;
    /* Row t of R += -(r_t / pivot) * the row of the substitution, x_j left out. */
    PfCombinationPlan *plan = &ws->factor_plan;
    const PfSource source = {u->col_e, u->a, u->ne, u->j, -1};
    bool ok = pf_combination_begin(plan, &ws->RT, &source, ws->scatter) == PF_OK;
    for (int64_t p = 0; p < u->nr && ok; ++p)
    {
        int64_t fill;
        ok = pf_combination_plan(plan, &ws->R, &ws->RT, u->row_r[p],
                                 -u->r[p] / u->pivot, -1, &ws->nm, NULL,
                                 &fill) == PF_OK;
    }
    pf_combination_end(plan);
    if (!ok || pf_combination_reserve(&ws->RT, plan) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return;
    }
    const double e0 = u->rhs / u->pivot;
    for (int64_t p = 0; p < u->nr; ++p)
    {
        const PfPlannedRow row = plan->rows[p];
        if (pf_combination_write(&ws->R, &ws->RT, plan, p, ws->scatter) != PF_OK)
        {
            ws->failed = PF_NO_MEMORY;
            return;
        }
        const PfEdit *edit = plan->edits + row.first;
        for (int64_t e = 0; e < row.count; ++e) factor_changed(ws, edit[e].col);
        const int32_t t = u->row_r[p];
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
