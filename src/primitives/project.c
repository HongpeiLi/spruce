/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* project(j): Fourier–Motzkin elimination of column j (design §7, §8).
 *
 * x_j is linear, its cost is zero and its rows are inequalities. Its sources of
 * bounds are its rows, lo_S <= a_S x_j + r_S(x) <= hi_S, and its own bounds, a row
 * l_j <= x_j <= u_j with a = 1 (the box). Some x_j meets every source if and only
 * if every two sources can be met together, and two sources Q and P can be met
 * together if and only if the one combination that cancels x_j,
 *
 *     g = row Q + w row P,  w = -a_Q / a_P,  lies in  [lo_Q, hi_Q] + w [lo_P, hi_P],
 *
 * the projection of the box of the two row values along (a_Q, a_P). This is the
 * pairing of Fourier–Motzkin with both sides of each source at once: a ranged row
 * counts on both sides, the two orientations of a pair of ranged rows make one
 * ranged row, and two sources that bound x_j on the same side only make a free row,
 * which is no row. Paired with the box, g is row S without x_j, its sides moved by
 * -a_S [l_j, u_j]. P is the source with the larger |a|, and the box for a pair with
 * the box, so that |w| <= 1: no entry grows by more than the entry it adds to.
 *
 * The rows of column j and the column go; the generated rows follow the existing
 * rows, tagged SP_ROW_GENERATED. A generated row whose activity over the current
 * bounds lies within its sides is not added, as drop_row drops a redundant row (its
 * multiplier is zero), and an empty one whose sides hold zero is such a row.
 * Entries that cancel within `cancellation` of their terms are dropped (sp_combine).
 * The precondition counts what the projection adds exactly: it is rejected when the
 * change of nnz(A) would exceed `max_fill`, the generated rows would outnumber the
 * removed rows by more than `max_rows`, or more than `max_pairs` pairs of sources
 * would be combined.
 *
 * Record, with the data as they are before the change:
 *   (j, c_j) (rows, l_j) (generated, u_j) (first, 0)
 *   per generated row first, first + 1, ...:  (Q, 1) (P, w)     P = -1: the box
 *   per row S of column j:  (S, a_S) (others, lo_S) (0, hi_S) (k, a_Sk)...
 * The rows are copied, not shared through snapshots: they leave the problem with x_j
 * (tape.h). Generated rows that later records remove or use read their multipliers
 * from y before this record's inverse runs.
 *
 * Inverse.
 *   Dual: y_g goes to its sources, y_Q += y_g and y_P += w y_g; the share of the box
 *     is z_j = -(c_j + sum_S a_S y_S). Stationarity of every other column holds, as
 *     sum_S a_Sk y_S = sum_g g_k y_g up to the dropped cancellations, and the signs
 *     are those of normals: y_g > 0 puts g at hi_g, which g meets only with Q at
 * hi_Q and P at the side w selects, where y_Q = y_g and w y_g are normals.
 *     Complementarity asks x_j to sit where the sources carrying multipliers are
 *     tight. Any point of the interval below leaves source Q of g with a slack no
 *     larger than that of g, so it costs no more than the reduced point does; x_j
 *     goes to the tight point of the source with the largest |a_S y_S| (or |z_j|,
 * for the box), clipped to the interval, which is exact when the reduced point is.
 *   Primal: x_j in the interval [L, U] that the sources leave it, given the other
 *     columns: the point of it nearest zero. A reduced point that meets the
 * generated rows only within a tolerance may leave L > U; x_j then balances the
 * violations of the two sources that bind, |a_L| (L - x_j) = |a_U| (x_j - U).
 *   Farkas: the multipliers map as for the dual, without c_j. The support value of
 *     the sources is at most that of the generated rows: each y_g splits into parts
 *     at the sides it selects, and a support function is subadditive.
 *   Ray: the interval with its finite sides and bounds at zero; c_j = 0 keeps the
 *     slope. */

#include "primitives.h"

#include <stdlib.h>

/* Entries of a record before its generated rows. */
#define PROJECT_HEADER 4

/* ---- Sources and pairs -------------------------------------------------- */

/* A source of bounds on x_j: a row of column j, or the box (row -1, a = 1). */
typedef struct
{
    int32_t row;
    double a, lo, hi;
} Source;

static bool bounds_above(const Source *s)
{
    return sp_finite(s->a > 0.0 ? s->hi : s->lo);
}

static bool bounds_below(const Source *s)
{
    return sp_finite(s->a > 0.0 ? s->lo : s->hi);
}

/* The sides of x_j a source bounds: 0 above only, 1 below only, 2 both, -1 none.
 * Two sources make a generated row when one bounds x_j on a side where the other
 * bounds it on the opposite one. */
static int side_class(const Source *s)
{
    const bool up = bounds_above(s), down = bounds_below(s);
    return up && down ? 2 : up ? 0 : down ? 1 : -1;
}

/* Row q + w row p (p = -1: the box), with its sides; its entries are the `len`
 * entries of the projection from `start`. */
typedef struct
{
    int32_t q, p;
    double w, lo, hi;
    int64_t start, len;
} Generated;

typedef struct
{
    Source *source; /* the rows of column j, then the box if it bounds x_j */
    int32_t n_sources, rows;
    int64_t removed; /* entries of the rows of column j */
    SpIntVec col;    /* entries of the generated rows kept, one after another */
    SpDblVec val, magnitude;
    Generated *generated;
    int64_t n_generated, capacity;
} Projection;

static void free_projection(Projection *pr)
{
    free(pr->source);
    sp_int_free(&pr->col);
    sp_dbl_free(&pr->val);
    sp_dbl_free(&pr->magnitude);
    free(pr->generated);
}

/* The rows of column j, all inequalities, then its box. */
static SpStatus gather_sources(const SpWorkspace *ws, int32_t j, Projection *pr)
{
    const int64_t k = sp_ws_col_len(ws, j);
    pr->source = malloc((size_t) (k + 1) * sizeof(Source));
    if (!pr->source) return SP_NO_MEMORY;
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *a = sp_matrix_vals(&ws->AT, j);
    for (int64_t r = 0; r < k; ++r)
    {
        const int32_t i = rows[r];
        if (ws->row_tag[i] & SP_ROW_EQ) return SP_REJECTED;
        pr->source[r] = (Source) {i, a[r], ws->row_lo[i], ws->row_hi[i]};
        pr->removed += sp_ws_row_len(ws, i);
    }
    pr->rows = pr->n_sources = (int32_t) k;
    const Source box = {-1, 1.0, ws->col_lo[j], ws->col_hi[j]};
    if (sp_finite(box.lo) || sp_finite(box.hi)) pr->source[pr->n_sources++] = box;
    return SP_OK;
}

/* The pairs that make a generated row, counted by class. */
static int64_t count_pairs(const Projection *pr)
{
    int64_t count[3] = {0, 0, 0};
    for (int32_t s = 0; s < pr->n_sources; ++s)
    {
        const int class = side_class(&pr->source[s]);
        if (class >= 0) ++count[class];
    }
    return count[0] * count[1] + count[2] * (count[0] + count[1]) +
           count[2] * (count[2] - 1) / 2;
}

/* ---- Generated rows ----------------------------------------------------- */

/* Appends row q + w row p without column j to the projection's entries, the
 * entries that cancel dropped, through the workspace's position map; returns the
 * number of entries, or -1 when memory runs out. */
static int64_t combine(const SpWorkspace *ws, int32_t j, int32_t q, double w,
                       int32_t p, Projection *pr)
{
    const int64_t base = pr->col.count;
    const int64_t room =
        base + sp_ws_row_len(ws, q) + (p >= 0 ? sp_ws_row_len(ws, p) : 0);
    if (sp_int_reserve(&pr->col, room) != SP_OK ||
        sp_dbl_reserve(&pr->val, room) != SP_OK ||
        sp_dbl_reserve(&pr->magnitude, room) != SP_OK)
        return -1;
    int32_t *col = pr->col.data, *map = ws->scatter;
    double *val = pr->val.data, *mag = pr->magnitude.data;
    int64_t end = base;
    const int32_t *qc = sp_matrix_cols(&ws->A, q);
    const double *qv = sp_matrix_vals(&ws->A, q);
    for (int64_t k = 0; k < sp_ws_row_len(ws, q); ++k)
    {
        if (qc[k] == j) continue;
        map[qc[k]] = (int32_t) (end - base);
        col[end] = qc[k];
        val[end] = qv[k];
        mag[end++] = fabs(qv[k]);
    }
    for (int64_t k = 0; p >= 0 && k < sp_ws_row_len(ws, p); ++k)
    {
        const int32_t c = sp_matrix_cols(&ws->A, p)[k];
        if (c == j) continue;
        const double term = w * sp_matrix_vals(&ws->A, p)[k];
        if (map[c] < 0)
        {
            map[c] = (int32_t) (end - base);
            col[end] = c;
            val[end] = term;
            mag[end++] = fabs(term);
            continue;
        }
        val[base + map[c]] += term;
        mag[base + map[c]] += fabs(term);
    }
    int64_t kept = base;
    for (int64_t e = base; e < end; ++e)
    {
        map[col[e]] = -1;
        if (fabs(val[e]) <= ws->nm.cancellation * mag[e]) continue;
        col[kept] = col[e];
        val[kept++] = val[e];
    }
    pr->col.count = pr->val.count = kept;
    return kept - base;
}

/* Whether the bounds of its columns imply the sides of a row, as drop_row's
 * REDUNDANT judges them. */
static bool implied(const SpWorkspace *ws, const int32_t *col, const double *val,
                    int64_t len, double lo, double hi)
{
    SpAcc min = sp_acc(0.0), max = sp_acc(0.0);
    int32_t inf_min = 0, inf_max = 0;
    for (int64_t k = 0; k < len; ++k)
    {
        const int32_t c = col[k];
        const SpContribution part =
            sp_contribution(val[k], ws->col_lo[c], ws->col_hi[c], ws->col_tag[c]);
        inf_min += part.min_inf;
        inf_max += part.max_inf;
        if (!part.min_inf) sp_acc_add(&min, part.min);
        if (!part.max_inf) sp_acc_add(&max, part.max);
    }
    const double low = inf_min > 0 ? -SP_INF : min.sum + min.compensation;
    const double high = inf_max > 0 ? SP_INF : max.sum + max.compensation;
    return (!sp_finite(lo) || sp_ge(low, lo, &ws->nm)) &&
           (!sp_finite(hi) || sp_le(high, hi, &ws->nm));
}

static SpStatus keep(Projection *pr, Generated g)
{
    if (sp_grow((void **) &pr->generated, &pr->capacity, pr->n_generated + 1,
                sizeof(Generated)) != SP_OK)
        return SP_NO_MEMORY;
    pr->generated[pr->n_generated++] = g;
    return SP_OK;
}

/* The row that sources s < t generate, unless the bounds imply it; rejected when it
 * passes the limits on rows and fill. The box comes last, so only T can be the box.
 */
static SpStatus generate_pair(const SpWorkspace *ws, int32_t j, int32_t s, int32_t t,
                              int64_t max_fill, int32_t max_rows, Projection *pr,
                              int64_t *entries)
{
    const Source *S = &pr->source[s], *T = &pr->source[t];
    const bool t_pivot = T->row < 0 || fabs(T->a) >= fabs(S->a);
    const Source *Q = t_pivot ? S : T, *P = t_pivot ? T : S;
    const double w = -Q->a / P->a;
    Generated g = {Q->row,
                   P->row,
                   w,
                   Q->lo + (w > 0.0 ? w * P->lo : w * P->hi),
                   Q->hi + (w > 0.0 ? w * P->hi : w * P->lo),
                   pr->col.count,
                   0};
    g.len = combine(ws, j, Q->row, w, P->row, pr);
    if (g.len < 0) return SP_NO_MEMORY;
    if (implied(ws, pr->col.data + g.start, pr->val.data + g.start, g.len, g.lo,
                g.hi))
    {
        pr->col.count = pr->val.count = g.start;
        return SP_OK;
    }
    if (keep(pr, g) != SP_OK) return SP_NO_MEMORY;
    *entries += g.len;
    return pr->n_generated > (int64_t) pr->rows + max_rows ||
                   *entries - pr->removed > max_fill
               ? SP_REJECTED
               : SP_OK;
}

static SpStatus generate_ordered(const SpWorkspace *ws, int32_t j, int32_t s,
                                 int32_t t, int64_t max_fill, int32_t max_rows,
                                 Projection *pr, int64_t *entries)
{
    return generate_pair(ws, j, s < t ? s : t, s < t ? t : s, max_fill, max_rows, pr,
                         entries);
}

/* The rows the projection generates, pair by pair of the sources that bound x_j on
 * opposite sides, in O(sources + pairs): the sources sorted by class, then above
 * only with below only, both with either, and both with both. */
static SpStatus generate(const SpWorkspace *ws, int32_t j, int64_t max_fill,
                         int32_t max_rows, Projection *pr)
{
    int32_t *order = malloc((size_t) pr->n_sources * sizeof(int32_t));
    if (!order) return SP_NO_MEMORY;
    int32_t count = 0, ends[3];
    for (int class = 0; class < 3; ++class)
    {
        for (int32_t s = 0; s < pr->n_sources; ++s)
            if (side_class(&pr->source[s]) == class) order[count++] = s;
        ends[class] = count;
    }
    int64_t entries = 0;
    SpStatus status = SP_OK;
    for (int32_t a = 0; a < ends[0] && status == SP_OK; ++a)
        for (int32_t b = ends[0]; b < ends[1] && status == SP_OK; ++b)
            status = generate_ordered(ws, j, order[a], order[b], max_fill, max_rows,
                                      pr, &entries);
    for (int32_t r = ends[1]; r < ends[2] && status == SP_OK; ++r)
        for (int32_t o = 0; o < r && status == SP_OK; ++o)
            status = generate_ordered(ws, j, order[r], order[o], max_fill, max_rows,
                                      pr, &entries);
    free(order);
    return status;
}

/* ---- Record, then apply ------------------------------------------------- */

static void record(SpWorkspace *ws, int32_t j, const Projection *pr)
{
    SpTape *tape = ws->tape;
    sp_tape_begin(tape, SP_REC_PROJECT);
    sp_tape_push(tape, j, ws->c[j]);
    sp_tape_push(tape, pr->rows, ws->col_lo[j]);
    sp_tape_push(tape, (int32_t) pr->n_generated, ws->col_hi[j]);
    sp_tape_push(tape, ws->m, 0.0);
    for (int64_t g = 0; g < pr->n_generated; ++g)
    {
        sp_tape_push(tape, pr->generated[g].q, 1.0);
        sp_tape_push(tape, pr->generated[g].p, pr->generated[g].w);
    }
    for (int32_t r = 0; r < pr->rows; ++r)
    {
        const Source *s = &pr->source[r];
        const int64_t len = sp_ws_row_len(ws, s->row);
        const int32_t *cols = sp_matrix_cols(&ws->A, s->row);
        const double *vals = sp_matrix_vals(&ws->A, s->row);
        sp_tape_push(tape, s->row, s->a);
        sp_tape_push(tape, (int32_t) (len - 1), s->lo);
        sp_tape_push(tape, 0, s->hi);
        for (int64_t k = 0; k < len; ++k)
            if (cols[k] != j) sp_tape_push(tape, cols[k], vals[k]);
    }
    sp_tape_end(tape);
}

/* The rows go one at a time, then the column, empty by then, then the generated
 * rows come, numbered from ws->m on as the record says. */
static void apply(SpWorkspace *ws, int32_t j, const Projection *pr)
{
    for (int32_t r = 0; r < pr->rows; ++r) sp_ws_remove_row(ws, pr->source[r].row);
    sp_ws_remove_col(ws, j, SP_COL_SUBSTITUTED);
    for (int64_t g = 0; g < pr->n_generated && !ws->failed; ++g)
    {
        const Generated *row = &pr->generated[g];
        sp_ws_add_row(ws, row->lo, row->hi, row->len, pr->col.data + row->start,
                      pr->val.data + row->start);
    }
}

SpStatus sp_project(SpWorkspace *ws, int32_t j, int64_t max_fill, int32_t max_rows,
                    int32_t max_pairs)
{
    if (j < 0 || j >= ws->n || !sp_ws_col_live(ws, j) ||
        !sp_col_linear(ws->col_tag[j]) || !(fabs(ws->c[j]) <= ws->nm.zero) ||
        sp_ws_col_len(ws, j) == 0 || max_rows < 0)
        return SP_REJECTED;
    Projection pr = {0};
    SpStatus status = gather_sources(ws, j, &pr);
    if (status == SP_OK && count_pairs(&pr) > max_pairs) status = SP_REJECTED;
    if (status == SP_OK) status = generate(ws, j, max_fill, max_rows, &pr);
    if (status == SP_OK && ws->tape->failed) status = SP_NO_MEMORY;
    if (status == SP_OK)
    {
        record(ws, j, &pr);
        if (ws->tape->failed) status = SP_NO_MEMORY;
    }
    if (status == SP_OK) apply(ws, j, &pr);
    free_projection(&pr);
    return status != SP_OK ? status : ws->failed;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    int32_t j, rows, first;
    int64_t generated;
    double cost, lower, upper;
    const int32_t *pair_idx; /* (Q, P) per generated row */
    const double *pair_val;  /* (1, w) */
    const int32_t *idx;      /* the rows of column j, one after another */
    const double *val;
} ProjectRecord;

typedef struct
{
    int32_t i;
    double a, lo, hi;
    int64_t others;
    const int32_t *col;
    const double *coef;
} SourceRow;

static ProjectRecord decode(const SpRecord *r)
{
    ProjectRecord p;
    p.j = r->idx[0];
    p.cost = r->val[0];
    p.rows = r->idx[1];
    p.lower = r->val[1];
    p.generated = r->idx[2];
    p.upper = r->val[2];
    p.first = r->idx[3];
    p.pair_idx = r->idx + PROJECT_HEADER;
    p.pair_val = r->val + PROJECT_HEADER;
    p.idx = p.pair_idx + 2 * p.generated;
    p.val = p.pair_val + 2 * p.generated;
    return p;
}

/* The source row at offset *pos; advances *pos to the next one. */
static SourceRow next_row(const ProjectRecord *p, int64_t *pos)
{
    SourceRow s;
    s.i = p->idx[*pos];
    s.a = p->val[*pos];
    s.others = p->idx[*pos + 1];
    s.lo = p->val[*pos + 1];
    s.hi = p->val[*pos + 2];
    s.col = p->idx + *pos + 3;
    s.coef = p->val + *pos + 3;
    *pos += 3 + s.others;
    return s;
}

/* y_g to the sources of g; the rows of column j had none of their own. */
static void map_multipliers(const ProjectRecord *p, double *y)
{
    int64_t pos = 0;
    for (int32_t r = 0; r < p->rows; ++r) y[next_row(p, &pos).i] = 0.0;
    for (int64_t g = 0; g < p->generated; ++g)
    {
        const double yg = y[p->first + g];
        const int32_t q = p->pair_idx[2 * g], s = p->pair_idx[2 * g + 1];
        y[q] += p->pair_val[2 * g] * yg;
        if (s >= 0) y[s] += p->pair_val[2 * g + 1] * yg;
    }
}

/* z_j = -(cost + sum_S a_S y_S): the normal of the box. */
static double box_normal(const ProjectRecord *p, const double *y, double cost)
{
    SpAcc force = sp_acc(cost);
    int64_t pos = 0;
    for (int32_t r = 0; r < p->rows; ++r)
    {
        const SourceRow s = next_row(p, &pos);
        sp_acc_axpy(&force, s.a, y[s.i]);
    }
    return -(force.sum + force.compensation);
}

/* A side as a ray sees it: zero if finite. */
static double side_of(double side, bool ray)
{
    return ray && sp_finite(side) ? 0.0 : side;
}

/* The interval the sources leave x_j given the other columns in x, the coefficients
 * of the sources that bind it, and the tight point of the source of largest weight
 * |a_S y_S| (|z_j| for the box) when y is given. */
typedef struct
{
    double lower, upper, lower_a, upper_a, target, weight;
} Interval;

static void consider(Interval *v, double weight, double at)
{
    if (weight > v->weight && sp_finite(at))
    {
        v->weight = weight;
        v->target = at;
    }
}

static Interval interval(const ProjectRecord *p, const double *x, const double *y,
                         double zj, bool ray)
{
    Interval v = {
        side_of(p->lower, ray), side_of(p->upper, ray), 1.0, 1.0, 0.0, 0.0};
    int64_t pos = 0;
    for (int32_t r = 0; r < p->rows; ++r)
    {
        const SourceRow s = next_row(p, &pos);
        SpAcc acc = sp_acc(0.0);
        for (int64_t k = 0; k < s.others; ++k)
            sp_acc_axpy(&acc, s.coef[k], x[s.col[k]]);
        const double rest = acc.sum + acc.compensation;
        const double lo = side_of(s.lo, ray), hi = side_of(s.hi, ray);
        const double above = s.a > 0.0 ? hi : lo, below = s.a > 0.0 ? lo : hi;
        if (sp_finite(above) && (above - rest) / s.a < v.upper)
        {
            v.upper = (above - rest) / s.a;
            v.upper_a = fabs(s.a);
        }
        if (sp_finite(below) && (below - rest) / s.a > v.lower)
        {
            v.lower = (below - rest) / s.a;
            v.lower_a = fabs(s.a);
        }
        if (y)
            consider(&v, fabs(s.a * y[s.i]),
                     ((y[s.i] > 0.0 ? hi : lo) - rest) / s.a);
    }
    if (y) consider(&v, fabs(zj), zj > 0.0 ? p->upper : p->lower);
    return v;
}

/* The point of the interval nearest the target (zero without one); with crossed
 * ends, the point that balances the violations of the two binding sources. */
static double place(const Interval *v)
{
    if (v->lower > v->upper)
        return (v->upper_a * v->upper + v->lower_a * v->lower) /
               (v->upper_a + v->lower_a);
    return sp_min(sp_max(v->target, v->lower), v->upper);
}

static void undo_primal(const SpRecord *record, SpRecoverState *s)
{
    if (s->kind == SPRUCE_PRIMAL_DUAL) return; /* undo_dual places x_j */
    const ProjectRecord p = decode(record);
    const Interval v = interval(&p, s->x, NULL, 0.0, false);
    s->x[p.j] = place(&v);
}

static void undo_dual(const SpRecord *record, SpRecoverState *s)
{
    const ProjectRecord p = decode(record);
    map_multipliers(&p, s->y);
    s->z[p.j] = box_normal(&p, s->y, p.cost);
    const Interval v = interval(&p, s->x, s->y, s->z[p.j], false);
    s->x[p.j] = place(&v);
}

static void undo_farkas(const SpRecord *record, SpRecoverState *s)
{
    const ProjectRecord p = decode(record);
    map_multipliers(&p, s->y);
    s->z[p.j] = box_normal(&p, s->y, 0.0);
}

static void undo_ray(const SpRecord *record, SpRecoverState *s)
{
    const ProjectRecord p = decode(record);
    const Interval v = interval(&p, s->x, NULL, 0.0, true);
    s->x[p.j] = place(&v);
}

const SpRecordOps sp_project_ops = {
    "project",   SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    undo_primal, undo_dual,
    undo_farkas, undo_ray};
