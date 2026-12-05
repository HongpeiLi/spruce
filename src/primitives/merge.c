/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* merge(keep, drop, s): column `drop` is s times column `keep` in A and in the cost,
 * so the rows and the objective see the two columns only through
 * x_keep + s x_drop. x_keep takes that role: its bounds become the sum of the two
 * boxes,
 *
 *     [l_k + s l_d, u_k + s u_d]  when s > 0,
 *     [l_k + s u_d, u_k + s l_d]  when s < 0,
 *
 * with infinite ends staying infinite, and column `drop` leaves the problem. Only
 * linear columns merge: a quadratic term, a cone or an affine cone would see the
 * two columns separately.
 *
 * Record, with the bounds as they were before the merge:
 *
 *     (keep, s) (drop, 0) (usable, l_k) (usable, u_k) (usable, l_d) (usable, u_d)
 *
 * where `usable` is 1 for a bound that is finite and not huge, which the inverse
 * may take as a split point.
 *
 * Inverse. The value v of the merged column is split into x_keep in [l_k, u_k] and
 * x_drop in [l_d, u_d] with x_keep + s x_drop = v; write w = s x_drop, which ranges
 * over the box [l_w, u_w] = s [l_d, u_d]. Stationarity of the two columns,
 * c_keep + a'y + z_keep = 0 and s (c_keep + a'y) + z_drop = 0, leaves z_keep = z and
 * z_drop = s z for the multiplier z of the merged column. Complementarity then picks
 * the corner: z > 0 puts v at u_k + u_w, which forces x_keep = u_k and w = u_w, so
 * that x_drop sits at the bound z_drop = s z points to; z < 0 likewise at the lower
 * ends. Without a multiplier the split prefers values at bounds (a vertex of the
 * reduced problem stays a vertex): the corner when v is at a merged bound,
 * otherwise a usable bound of x_keep, then of x_drop, else x_drop = 0. A Farkas
 * certificate maps like the dual without costs. A ray d goes to x_keep when its box
 * is unbounded in the direction of d, otherwise to x_drop as d / s; the rows and the
 * cost see a d either way. */

#include "primitives.h"

/* ---- Forward ------------------------------------------------------------ */

/* Column `drop` is `scale` times column `keep` in A. */
static bool columns_parallel(const PfWorkspace *ws, int32_t keep, int32_t drop,
                             double scale)
{
    const int64_t len = pf_ws_col_len(ws, keep);
    if (len != pf_ws_col_len(ws, drop)) return false;
    const int32_t *rk = pf_matrix_cols(&ws->AT, keep);
    const int32_t *rd = pf_matrix_cols(&ws->AT, drop);
    const double *vk = pf_matrix_vals(&ws->AT, keep);
    const double *vd = pf_matrix_vals(&ws->AT, drop);
    for (int64_t k = 0; k < len; ++k)
        if (rk[k] != rd[k] || !pf_proportional(vd[k], scale, vk[k], &ws->nm))
            return false;
    return true;
}

/* A box the inverse can split: nonempty, infinite only at the ends that may be. */
static bool box_valid(double lo, double hi)
{
    return lo <= hi && lo < PF_INF && hi > -PF_INF;
}

/* The box of s x for x in [lo, hi]. */
static void scaled_box(double s, double lo, double hi, double *slo, double *shi)
{
    *slo = s > 0.0 ? s * lo : s * hi;
    *shi = s > 0.0 ? s * hi : s * lo;
}

static PfStatus check(const PfWorkspace *ws, int32_t keep, int32_t drop,
                      double scale, double *lo, double *hi)
{
    if (keep < 0 || keep >= ws->n || drop < 0 || drop >= ws->n || keep == drop ||
        !pf_ws_col_live(ws, keep) || !pf_ws_col_live(ws, drop) ||
        !pf_col_linear(ws->col_tag[keep]) || !pf_col_linear(ws->col_tag[drop]) ||
        scale == 0.0 || !pf_finite(scale))
        return PF_REJECTED;
    if (!columns_parallel(ws, keep, drop, scale) ||
        !pf_proportional(ws->c[drop], scale, ws->c[keep], &ws->nm))
        return PF_REJECTED;
    const double lk = ws->col_lo[keep], uk = ws->col_hi[keep];
    const double ld = ws->col_lo[drop], ud = ws->col_hi[drop];
    if (!box_valid(lk, uk) || !box_valid(ld, ud)) return PF_REJECTED;
    double lw, uw;
    scaled_box(scale, ld, ud, &lw, &uw);
    *lo = lk + lw;
    *hi = uk + uw;
    /* Finite bounds whose sum overflows would relax the problem. */
    const bool lo_finite = pf_finite(lk) && pf_finite(scale > 0.0 ? ld : ud);
    const bool hi_finite = pf_finite(uk) && pf_finite(scale > 0.0 ? ud : ld);
    return lo_finite == pf_finite(*lo) && hi_finite == pf_finite(*hi) ? PF_OK
                                                                      : PF_REJECTED;
}

static void record(PfWorkspace *ws, int32_t keep, int32_t drop, double scale)
{
    PfTape *tape = ws->tape;
    const PfColTag tk = ws->col_tag[keep], td = ws->col_tag[drop];
    pf_tape_begin(tape, PF_REC_MERGE);
    pf_tape_push(tape, keep, scale);
    pf_tape_push(tape, drop, 0.0);
    pf_tape_push(tape, pf_col_lower_usable(tk), ws->col_lo[keep]);
    pf_tape_push(tape, pf_col_upper_usable(tk), ws->col_hi[keep]);
    pf_tape_push(tape, pf_col_lower_usable(td), ws->col_lo[drop]);
    pf_tape_push(tape, pf_col_upper_usable(td), ws->col_hi[drop]);
    pf_tape_end(tape);
}

PfStatus pf_merge(PfWorkspace *ws, int32_t keep, int32_t drop, double scale)
{
    double lo, hi;
    const PfStatus status = check(ws, keep, drop, scale, &lo, &hi);
    if (status != PF_OK) return status;
    record(ws, keep, drop, scale);
    /* The cost of keep already prices the combination: c_drop = scale * c_keep. A
     * bound whose value stays is kept as it is (a sum may turn -0 into +0). */
    const double lk = ws->col_lo[keep], uk = ws->col_hi[keep];
    if (lo != lk || hi != uk)
        pf_ws_set_bounds(ws, keep, lo != lk ? lo : lk, hi != uk ? hi : uk);
    pf_ws_remove_col(ws, drop, PF_COL_SUBSTITUTED);
    return PF_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    double lo, hi;
    bool lo_usable, hi_usable;
} Box;

typedef struct
{
    int32_t keep, drop;
    double scale;
    Box k, d; /* the boxes of x_keep and x_drop before the merge */
} MergeRecord;

static MergeRecord decode(const PfRecord *r)
{
    MergeRecord m;
    m.keep = r->idx[0];
    m.scale = r->val[0];
    m.drop = r->idx[1];
    m.k = (Box) {r->val[2], r->val[3], r->idx[2] != 0, r->idx[3] != 0};
    m.d = (Box) {r->val[4], r->val[5], r->idx[4] != 0, r->idx[5] != 0};
    return m;
}

/* The box of w = scale * x_drop. */
static Box scaled_drop(const MergeRecord *m)
{
    Box w;
    scaled_box(m->scale, m->d.lo, m->d.hi, &w.lo, &w.hi);
    w.lo_usable = m->scale > 0.0 ? m->d.lo_usable : m->d.hi_usable;
    w.hi_usable = m->scale > 0.0 ? m->d.hi_usable : m->d.lo_usable;
    return w;
}

static bool near(double v, double bound, double tolerance)
{
    return fabs(v - bound) <= tolerance * (1.0 + fabs(bound));
}

/* Where x_keep should go when no multiplier decides (see the top of the file). */
static double preference(const MergeRecord *m, const Box *w, double v,
                         double tolerance)
{
    const Box *k = &m->k;
    if (k->hi_usable && w->hi_usable && near(v, k->hi + w->hi, tolerance))
        return k->hi;
    if (k->lo_usable && w->lo_usable && near(v, k->lo + w->lo, tolerance))
        return k->lo;
    if (k->lo_usable) return k->lo;
    if (k->hi_usable) return k->hi;
    if (w->lo_usable) return v - w->lo; /* x_drop at a bound */
    if (w->hi_usable) return v - w->hi;
    return v; /* x_drop = 0 */
}

/* Splits v = x_keep + w with x_keep in [l_k, u_k] and w in [l_w, u_w], x_keep as
 * close to `prefer` (finite) as both boxes allow. A v outside the merged box, by
 * the tolerance of the reduced point, leaves its excess on one of the two. */
static void split(const MergeRecord *m, const Box *w, double v, double prefer,
                  double *x)
{
    const double lo = pf_max(m->k.lo, v - w->hi), hi = pf_min(m->k.hi, v - w->lo);
    const double xk = pf_min(pf_max(prefer, lo), hi);
    x[m->keep] = xk;
    x[m->drop] = (v - xk) / m->scale;
}

static void undo_primal(const PfRecord *record, PfRecoverState *s)
{
    const MergeRecord m = decode(record);
    const Box w = scaled_drop(&m);
    const double v = s->x[m.keep];
    double prefer = preference(&m, &w, v, s->tolerance);
    /* In a primal-dual recovery the multiplier of the merged column decides, by
     * complementarity; it is final here, as the dual undo of this record follows. */
    if (s->kind == PREFOS_PRIMAL_DUAL)
    {
        const double z = s->z[m.keep];
        if (z > 0.0 && pf_finite(m.k.hi))
            prefer = m.k.hi;
        else if (z < 0.0 && pf_finite(m.k.lo))
            prefer = m.k.lo;
    }
    split(&m, &w, v, prefer, s->x);
}

/* z_keep = z and z_drop = scale * z, for the dual and for Farkas certificates. */
static void undo_multiplier(const PfRecord *record, PfRecoverState *s)
{
    const MergeRecord m = decode(record);
    s->z[m.drop] = m.scale * s->z[m.keep];
}

static void undo_ray(const PfRecord *record, PfRecoverState *s)
{
    const MergeRecord m = decode(record);
    const double d = s->x[m.keep], dd = d / m.scale;
    const bool keep_recedes = d > 0.0 ? !pf_finite(m.k.hi) : !pf_finite(m.k.lo);
    const bool drop_recedes = dd > 0.0 ? !pf_finite(m.d.hi) : !pf_finite(m.d.lo);
    const bool to_drop = !keep_recedes && drop_recedes;
    s->x[m.keep] = to_drop ? 0.0 : d;
    s->x[m.drop] = to_drop ? dd : 0.0;
}

const PfRecordOps pf_merge_ops = {
    "merge",         PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY,
    undo_primal,     undo_multiplier,
    undo_multiplier, undo_ray};
