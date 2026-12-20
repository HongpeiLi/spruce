/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* spruce_evaluate: optimality and certificate measures of a point (design §10).
 *
 * This is the independent check of recovered solutions: it reads only the public
 * problem and the definitions of spruce.h and shares no code with presolve or
 * recovery. Sums are compensated, without any cancellation threshold, so that the
 * residual of a nearly exact point is not drowned by the rounding of its terms. A
 * measure that cannot be computed reads +inf (objectives NaN), so a failed
 * evaluation never looks like a good point.
 *
 * Choices spruce.h leaves open:
 * - a nonnegative direct cone is a zero lower bound on its columns, which are then
 *   box columns with bounds [max(l, 0), u], as spruce.h prescribes;
 * - a certificate is a direction, so its measures must not depend on its length:
 *   FARKAS measures (y, z, affine_z) scaled to ||y|| + ||z|| + ||affine_z|| = 1 and
 *   RAY measures d scaled to ||d|| = 1 (infinity norms); otherwise a short enough
 *   non-certificate would pass every residual test;
 * - RAY divides each violation by 1 + the magnitude of the terms of the tested
 *   quantity: sum_j |a_j d_j| for a row, |d_j| for a bound, ||d_k||_2 for a direct
 *   cone block, the 2-norm of the row magnitudes of G_k d for an affine block, and
 *   the largest row magnitude of Q d + R'D(R d) for H d;
 * - spruce_evaluate_faces measures the multiplier of a cone with a face against the
 *   dual of the face, K ∩ {x_zero = 0}, exactly for the faces restrict_cone makes
 *   (sp_verify_face_distance); the face list is data the presolver hands over,
 *   and nothing of recovery is read. */

#include "check.h"
#include "cones.h"
#include "core/numerics.h"
#include "spruce/spruce.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
    const SpruceProblem *p;
    double *lower, *upper; /* column bounds, nonnegative cones folded in */
    unsigned char *conic;  /* member of a direct cone other than the orthant */
    double *ax, *ax_mag;   /* A x and the magnitude of its terms */
    double *gx, *gx_mag;   /* G x (+ h) */
    double *rx, *rx_mag;   /* R x */
    double *hx, *hx_mag;   /* H x (+ c) */
    double *aty, *gtz;     /* A'y and G'affine_z */
    double *x, *y, *z, *affine_z; /* a certificate scaled to unit length */
    double *block, *work;         /* one cone block; cone scratch */
    double *storage;
    SpAcc *acc; /* one accumulator per column */
    /* Faces (spruce_evaluate_faces): per direct and per affine cone, the offset of
     * its mask of zero slots in `zero`, or -1 for a cone measured whole. NULL
     * without faces. */
    int64_t *direct_face, *affine_face;
    unsigned char *zero;
} SpVerifyWork;

/* ---- Arithmetic
 * --------------------------------------------------------------------- */

/* The compensated value as it is: no cancellation threshold. */
static double acc_total(const SpAcc *acc)
{
    return acc->sum + acc->compensation;
}

/* The larger of a and b, NaN if either is: a measure that cannot be computed must
 * not vanish in a maximum. */
static double vmax(double a, double b)
{
    return a > b || isnan(a) ? a : b;
}

static double norm_inf(const double *v, int64_t n)
{
    double norm = 0.0;
    for (int64_t i = 0; i < n; ++i) norm = vmax(norm, fabs(v[i]));
    return norm;
}

static double fail_safe(double measure)
{
    return isnan(measure) ? INFINITY : measure;
}

static void fail(SpruceResiduals *r)
{
    r->primal_objective = r->dual_objective = NAN;
    r->objective_gap = r->primal_residual = r->dual_residual = INFINITY;
    r->dual_cone_residual = r->complementarity = r->certificate_value = INFINITY;
}

/* ---- Products
 * ----------------------------------------------------------------------- */

/* out = M v + shift (shift may be NULL); mag, if not NULL, receives the magnitude
 * sum |m_ij v_j| + |shift_i| of each row. */
static void multiply(const SpruceSparse *M, const double *v, const double *shift,
                     double *out, double *mag)
{
    for (int32_t i = 0; i < M->rows; ++i)
    {
        SpAcc acc = sp_acc(shift ? shift[i] : 0.0);
        for (int64_t q = M->row_start[i]; q < M->row_start[i + 1]; ++q)
            sp_acc_axpy(&acc, M->val[q], v[M->col[q]]);
        out[i] = acc_total(&acc);
        if (mag) mag[i] = acc.magnitude;
    }
}

/* out = M' v over n columns. */
static void multiply_transpose(const SpruceSparse *M, const double *v, int32_t n,
                               SpAcc *acc, double *out)
{
    for (int32_t j = 0; j < n; ++j) acc[j] = sp_acc(0.0);
    for (int32_t i = 0; i < M->rows; ++i)
        for (int64_t q = M->row_start[i]; q < M->row_start[i + 1]; ++q)
            sp_acc_axpy(&acc[M->col[q]], M->val[q], v[i]);
    for (int32_t j = 0; j < n; ++j) out[j] = acc_total(&acc[j]);
}

/* out = Q v + R'D(R v) + c (c may be NULL), given rv = R v. Q holds its upper
 * triangle, so an off-diagonal entry acts on both of its rows. */
static void hessian_multiply(SpVerifyWork *w, const double *v, const double *rv,
                             const double *c, double *out)
{
    const SpruceProblem *p = w->p;
    for (int32_t j = 0; j < p->n; ++j) w->acc[j] = sp_acc(c ? c[j] : 0.0);
    for (int32_t i = 0; i < p->Q.rows; ++i)
        for (int64_t q = p->Q.row_start[i]; q < p->Q.row_start[i + 1]; ++q)
        {
            const int32_t j = p->Q.col[q];
            sp_acc_axpy(&w->acc[i], p->Q.val[q], v[j]);
            if (j != i) sp_acc_axpy(&w->acc[j], p->Q.val[q], v[i]);
        }
    for (int32_t i = 0; i < p->R.rows; ++i)
    {
        const double weighted = p->D[i] * rv[i];
        for (int64_t q = p->R.row_start[i]; q < p->R.row_start[i + 1]; ++q)
            sp_acc_axpy(&w->acc[p->R.col[q]], p->R.val[q], weighted);
    }
    for (int32_t j = 0; j < p->n; ++j) out[j] = acc_total(&w->acc[j]);
}

/* The magnitude of the terms of (H v)_j through both products:
 * sum_k |Q_jk v_k| + sum_i |R_ij| |D_i| sum_k |R_ik v_k|, given the inner sums. */
static void hessian_magnitude(const SpVerifyWork *w, const double *v,
                              const double *rv_mag, double *out)
{
    const SpruceProblem *p = w->p;
    for (int32_t j = 0; j < p->n; ++j) out[j] = 0.0;
    for (int32_t i = 0; i < p->Q.rows; ++i)
        for (int64_t q = p->Q.row_start[i]; q < p->Q.row_start[i + 1]; ++q)
        {
            const int32_t j = p->Q.col[q];
            out[i] += fabs(p->Q.val[q] * v[j]);
            if (j != i) out[j] += fabs(p->Q.val[q] * v[i]);
        }
    for (int32_t i = 0; i < p->R.rows; ++i)
        for (int64_t q = p->R.row_start[i]; q < p->R.row_start[i + 1]; ++q)
            out[p->R.col[q]] += fabs(p->R.val[q]) * (fabs(p->D[i]) * rv_mag[i]);
}

/* x'Hx = x'Qx + (Rx)'D(Rx) from the upper triangle of Q, given rx = R x. */
static double quadratic(const SpVerifyWork *w, const double *x, const double *rx)
{
    const SpruceProblem *p = w->p;
    SpAcc acc = sp_acc(0.0);
    for (int32_t i = 0; i < p->Q.rows; ++i)
        for (int64_t q = p->Q.row_start[i]; q < p->Q.row_start[i + 1]; ++q)
        {
            const int32_t j = p->Q.col[q];
            const double twice = j == i ? 1.0 : 2.0;
            sp_acc_add(&acc, twice * p->Q.val[q] * x[i] * x[j]);
        }
    for (int32_t i = 0; i < p->R.rows; ++i)
        sp_acc_add(&acc, p->D[i] * rx[i] * rx[i]);
    return acc_total(&acc);
}

/* ---- Intervals
 * ---------------------------------------------------------------------- */

/* Distance from v to [l, u] relative to the magnitudes involved. */
static double interval_residual(double v, double l, double u)
{
    double scale = fabs(v);
    if (isfinite(l)) scale = vmax(scale, fabs(l));
    if (isfinite(u)) scale = vmax(scale, fabs(u));
    return vmax(vmax(0.0, l - v), v - u) / (1.0 + scale);
}

/* How far v is from the recession cone of [l, u]: a finite lower side requires
 * v >= 0 and a finite upper side v <= 0. */
static double recession_violation(double v, double l, double u)
{
    double violation = 0.0;
    if (isfinite(l)) violation = vmax(violation, -v);
    if (isfinite(u)) violation = vmax(violation, v);
    return violation;
}

/* The support function of [l, u] at s. A side at infinity contributes nothing: a
 * normal pointing to it is a dual cone violation, counted there. */
static double support(double s, double l, double u)
{
    if (s > 0.0) return isfinite(u) ? s * u : 0.0;
    if (s < 0.0) return isfinite(l) ? s * l : 0.0;
    return 0.0;
}

/* How far s is from every normal cone of [l, u]: a positive normal needs a finite
 * upper side and a negative one a finite lower side. */
static double sign_violation(double s, double l, double u)
{
    if (s > 0.0 && !isfinite(u)) return s;
    if (s < 0.0 && !isfinite(l)) return -s;
    return 0.0;
}

/* |s| times the gap between v and the side that s points to, both taken in absolute
 * value so that a violated side cannot offset another product. */
static double slack_product(double s, double v, double l, double u)
{
    if (s > 0.0 && isfinite(u)) return s * fabs(u - v);
    if (s < 0.0 && isfinite(l)) return -s * fabs(v - l);
    return 0.0;
}

/* ---- Cone blocks
 * -------------------------------------------------------------------- */

/* The distance of w->block to cone k, or to its dual when dual is set: to the dual
 * of its face when `face` (an offset into w->zero) is not -1. */
static double block_distance(SpVerifyWork *w, const SpruceCone *cone, bool dual,
                             const int64_t *face, int32_t k)
{
    if (dual && face && face[k] >= 0)
        return sp_verify_face_distance(cone, w->block, w->zero + face[k], w->work);
    return sp_verify_cone_distance(cone, w->block, dual, w->work);
}

/* The largest distance from sign * v_k to K_k, or to K_k* when dual is set, over the
 * direct cones other than the orthant, each divided by 1 + ||v_k||_2 when relative
 * is set. */
static double direct_cone_violation(SpVerifyWork *w, const double *v, double sign,
                                    bool dual, bool relative)
{
    const SpruceProblem *p = w->p;
    double worst = 0.0;
    for (int32_t k = 0; k < p->n_cones; ++k)
    {
        const SpruceCone *cone = &p->cones[k];
        if (cone->type == SPRUCE_NONNEGATIVE) continue;
        for (int32_t t = 0; t < cone->dim; ++t)
            w->block[t] = sign * v[cone->index[t]];
        double violation = block_distance(w, cone, dual, w->direct_face, k);
        if (relative) violation /= 1.0 + sp_verify_norm2(w->block, cone->dim);
        worst = vmax(worst, violation);
    }
    return worst;
}

/* The same over the affine blocks of v, stored block after block, each divided by
 * 1 + ||scale_k||_2 when scale is not NULL. */
static double affine_cone_violation(SpVerifyWork *w, const double *v, double sign,
                                    const double *scale, bool dual)
{
    const SpruceProblem *p = w->p;
    double worst = 0.0;
    int64_t row = 0;
    for (int32_t k = 0; k < p->n_affine; ++k)
    {
        const SpruceCone *cone = &p->affine[k];
        for (int32_t t = 0; t < cone->dim; ++t) w->block[t] = sign * v[row + t];
        double violation = block_distance(w, cone, dual, w->affine_face, k);
        if (scale) violation /= 1.0 + sp_verify_norm2(scale + row, cone->dim);
        worst = vmax(worst, violation);
        row += cone->dim;
    }
    return worst;
}

/* ---- Primal measures
 * ---------------------------------------------------------------- */

static double primal_residual(SpVerifyWork *w, const double *x)
{
    const SpruceProblem *p = w->p;
    double worst = 0.0;
    for (int32_t i = 0; i < p->A.rows; ++i)
        worst = vmax(worst,
                     interval_residual(w->ax[i], p->row_lower[i], p->row_upper[i]));
    for (int32_t j = 0; j < p->n; ++j)
        worst = vmax(worst, interval_residual(x[j], w->lower[j], w->upper[j]));
    worst = vmax(worst, direct_cone_violation(w, x, 1.0, false, true));
    return vmax(worst, affine_cone_violation(w, w->gx, 1.0, w->gx, false));
}

/* Objective and primal residual of x; leaves A x, G x + h and R x in the work and
 * returns x'Hx. */
static double evaluate_primal(SpVerifyWork *w, const double *x, SpruceResiduals *r)
{
    const SpruceProblem *p = w->p;
    multiply(&p->A, x, NULL, w->ax, NULL);
    multiply(&p->G, x, p->h, w->gx, NULL);
    multiply(&p->R, x, NULL, w->rx, NULL);
    const double xhx = quadratic(w, x, w->rx);
    SpAcc objective = sp_acc(p->c0);
    sp_acc_add(&objective, 0.5 * xhx);
    for (int32_t j = 0; j < p->n; ++j) sp_acc_axpy(&objective, p->c[j], x[j]);
    r->primal_objective = acc_total(&objective);
    r->primal_residual = primal_residual(w, x);
    return xhx;
}

/* ---- Dual measures
 * ------------------------------------------------------------------ */

typedef struct
{
    double stationarity; /* || grad + A'y + z + G'affine_z ||_inf */
    double scale;        /* the largest infinity norm of those four terms */
    double cone;         /* the largest normal or dual cone violation */
    double size;         /* max(||y||, ||z||, ||affine_z||), infinity norms */
    double support;      /* sum sigma(y_i) + sum over box columns sigma(z_j)
                            - affine_z'h */
} SpVerifyDual;

static double dual_cone_violation(SpVerifyWork *w, const SprucePointView *pt)
{
    const SpruceProblem *p = w->p;
    double worst = 0.0;
    for (int32_t i = 0; i < p->A.rows; ++i)
        worst =
            vmax(worst, sign_violation(pt->y[i], p->row_lower[i], p->row_upper[i]));
    for (int32_t j = 0; j < p->n; ++j)
        if (!w->conic[j])
            worst = vmax(worst, sign_violation(pt->z[j], w->lower[j], w->upper[j]));
    worst = vmax(worst, direct_cone_violation(w, pt->z, -1.0, true, false));
    return vmax(worst, affine_cone_violation(w, pt->affine_z, -1.0, NULL, true));
}

static double support_value(const SpVerifyWork *w, const SprucePointView *pt)
{
    const SpruceProblem *p = w->p;
    SpAcc acc = sp_acc(0.0);
    for (int32_t i = 0; i < p->A.rows; ++i)
        sp_acc_add(&acc, support(pt->y[i], p->row_lower[i], p->row_upper[i]));
    for (int32_t j = 0; j < p->n; ++j)
        if (!w->conic[j])
            sp_acc_add(&acc, support(pt->z[j], w->lower[j], w->upper[j]));
    for (int32_t i = 0; i < p->G.rows; ++i)
        sp_acc_axpy(&acc, -pt->affine_z[i], p->h[i]);
    return acc_total(&acc);
}

/* grad is the gradient of the objective for a solution and NULL for a Farkas
 * certificate. */
static void dual_measures(SpVerifyWork *w, const SprucePointView *pt,
                          const double *grad, SpVerifyDual *out)
{
    const SpruceProblem *p = w->p;
    const int32_t n = p->n;
    multiply_transpose(&p->A, pt->y, n, w->acc, w->aty);
    multiply_transpose(&p->G, pt->affine_z, n, w->acc, w->gtz);
    out->stationarity = 0.0;
    for (int32_t j = 0; j < n; ++j)
    {
        SpAcc acc = sp_acc(grad ? grad[j] : 0.0);
        sp_acc_add(&acc, w->aty[j]);
        sp_acc_add(&acc, pt->z[j]);
        sp_acc_add(&acc, w->gtz[j]);
        out->stationarity = vmax(out->stationarity, fabs(acc_total(&acc)));
    }
    out->scale = vmax(vmax(grad ? norm_inf(grad, n) : 0.0, norm_inf(w->aty, n)),
                      vmax(norm_inf(pt->z, n), norm_inf(w->gtz, n)));
    out->size = vmax(norm_inf(pt->y, p->A.rows),
                     vmax(norm_inf(pt->z, n), norm_inf(pt->affine_z, p->G.rows)));
    out->cone = dual_cone_violation(w, pt);
    out->support = support_value(w, pt);
}

static double complementarity_sum(const SpVerifyWork *w, const SprucePointView *pt)
{
    const SpruceProblem *p = w->p;
    SpAcc acc = sp_acc(0.0);
    for (int32_t i = 0; i < p->A.rows; ++i)
        sp_acc_add(&acc, slack_product(pt->y[i], w->ax[i], p->row_lower[i],
                                       p->row_upper[i]));
    for (int32_t j = 0; j < p->n; ++j)
        if (!w->conic[j])
            sp_acc_add(&acc,
                       slack_product(pt->z[j], pt->x[j], w->lower[j], w->upper[j]));
    for (int32_t k = 0; k < p->n_cones; ++k)
    {
        const SpruceCone *cone = &p->cones[k];
        if (cone->type == SPRUCE_NONNEGATIVE) continue;
        SpAcc dot = sp_acc(0.0);
        for (int32_t t = 0; t < cone->dim; ++t)
            sp_acc_axpy(&dot, pt->x[cone->index[t]], pt->z[cone->index[t]]);
        sp_acc_add(&acc, fabs(acc_total(&dot)));
    }
    int64_t row = 0;
    for (int32_t k = 0; k < p->n_affine; ++k)
    {
        SpAcc dot = sp_acc(0.0);
        for (int32_t t = 0; t < p->affine[k].dim; ++t, ++row)
            sp_acc_axpy(&dot, w->gx[row], pt->affine_z[row]);
        sp_acc_add(&acc, fabs(acc_total(&dot)));
    }
    return acc_total(&acc);
}

/* ---- Kinds
 * -------------------------------------------------------------------------- */

static void evaluate_primal_dual(SpVerifyWork *w, const SprucePointView *pt,
                                 SpruceResiduals *r)
{
    const SpruceProblem *p = w->p;
    const double xhx = evaluate_primal(w, pt->x, r);
    hessian_multiply(w, pt->x, w->rx, p->c, w->hx);
    SpVerifyDual dual;
    dual_measures(w, pt, w->hx, &dual);
    r->dual_residual = dual.stationarity / (1.0 + dual.scale);
    r->dual_cone_residual = dual.cone / (1.0 + dual.size);
    r->complementarity =
        complementarity_sum(w, pt) / (1.0 + fabs(r->primal_objective));
    /* The Wolfe dual: min_x f(x) + (A'y + z + G'affine_z)'x is attained where the
     * stationarity holds, at c0 - x'Hx / 2. */
    SpAcc objective = sp_acc(p->c0);
    sp_acc_add(&objective, -0.5 * xhx);
    sp_acc_add(&objective, -dual.support);
    r->dual_objective = acc_total(&objective);
    r->objective_gap = fabs(r->primal_objective - r->dual_objective) /
                       (1.0 + fabs(r->primal_objective) + fabs(r->dual_objective));
}

/* For feasible x, 0 = y'Ax + z'x + affine_z'Gx <= support, so a negative support
 * value proves infeasibility once the dual residuals vanish. */
static void evaluate_farkas(SpVerifyWork *w, const SprucePointView *pt,
                            SpruceResiduals *r)
{
    const SpruceProblem *p = w->p;
    const int32_t n = p->n, m = p->A.rows, g = p->G.rows;
    double length = norm_inf(pt->y, m) + norm_inf(pt->z, n);
    length += norm_inf(pt->affine_z, g);
    const double unit = length > 0.0 ? length : 1.0;
    for (int32_t i = 0; i < m; ++i) w->y[i] = pt->y[i] / unit;
    for (int32_t j = 0; j < n; ++j) w->z[j] = pt->z[j] / unit;
    for (int32_t i = 0; i < g; ++i) w->affine_z[i] = pt->affine_z[i] / unit;
    SprucePointView scaled;
    scaled.x = NULL;
    scaled.y = w->y;
    scaled.z = w->z;
    scaled.affine_z = w->affine_z;
    SpVerifyDual dual;
    dual_measures(w, &scaled, NULL, &dual);
    r->dual_residual = dual.stationarity / (1.0 + dual.scale);
    r->dual_cone_residual = dual.cone / (1.0 + dual.size);
    const double scaled_length =
        norm_inf(w->y, m) + norm_inf(w->z, n) + norm_inf(w->affine_z, g);
    r->certificate_value = dual.support / fmax(1e-300, scaled_length);
}

static double ray_residual(SpVerifyWork *w, const double *d)
{
    const SpruceProblem *p = w->p;
    double worst = 0.0;
    for (int32_t i = 0; i < p->A.rows; ++i)
        worst = vmax(
            worst, recession_violation(w->ax[i], p->row_lower[i], p->row_upper[i]) /
                       (1.0 + w->ax_mag[i]));
    for (int32_t j = 0; j < p->n; ++j)
        worst = vmax(worst, recession_violation(d[j], w->lower[j], w->upper[j]) /
                                (1.0 + fabs(d[j])));
    worst = vmax(worst, direct_cone_violation(w, d, 1.0, false, true));
    return vmax(worst, affine_cone_violation(w, w->gx, 1.0, w->gx_mag, false));
}

/* d proves unboundedness (of a feasible problem) when it is a recession direction
 * with H d = 0 and c'd < 0. */
static void evaluate_ray(SpVerifyWork *w, const double *direction,
                         SpruceResiduals *r)
{
    const SpruceProblem *p = w->p;
    const int32_t n = p->n;
    const double length = norm_inf(direction, n);
    if (length == 0.0) return; /* zero measures, and c'd = 0 proves nothing */
    double *d = w->x;
    for (int32_t j = 0; j < n; ++j) d[j] = direction[j] / length;
    multiply(&p->A, d, NULL, w->ax, w->ax_mag);
    multiply(&p->G, d, NULL, w->gx, w->gx_mag);
    multiply(&p->R, d, NULL, w->rx, w->rx_mag);
    r->primal_residual = ray_residual(w, d);
    hessian_multiply(w, d, w->rx, NULL, w->hx);
    hessian_magnitude(w, d, w->rx_mag, w->hx_mag);
    r->dual_residual = norm_inf(w->hx, n) / (1.0 + norm_inf(w->hx_mag, n));
    SpAcc slope = sp_acc(0.0);
    for (int32_t j = 0; j < n; ++j) sp_acc_axpy(&slope, p->c[j], d[j]);
    r->certificate_value =
        acc_total(&slope) / fmax(1e-300, norm_inf(p->c, n) * norm_inf(d, n));
}

/* ---- Work
 * --------------------------------------------------------------------------- */

static double *carve(double **next, int64_t count)
{
    double *start = *next;
    *next += count;
    return start;
}

static void cone_needs(const SpruceCone *cone, int64_t *block, int64_t *work)
{
    if (cone->dim > *block) *block = cone->dim;
    if (sp_verify_cone_work(cone) > *work) *work = sp_verify_cone_work(cone);
}

static SpruceStatus work_create(SpVerifyWork *w, const SpruceProblem *p)
{
    memset(w, 0, sizeof(*w));
    w->p = p;
    const int64_t n = p->n, m = p->A.rows, g = p->G.rows, k = p->R.rows;
    int64_t block = 0, work = 0;
    for (int32_t c = 0; c < p->n_cones; ++c) cone_needs(&p->cones[c], &block, &work);
    for (int32_t c = 0; c < p->n_affine; ++c)
        cone_needs(&p->affine[c], &block, &work);
    const int64_t count = 8 * n + 3 * m + 3 * g + 2 * k + block + work + 1;
    if ((uint64_t) count > SIZE_MAX / sizeof(double)) return SPRUCE_NO_MEMORY;
    w->storage = calloc((size_t) count, sizeof(double));
    w->acc = calloc((size_t) n + 1, sizeof(SpAcc));
    w->conic = calloc((size_t) n + 1, 1);
    if (!w->storage || !w->acc || !w->conic) return SPRUCE_NO_MEMORY;
    double *next = w->storage;
    w->lower = carve(&next, n);
    w->upper = carve(&next, n);
    w->hx = carve(&next, n);
    w->hx_mag = carve(&next, n);
    w->aty = carve(&next, n);
    w->gtz = carve(&next, n);
    w->x = carve(&next, n);
    w->z = carve(&next, n);
    w->ax = carve(&next, m);
    w->ax_mag = carve(&next, m);
    w->y = carve(&next, m);
    w->gx = carve(&next, g);
    w->gx_mag = carve(&next, g);
    w->affine_z = carve(&next, g);
    w->rx = carve(&next, k);
    w->rx_mag = carve(&next, k);
    w->block = carve(&next, block);
    w->work = carve(&next, work);
    for (int32_t j = 0; j < p->n; ++j)
    {
        w->lower[j] = p->col_lower[j];
        w->upper[j] = p->col_upper[j];
    }
    for (int32_t c = 0; c < p->n_cones; ++c)
        for (int32_t t = 0; t < p->cones[c].dim; ++t)
        {
            const int32_t j = p->cones[c].index[t];
            if (p->cones[c].type == SPRUCE_NONNEGATIVE)
                w->lower[j] = fmax(w->lower[j], 0.0);
            else
                w->conic[j] = 1;
        }
    return SPRUCE_OK;
}

static void work_destroy(SpVerifyWork *w)
{
    free(w->storage);
    free(w->acc);
    free(w->conic);
    free(w->direct_face);
    free(w->affine_face);
    free(w->zero);
}

/* Whether every face names a cone of the problem and slots within it. */
static bool faces_valid(const SpruceProblem *p, int32_t n_faces,
                        const SpruceFace *faces)
{
    if (n_faces < 0 || (n_faces > 0 && !faces)) return false;
    for (int32_t f = 0; f < n_faces; ++f)
    {
        const SpruceFace *face = &faces[f];
        const int32_t count = face->affine ? p->n_affine : p->n_cones;
        if (face->cone < 0 || face->cone >= count || face->n_zero < 0 ||
            (face->n_zero > 0 && !face->zero))
            return false;
        const int32_t dim =
            face->affine ? p->affine[face->cone].dim : p->cones[face->cone].dim;
        for (int32_t t = 0; t < face->n_zero; ++t)
            if (face->zero[t] < 0 || face->zero[t] >= dim) return false;
    }
    return true;
}

/* One offset per cone into a mask of zero slots for the cones the faces name, the
 * union of their slots. */
static SpruceStatus faces_create(SpVerifyWork *w, int32_t n_faces,
                                 const SpruceFace *faces)
{
    const SpruceProblem *p = w->p;
    if (n_faces == 0) return SPRUCE_OK;
    w->direct_face = malloc(((size_t) p->n_cones + 1) * sizeof(int64_t));
    w->affine_face = malloc(((size_t) p->n_affine + 1) * sizeof(int64_t));
    if (!w->direct_face || !w->affine_face) return SPRUCE_NO_MEMORY;
    for (int32_t k = 0; k < p->n_cones; ++k) w->direct_face[k] = -1;
    for (int32_t k = 0; k < p->n_affine; ++k) w->affine_face[k] = -1;
    int64_t slots = 0;
    for (int32_t f = 0; f < n_faces; ++f)
    {
        const SpruceFace *face = &faces[f];
        int64_t *offset = face->affine ? w->affine_face : w->direct_face;
        if (offset[face->cone] >= 0) continue;
        offset[face->cone] = slots;
        slots += face->affine ? p->affine[face->cone].dim : p->cones[face->cone].dim;
    }
    w->zero = calloc((size_t) slots + 1, 1);
    if (!w->zero) return SPRUCE_NO_MEMORY;
    for (int32_t f = 0; f < n_faces; ++f)
    {
        const SpruceFace *face = &faces[f];
        const int64_t *offset = face->affine ? w->affine_face : w->direct_face;
        for (int32_t t = 0; t < face->n_zero; ++t)
            w->zero[offset[face->cone] + face->zero[t]] = 1;
    }
    return SPRUCE_OK;
}

/* ---- Entry
 * -------------------------------------------------------------------------- */

static void evaluate(SpVerifyWork *w, SpruceRecovery kind, const SprucePointView *pt,
                     SpruceResiduals *r)
{
    memset(r, 0, sizeof(*r));
    switch (kind)
    {
        case SPRUCE_PRIMAL:
            evaluate_primal(w, pt->x, r);
            break;
        case SPRUCE_PRIMAL_DUAL:
            evaluate_primal_dual(w, pt, r);
            break;
        case SPRUCE_FARKAS:
            evaluate_farkas(w, pt, r);
            break;
        case SPRUCE_RAY:
            evaluate_ray(w, pt->x, r);
            break;
    }
    r->objective_gap = fail_safe(r->objective_gap);
    r->primal_residual = fail_safe(r->primal_residual);
    r->dual_residual = fail_safe(r->dual_residual);
    r->dual_cone_residual = fail_safe(r->dual_cone_residual);
    r->complementarity = fail_safe(r->complementarity);
    r->certificate_value = fail_safe(r->certificate_value);
}

SPRUCE_API SpruceStatus spruce_evaluate_faces(
    const SpruceProblem *problem, SpruceRecovery kind, const SprucePointView *point,
    int32_t n_faces, const SpruceFace *faces, SpruceResiduals *residuals)
{
    if (!residuals) return SPRUCE_INVALID;
    fail(residuals);
    if (!problem || !point || problem->n < 0) return SPRUCE_INVALID;
    int32_t *mark = malloc(((size_t) problem->n + 1) * sizeof(int32_t));
    if (!mark) return SPRUCE_NO_MEMORY;
    const bool valid = sp_verify_check_problem(problem, mark) &&
                       sp_verify_check_point(problem, kind, point) &&
                       faces_valid(problem, n_faces, faces);
    free(mark);
    if (!valid) return SPRUCE_INVALID;
    /* A point with a NaN or an infinite entry is not a point of the problem: its
     * measures stay at their failure values. */
    if (!sp_verify_point_finite(problem, kind, point)) return SPRUCE_OK;
    SpVerifyWork w;
    SpruceStatus status = work_create(&w, problem);
    if (status == SPRUCE_OK) status = faces_create(&w, n_faces, faces);
    if (status == SPRUCE_OK) evaluate(&w, kind, point, residuals);
    work_destroy(&w);
    return status;
}

SPRUCE_API SpruceStatus spruce_evaluate(const SpruceProblem *problem,
                                        SpruceRecovery kind,
                                        const SprucePointView *point,
                                        SpruceResiduals *residuals)
{
    return spruce_evaluate_faces(problem, kind, point, 0, NULL, residuals);
}
