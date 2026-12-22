/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The geometry of the cones. A slice is accepted in K* only when its test clears a
 * bound on its own rounding error, so that the exact vector, as stored, is a member:
 * - SOC: t - ||x|| >= gamma_{n+4} (t + ||x||), the norm computed after an exact
 *   scaling by a power of two, which bounds its relative error by about
 *   gamma_{n/2+3};
 * - RSOC: u, v >= 0 by sign and 2uv - ||x||^2 >= gamma_{n+4} (2uv + ||x||^2), every
 *   term with a relative error of at most gamma_{n+1}, plus underflow;
 * - PSD: on the indices the slice touches, a zero diagonal needs a zero row
 *   (exact); the rest, scaled by powers of two to a unit diagonal, is positive
 *   definite when a floating-point Cholesky factorization of it shifted by tau
 *   succeeds (Rump's criterion), tau covering the factorization, gamma_{k+1} tr /
 *   (1 - 2 gamma_{k+1}), and the rounding of sigma_ij / sqrt 2 by Weyl's
 *   inequality, gamma_2 times the largest off-diagonal row sum;
 * - EXP and POW: the defining inequality in log form, with a margin of 16 eps times
 *   one plus the magnitude of its terms, which bounds the error of the logs, the
 *   quotient and the sums.
 * Slices decided by exact comparisons alone (signs, an SOC slice with one tail
 * entry) are members on the boundary; every certificate that needs arithmetic
 * certifies a strict inequality, so it is interior. Repairs and envelopes use small
 * dense Cholesky factorizations and the cyclic Jacobi method, with the iteration
 * limits geometry_* of options.def (sp_fixed). */

#include "cone_geometry.h"
#include "options/options.h"

#include <float.h>
#include <math.h>
#include <stddef.h>

#define SP_GEOM_U (0.5 * DBL_EPSILON) /* unit roundoff */
#define SP_GEOM_SQRT1_2 0.70710678118654752440
#define SP_GEOM_LOG_MARGIN (16.0 * DBL_EPSILON)

/* gamma_k = k u / (1 - k u): k roundings stay within it, relatively. */
SP_HD static double gamma_k(double k)
{
    return k * SP_GEOM_U / (1.0 - k * SP_GEOM_U);
}

/* e with 2^(e - 1) <= x < 2^e for finite x > 0: scaling by 2^-e is exact (barring
 * underflow) and brings x into [0.5, 1). */
SP_HD static int exponent_of(double x)
{
    int e = 0;
    (void) frexp(x, &e);
    return e;
}

/* The point of [lo, hi] nearest to zero. */
SP_HD static double nearest_zero(double lo, double hi)
{
    return lo > 0.0 ? lo : hi < 0.0 ? hi : 0.0;
}

SP_HD static int32_t slot_at(SpSlice s, int32_t k)
{
    return s.slot ? s.slot[k] : k;
}

/* The first three coordinates of sign * s, for the cones of dimension three. */
SP_HD static bool read3(SpSlice s, double sign, double v[3])
{
    v[0] = v[1] = v[2] = 0.0;
    for (int32_t k = 0; k < s.n; ++k)
    {
        const int32_t t = slot_at(s, k);
        if (t < 0 || t > 2 || !isfinite(s.val[k])) return false;
        v[t] = sign * s.val[k];
    }
    return true;
}

/* ---- Certified tests ---------------------------------------------------- */

SP_HD static SpDual nonnegative_dual(const SpConeShape *cone, SpSlice s, double sign)
{
    int32_t positive = 0;
    for (int32_t k = 0; k < s.n; ++k)
    {
        const double v = sign * s.val[k];
        if (!(v >= 0.0)) return SP_DUAL_UNCERTIFIED;
        positive += v > 0.0;
    }
    return positive == cone->dim ? SP_DUAL_INTERIOR : SP_DUAL_BOUNDARY;
}

SP_HD static SpDual soc_dual(SpSlice s, double sign)
{
    double t = 0.0, big = 0.0, single = 0.0;
    int32_t tail = 0;
    for (int32_t k = 0; k < s.n; ++k)
    {
        const double v = sign * s.val[k];
        if (!isfinite(v)) return SP_DUAL_UNCERTIFIED;
        if (slot_at(s, k) == 0)
            t = v;
        else if (v != 0.0)
        {
            ++tail;
            single = fabs(v);
            big = fmax(big, single);
        }
    }
    if (tail == 0)
        return t > 0.0 ? SP_DUAL_INTERIOR
                       : (t == 0.0 ? SP_DUAL_BOUNDARY : SP_DUAL_UNCERTIFIED);
    if (!(t > 0.0)) return SP_DUAL_UNCERTIFIED;
    if (tail == 1) /* exact */
        return t > single ? SP_DUAL_INTERIOR
                          : (t == single ? SP_DUAL_BOUNDARY : SP_DUAL_UNCERTIFIED);
    const int e = exponent_of(fmax(t, big));
    double sum = 0.0;
    for (int32_t k = 0; k < s.n; ++k)
        if (slot_at(s, k) != 0)
        {
            const double w = ldexp(s.val[k], -e);
            sum += w * w;
        }
    const double T = ldexp(t, -e), N = sqrt(sum);
    return T - N >= gamma_k(tail + 4.0) * (T + N) ? SP_DUAL_INTERIOR
                                                  : SP_DUAL_UNCERTIFIED;
}

SP_HD static SpDual rsoc_dual(SpSlice s, double sign)
{
    double u = 0.0, v = 0.0, big = 0.0;
    int32_t tail = 0;
    for (int32_t k = 0; k < s.n; ++k)
    {
        const double w = sign * s.val[k];
        const int32_t t = slot_at(s, k);
        if (!isfinite(w)) return SP_DUAL_UNCERTIFIED;
        if (t == 0)
            u = w;
        else if (t == 1)
            v = w;
        else if (w != 0.0)
        {
            ++tail;
            big = fmax(big, fabs(w));
        }
    }
    if (u < 0.0 || v < 0.0) return SP_DUAL_UNCERTIFIED;
    if (tail == 0) return u > 0.0 && v > 0.0 ? SP_DUAL_INTERIOR : SP_DUAL_BOUNDARY;
    if (!(u > 0.0 && v > 0.0)) return SP_DUAL_UNCERTIFIED;
    const int e = exponent_of(fmax(fmax(u, v), big));
    double q = 0.0;
    for (int32_t k = 0; k < s.n; ++k)
        if (slot_at(s, k) > 1)
        {
            const double w = ldexp(s.val[k], -e);
            q += w * w;
        }
    const double p = 2.0 * (ldexp(u, -e) * ldexp(v, -e));
    const double need = gamma_k(tail + 4.0) * (p + q) + (tail + 4.0) * DBL_TRUE_MIN;
    return p - q >= need ? SP_DUAL_INTERIOR : SP_DUAL_UNCERTIFIED;
}

/* Exponential dual cone: -u exp(v / u) <= e w with u < 0, or u = 0, v, w >= 0. In
 * log form, 1 - (log(-u) - log w) - v / u >= 0. */
SP_HD static SpDual exp_dual3(const double d[3])
{
    const double u = d[0], v = d[1], w = d[2];
    if (!isfinite(u) || !isfinite(v) || !isfinite(w) || u > 0.0)
        return SP_DUAL_UNCERTIFIED;
    if (u == 0.0)
        return v >= 0.0 && w >= 0.0 ? SP_DUAL_BOUNDARY : SP_DUAL_UNCERTIFIED;
    if (!(w > 0.0)) return SP_DUAL_UNCERTIFIED;
    const double r = v / u;
    if (r == -INFINITY) return SP_DUAL_INTERIOR; /* exp(v / u) underflows to 0 */
    if (!isfinite(r)) return SP_DUAL_UNCERTIFIED;
    const double lu = log(-u), lw = log(w);
    const double g = 1.0 - (lu - lw) - r;
    const double err = SP_GEOM_LOG_MARGIN * (1.0 + fabs(lu) + fabs(lw) + fabs(r));
    return g > err ? SP_DUAL_INTERIOR : SP_DUAL_UNCERTIFIED;
}

/* Exponential cone: y exp(x / y) <= z with y > 0, or y = 0, x <= 0, z >= 0. In log
 * form, (log z - log y) - x / y >= 0. */
SP_HD static SpDual exp_primal3(const double p[3])
{
    const double x = p[0], y = p[1], z = p[2];
    if (!isfinite(x) || !isfinite(y) || !isfinite(z) || y < 0.0)
        return SP_DUAL_UNCERTIFIED;
    if (y == 0.0)
        return x <= 0.0 && z >= 0.0 ? SP_DUAL_BOUNDARY : SP_DUAL_UNCERTIFIED;
    if (!(z > 0.0)) return SP_DUAL_UNCERTIFIED;
    const double r = x / y;
    if (r == -INFINITY) return SP_DUAL_INTERIOR;
    if (!isfinite(r)) return SP_DUAL_UNCERTIFIED;
    const double ly = log(y), lz = log(z);
    const double g = (lz - ly) - r;
    const double err = SP_GEOM_LOG_MARGIN * (1.0 + fabs(ly) + fabs(lz) + fabs(r));
    return g > err ? SP_DUAL_INTERIOR : SP_DUAL_UNCERTIFIED;
}

/* Power cone, (u / a)^alpha (v / b)^(1 - alpha) >= |w| with u, v >= 0, where a = b =
 * 1 for the cone and a = alpha, b = 1 - alpha for its dual. In log form, alpha (log
 * u - log a) + (1 - alpha) (log v - log b) - log |w| >= 0. */
SP_HD static SpDual pow_test3(const double d[3], double alpha, bool dual)
{
    const double u = d[0], v = d[1], w = d[2];
    if (!isfinite(u) || !isfinite(v) || !isfinite(w) || u < 0.0 || v < 0.0)
        return SP_DUAL_UNCERTIFIED;
    if (w == 0.0) return u > 0.0 && v > 0.0 ? SP_DUAL_INTERIOR : SP_DUAL_BOUNDARY;
    if (!(u > 0.0 && v > 0.0)) return SP_DUAL_UNCERTIFIED;
    const double la = dual ? log(alpha) : 0.0, lb = dual ? log1p(-alpha) : 0.0;
    const double lu = log(u), lv = log(v), lw = log(fabs(w));
    const double g = alpha * (lu - la) + (1.0 - alpha) * (lv - lb) - lw;
    const double err = SP_GEOM_LOG_MARGIN *
                       (1.0 + fabs(lu) + fabs(la) + fabs(lv) + fabs(lb) + fabs(lw));
    return g > err ? SP_DUAL_INTERIOR : SP_DUAL_UNCERTIFIED;
}

/* ---- PSD ---------------------------------------------------------------- */

SP_HD static void sift_down(int32_t *a, int32_t root, int32_t n)
{
    for (;;)
    {
        int32_t child = 2 * root + 1;
        if (child >= n) return;
        if (child + 1 < n && a[child + 1] > a[child]) ++child;
        if (a[root] >= a[child]) return;
        const int32_t t = a[root];
        a[root] = a[child];
        a[child] = t;
        root = child;
    }
}

/* Heapsort: in place, without recursion, O(n log n). */
SP_HD static void sort_ints(int32_t *a, int32_t n)
{
    for (int32_t root = n / 2 - 1; root >= 0; --root) sift_down(a, root, n);
    for (int32_t end = n - 1; end > 0; --end)
    {
        const int32_t t = a[0];
        a[0] = a[end];
        a[end] = t;
        sift_down(a, 0, end);
    }
}

/* The matrix indices a PSD slice touches. pair holds the indices i >= j of each
 * entry, decoded once; idx (sorted) is NULL for a dense slice, whose touched index t
 * is t; pos[t] is the position of index t in I, the indices with a positive
 * diagonal, or -1. A sparse slice that passes touches only I (below), so its idx is
 * I and pos[t] = t; map, when the scratch holds one, takes an index to its place in
 * idx (-1 outside), and a search does otherwise. */
typedef struct
{
    int32_t k, n_index, n_off;
    const int32_t *pair, *idx, *map;
    int32_t *pos;
} PsdIndices;

SP_HD static int32_t psd_local(const PsdIndices *g, int32_t i)
{
    if (!g->idx) return i;
    if (g->map) return g->map[i];
    int32_t lo = 0, hi = g->k - 1;
    while (lo < hi)
    {
        const int32_t mid = lo + (hi - lo) / 2;
        if (g->idx[mid] < i)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* The place of index i in idx, or -1 when the slice does not touch it. */
SP_HD static int32_t psd_find(const PsdIndices *g, int32_t i)
{
    const int32_t t = psd_local(g, i);
    return t >= 0 && t < g->k && (!g->idx || g->idx[t] == i) ? t : -1;
}

/* Collects the touched indices and I. Fails, exactly, on a nonfinite or negative
 * diagonal entry and on an off-diagonal entry in a row whose diagonal is zero, the
 * signs before anything is sorted: a sparse slice sorts its positive diagonals
 * alone (O(n log n) in the diagonal entries, O(1) per other entry when the order is
 * at most 2n + 4, a search otherwise), and an off-diagonal entry outside I x I
 * fails. */
SP_HD static bool psd_indices(const SpConeShape *cone, SpSlice s, double sign,
                              int32_t *ints, PsdIndices *g)
{
    int32_t *pair = ints, k = 0;
    for (int32_t e = 0; e < s.n; ++e)
    {
        if (!isfinite(s.val[e])) return false;
        sp_geometry_psd_pair(slot_at(s, e), &pair[2 * e], &pair[2 * e + 1]);
        if (pair[2 * e] == pair[2 * e + 1] && sign * s.val[e] < 0.0) return false;
    }
    g->pair = pair;
    g->map = NULL;
    g->n_off = 0;
    if (s.slot)
    {
        int32_t *idx = ints + 2 * (int64_t) s.n;
        for (int32_t e = 0; e < s.n; ++e)
            if (pair[2 * e] == pair[2 * e + 1] && sign * s.val[e] > 0.0)
                idx[k++] = pair[2 * e];
        sort_ints(idx, k);
        int32_t unique = 0;
        for (int32_t t = 0; t < k; ++t)
            if (unique == 0 || idx[t] != idx[unique - 1]) idx[unique++] = idx[t];
        g->idx = idx;
        g->k = g->n_index = k = unique;
        g->pos = ints + 3 * (int64_t) s.n;
        for (int32_t t = 0; t < k; ++t) g->pos[t] = t;
        if (cone->order <= 2 * (int64_t) s.n + 4)
        {
            int32_t *map = ints + 4 * (int64_t) s.n;
            for (int32_t i = 0; i < cone->order; ++i) map[i] = -1;
            for (int32_t t = 0; t < k; ++t) map[idx[t]] = t;
            g->map = map;
        }
        for (int32_t e = 0; e < s.n; ++e)
        {
            const int32_t i = pair[2 * e], j = pair[2 * e + 1];
            if (s.val[e] == 0.0 || i == j) continue;
            if (psd_find(g, i) < 0 || psd_find(g, j) < 0) return false;
            ++g->n_off;
        }
        return true;
    }
    k = cone->order;
    g->idx = NULL;
    g->pos = ints + 2 * (int64_t) s.n;
    g->k = k;
    for (int32_t t = 0; t < k; ++t) g->pos[t] = -1;
    for (int32_t e = 0; e < s.n; ++e)
        if (pair[2 * e] == pair[2 * e + 1] && sign * s.val[e] > 0.0)
            g->pos[pair[2 * e]] = -2;
    g->n_index = 0;
    for (int32_t t = 0; t < k; ++t)
        if (g->pos[t] == -2) g->pos[t] = g->n_index++;
    for (int32_t e = 0; e < s.n; ++e)
    {
        const int32_t i = pair[2 * e], j = pair[2 * e + 1];
        if (s.val[e] == 0.0 || i == j) continue;
        if (g->pos[i] < 0 || g->pos[j] < 0) return false;
        ++g->n_off;
    }
    return true;
}

/* Floating-point Cholesky factorization a = L L' in place (lower triangle of the
 * row-major n x n a); false when a pivot is not positive. */
SP_HD static bool cholesky(int32_t n, double *a)
{
    for (int32_t j = 0; j < n; ++j)
    {
        double *aj = a + (int64_t) j * n;
        double d = aj[j];
        for (int32_t k = 0; k < j; ++k) d -= aj[k] * aj[k];
        if (!(d > 0.0)) return false;
        d = sqrt(d);
        aj[j] = d;
        for (int32_t i = j + 1; i < n; ++i)
        {
            double *ai = a + (int64_t) i * n;
            double t = ai[j];
            for (int32_t k = 0; k < j; ++k) t -= ai[k] * aj[k];
            ai[j] = t / d;
        }
    }
    return true;
}

/* Rump's criterion (BIT 46, 2006): a symmetric a is positive definite when the
 * floating-point Cholesky factorization of a - tau I succeeds, tau at least
 * gamma_{n+1} tr(a) / (1 - 2 gamma_{n+1}) plus an underflow term; the shift is
 * inflated so that the computed diagonal does not exceed a_ii - tau. `extra` is
 * added to tau. Destroys a. */
SP_HD static bool rump_definite(int32_t n, double *a, double extra)
{
    double trace = 0.0, top = 0.0;
    for (int32_t i = 0; i < n; ++i)
    {
        trace += a[(int64_t) i * n + i];
        top = fmax(top, a[(int64_t) i * n + i]);
    }
    const double g = gamma_k(n + 1.0);
    const double tau = (g / (1.0 - 2.0 * g) * trace * (1.0 + gamma_k(n + 4.0)) +
                        extra + 4.0 * n * (2.0 * (n + 2.0) + top) * DBL_TRUE_MIN) *
                       (1.0 + 4.0 * SP_GEOM_U);
    for (int32_t i = 0; i < n; ++i)
    {
        double *aii = &a[(int64_t) i * n + i];
        *aii -= tau + 2.0 * SP_GEOM_U * *aii;
    }
    return cholesky(n, a);
}

SP_HD static SpDual psd_dual(const SpConeShape *cone, SpSlice s, double sign,
                             SpGeometryWork w, int32_t *index, int32_t *n_index)
{
    PsdIndices g;
    *n_index = 0;
    if (!psd_indices(cone, s, sign, w.ints, &g)) return SP_DUAL_UNCERTIFIED;
    const int32_t n = g.n_index;
    *n_index = n;
    if (index)
        for (int32_t t = 0; t < g.k; ++t)
            if (g.pos[t] >= 0) index[g.pos[t]] = g.idx ? g.idx[t] : t;
    const SpDual member = n == cone->order ? SP_DUAL_INTERIOR : SP_DUAL_BOUNDARY;
    if (g.n_off == 0) return member; /* a diagonal slice, by signs */
    /* The block on I, scaled by 2^h_p on both sides so that its diagonal lies in
     * [0.25, 2): congruence keeps definiteness, and powers of two are exact. */
    double *a = w.doubles, *h = w.doubles + (int64_t) n * n;
    for (int64_t t = 0; t < (int64_t) n * n; ++t) a[t] = 0.0;
    for (int32_t e = 0; e < s.n; ++e)
    {
        const int32_t i = g.pair[2 * e], j = g.pair[2 * e + 1];
        const double v = sign * s.val[e];
        if (i != j || v == 0.0) continue;
        const int32_t p = g.pos[psd_local(&g, i)];
        h[p] = (double) (-exponent_of(v) / 2);
        a[(int64_t) p * n + p] = ldexp(v, 2 * (int) h[p]);
    }
    for (int32_t e = 0; e < s.n; ++e)
    {
        const int32_t i = g.pair[2 * e], j = g.pair[2 * e + 1];
        const double v = sign * s.val[e];
        if (i == j || v == 0.0) continue;
        const int32_t p = g.pos[psd_local(&g, i)], q = g.pos[psd_local(&g, j)];
        a[(int64_t) p * n + q] = a[(int64_t) q * n + p] =
            ldexp(v, (int) h[p] + (int) h[q]) * SP_GEOM_SQRT1_2;
    }
    /* sigma_ij / sqrt 2 is rounded: the exact block differs by at most gamma_2 of
     * each off-diagonal entry, and by Weyl's inequality its eigenvalues by at most
     * the largest row sum of that, plus underflow. */
    double rows = 0.0;
    for (int32_t p = 0; p < n; ++p)
    {
        double r = 0.0;
        for (int32_t q = 0; q < n; ++q)
            if (q != p) r += fabs(a[(int64_t) p * n + q]);
        rows = fmax(rows, r);
    }
    const double extra = gamma_k(3.0) * rows + n * DBL_TRUE_MIN;
    return rump_definite(n, a, extra) ? member : SP_DUAL_UNCERTIFIED;
}

/* ---- Membership, support, faces ----------------------------------------- */

SP_HD SpGeometrySize sp_geometry_slice_work(const SpConeShape *cone, int32_t n)
{
    SpGeometrySize size = {0, 0};
    if (cone->type != SPRUCE_PSD) return size;
    const int64_t k = n < cone->order ? n : cone->order;
    size.ints = 6 * (int64_t) n + 4;
    size.doubles = k * k + k;
    return size;
}

SP_HD SpDual sp_geometry_dual(const SpConeShape *cone, SpSlice s, double sign,
                              SpGeometryWork work)
{
    double v[3];
    int32_t n_index;
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
            return nonnegative_dual(cone, s, sign);
        case SPRUCE_SOC:
            return soc_dual(s, sign);
        case SPRUCE_RSOC:
            return rsoc_dual(s, sign);
        case SPRUCE_PSD:
            return psd_dual(cone, s, sign, work, NULL, &n_index);
        case SPRUCE_EXP:
            return read3(s, sign, v) ? exp_dual3(v) : SP_DUAL_UNCERTIFIED;
        case SPRUCE_POW:
            return read3(s, sign, v) ? pow_test3(v, cone->alpha, true)
                                     : SP_DUAL_UNCERTIFIED;
    }
    return SP_DUAL_UNCERTIFIED;
}

SP_HD unsigned sp_geometry_support(const SpConeShape *cone, SpSlice s,
                                   SpGeometryWork work)
{
    double dot = 0.0, mag = 0.0;
    bool zero = true;
    for (int32_t k = 0; k < s.n; ++k)
    {
        if (!isfinite(s.val[k])) return 0;
        if (s.val[k] == 0.0) continue;
        zero = false;
        const double t = s.val[k] * sp_geometry_probe(cone, slot_at(s, k));
        dot += t;
        mag += fabs(t);
    }
    if (zero) return SP_SUPPORT_BELOW | SP_SUPPORT_ABOVE;
    /* Every product exactly 0 (the weights are 0 and ±1): a nonzero slice with
     * <sigma, e> = 0 lies in neither K* nor -K*. */
    if (mag == 0.0) return 0;
    const double err = gamma_k(s.n + 2.0) * mag;
    unsigned flags = 0;
    for (int side = 0; side < 2; ++side)
    {
        const double sign = side == 0 ? 1.0 : -1.0;
        if (sign * dot < -err) continue;
        const SpDual d = sp_geometry_dual(cone, s, sign, work);
        if (d == SP_DUAL_UNCERTIFIED) continue;
        flags |= side == 0 ? SP_SUPPORT_BELOW : SP_SUPPORT_ABOVE;
        if (d == SP_DUAL_INTERIOR) flags |= SP_SUPPORT_INTERIOR;
    }
    return flags;
}

SP_HD SpFace sp_geometry_face(const SpConeShape *cone, SpSlice s, double sign,
                              int32_t *index, SpGeometryWork work)
{
    SpFace face = {SP_FACE_NONE, 0};
    int32_t n_index = 0;
    const SpDual d = cone->type == SPRUCE_PSD
                         ? psd_dual(cone, s, sign, work, index, &n_index)
                         : sp_geometry_dual(cone, s, sign, work);
    if (d == SP_DUAL_UNCERTIFIED) return face;
    if (d == SP_DUAL_INTERIOR)
    {
        face.kind = SP_FACE_COLLAPSE;
        face.n_index = n_index;
        return face;
    }
    /* A boundary member is decided by signs: its nonzero coordinates name the
     * face. */
    double v[3] = {0.0, 0.0, 0.0};
    if (cone->type != SPRUCE_PSD)
        for (int32_t k = 0; k < s.n; ++k)
            if (slot_at(s, k) < 3) v[slot_at(s, k)] = sign * s.val[k];
    switch (cone->type)
    {
        case SPRUCE_RSOC: /* the tail is zero */
            if (v[0] > 0.0 && v[1] == 0.0) face.kind = SP_FACE_RSOC_U;
            if (v[1] > 0.0 && v[0] == 0.0) face.kind = SP_FACE_RSOC_V;
            break;
        case SPRUCE_PSD:
            if (n_index > 0) face.kind = SP_FACE_PSD;
            face.n_index = n_index;
            break;
        case SPRUCE_EXP: /* (0, a, c), a, c >= 0 */
            if (v[2] > 0.0)
                face.kind = SP_FACE_EXP_YZ;
            else if (v[1] > 0.0)
                face.kind = SP_FACE_EXP_Y;
            break;
        case SPRUCE_POW: /* z = 0 and x or y zero */
            if (v[0] > 0.0) face.kind = SP_FACE_POW_X;
            if (v[1] > 0.0) face.kind = SP_FACE_POW_Y;
            break;
        default: /* an SOC ray or a partial orthant: not an SpFaceKind */
            break;
    }
    return face;
}

SP_HD static bool in_sorted(const int32_t *a, int32_t n, int32_t x)
{
    int32_t lo = 0, hi = n;
    while (lo < hi)
    {
        const int32_t mid = lo + (hi - lo) / 2;
        if (a[mid] < x)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < n && a[lo] == x;
}

SP_HD SpRole sp_geometry_role(const SpConeShape *cone, const SpFace *face,
                              const int32_t *index, int32_t slot)
{
    int32_t i, j;
    switch (face->kind)
    {
        case SP_FACE_NONE:
            return SP_ROLE_KEPT;
        case SP_FACE_COLLAPSE:
            return SP_ROLE_ZERO;
        case SP_FACE_RSOC_U:
            return slot == 1 ? SP_ROLE_NONNEGATIVE : SP_ROLE_ZERO;
        case SP_FACE_RSOC_V:
            return slot == 0 ? SP_ROLE_NONNEGATIVE : SP_ROLE_ZERO;
        case SP_FACE_PSD:
            sp_geometry_psd_pair(slot, &i, &j);
            if (in_sorted(index, face->n_index, i) ||
                in_sorted(index, face->n_index, j))
                return SP_ROLE_ZERO;
            return cone->order - face->n_index == 1 ? SP_ROLE_NONNEGATIVE
                                                    : SP_ROLE_KEPT;
        case SP_FACE_EXP_Y:
            return slot == 1   ? SP_ROLE_ZERO
                   : slot == 0 ? SP_ROLE_NONPOSITIVE
                               : SP_ROLE_NONNEGATIVE;
        case SP_FACE_EXP_YZ:
            return slot == 0 ? SP_ROLE_NONPOSITIVE : SP_ROLE_ZERO;
        case SP_FACE_POW_X:
            return slot == 1 ? SP_ROLE_NONNEGATIVE : SP_ROLE_ZERO;
        case SP_FACE_POW_Y:
            return slot == 0 ? SP_ROLE_NONNEGATIVE : SP_ROLE_ZERO;
    }
    return SP_ROLE_KEPT;
}

SP_HD int32_t sp_geometry_reduced_order(const SpConeShape *cone, const SpFace *face)
{
    if (cone->type != SPRUCE_PSD) return 0;
    if (face->kind == SP_FACE_NONE) return cone->order;
    if (face->kind != SP_FACE_PSD) return 0;
    const int32_t left = cone->order - face->n_index;
    return left >= 2 ? left : 0;
}

/* ---- Dense symmetric eigenvalues ---------------------------------------- */

/* Cyclic Jacobi on the symmetric row-major n x n a, which ends diagonal with the
 * eigenvalues on its diagonal; v, unless NULL, receives the eigenvectors as
 * columns. */
SP_HD static void jacobi(int32_t n, double *a, double *v)
{
    if (v)
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < n; ++j) v[(int64_t) i * n + j] = i == j;
    double norm = 0.0;
    for (int64_t k = 0; k < (int64_t) n * n; ++k) norm += a[k] * a[k];
    for (int sweep = 0; sweep < sp_fixed.geometry_jacobi_sweeps; ++sweep)
    {
        double off = 0.0;
        for (int32_t p = 0; p < n; ++p)
            for (int32_t q = p + 1; q < n; ++q)
                off += a[(int64_t) p * n + q] * a[(int64_t) p * n + q];
        if (!(off > DBL_EPSILON * DBL_EPSILON * DBL_EPSILON * norm)) return;
        for (int32_t p = 0; p < n; ++p)
            for (int32_t q = p + 1; q < n; ++q)
            {
                const double apq = a[(int64_t) p * n + q];
                if (apq == 0.0) continue;
                const double theta =
                    (a[(int64_t) q * n + q] - a[(int64_t) p * n + p]) / (2.0 * apq);
                const double t =
                    fabs(theta) > 1e150
                        ? 0.5 / theta
                        : copysign(1.0 / (fabs(theta) + sqrt(theta * theta + 1.0)),
                                   theta);
                const double c = 1.0 / sqrt(t * t + 1.0), s = t * c,
                             tau = s / (1.0 + c);
                a[(int64_t) p * n + p] -= t * apq;
                a[(int64_t) q * n + q] += t * apq;
                a[(int64_t) p * n + q] = a[(int64_t) q * n + p] = 0.0;
                for (int32_t r = 0; r < n; ++r)
                {
                    if (r != p && r != q)
                    {
                        const double g = a[(int64_t) r * n + p],
                                     h = a[(int64_t) r * n + q];
                        a[(int64_t) r * n + p] = a[(int64_t) p * n + r] =
                            g - s * (h + g * tau);
                        a[(int64_t) r * n + q] = a[(int64_t) q * n + r] =
                            h + s * (g - h * tau);
                    }
                    if (v)
                    {
                        const double g = v[(int64_t) r * n + p],
                                     h = v[(int64_t) r * n + q];
                        v[(int64_t) r * n + p] = g - s * (h + g * tau);
                        v[(int64_t) r * n + q] = h + s * (g - h * tau);
                    }
                }
            }
    }
}

/* Entry (i, j) of smat of a dense svec. */
SP_HD static double smat_entry(const double *svec, int32_t i, int32_t j)
{
    const double v = svec[sp_geometry_psd_slot(i, j)];
    return i == j ? v : v * SP_GEOM_SQRT1_2;
}

/* ---- Repair ------------------------------------------------------------- */

SP_HD SpGeometrySize sp_geometry_repair_work(const SpConeShape *cone)
{
    SpGeometrySize size = {0, (int64_t) cone->dim + 8};
    if (cone->type == SPRUCE_PSD)
    {
        const int64_t m = cone->order;
        size.ints = 6 * (int64_t) cone->dim + 4 + m;
        size.doubles += 2 * m * m + 2 * m;
    }
    return size;
}

/* The least lambda with [S_II + lambda D, S_IJ; S_JI, S_JJ] PSD, D = smat of
 * sign * s on I (index NULL: I is every index, a collapse). With S_JJ = V diag(e)
 * V', it exists when e >= 0 and the columns of S_JI lie in the range of S_JJ; then
 * lambda = lambda_max(L^-1 M L^-T)^+ with D = L L' and M = S_IJ S_JJ^+ S_JI - S_II,
 * by the generalized Schur complement. Both conditions are judged at one absolute
 * threshold, `zero` or the rounding of S, whichever is larger: an eigenvalue and a
 * coupling V'S_JI within it count as zero, and dropping either moves the repaired
 * multiplier by about that much. */
SP_HD static bool psd_lambda(const SpConeShape *cone, const int32_t *index,
                             int32_t n_index, SpSlice s, double sign,
                             const double *S, double zero, double *lambda,
                             SpGeometryWork w)
{
    const int32_t m = cone->order, nI = index ? n_index : m, nJ = m - nI;
    int32_t *at = w.ints; /* index -> position in I, or -1 - position in J */
    for (int32_t i = 0, pi = 0, pj = 0; i < m; ++i)
    {
        const bool in = !index || (pi < nI && index[pi] == i);
        at[i] = in ? pi++ : -1 - pj++;
    }
    double *sjj = w.doubles, *vec = sjj + (int64_t) nJ * nJ;
    double *sji = vec + (int64_t) nJ * nJ, *wji = sji + (int64_t) nJ * nI;
    double *mat = wji + (int64_t) nJ * nI, *low = mat + (int64_t) nI * nI;
    for (int32_t i = 0; i < m; ++i)
        for (int32_t j = 0; j < m; ++j)
        {
            const double v = smat_entry(S, i, j);
            const int32_t a = at[i], b = at[j];
            if (a >= 0 && b >= 0)
                mat[(int64_t) a * nI + b] = -v;
            else if (a < 0 && b < 0)
                sjj[(int64_t) (-1 - a) * nJ + (-1 - b)] = v;
            else if (a < 0)
                sji[(int64_t) (-1 - a) * nI + b] = v;
        }
    if (nJ > 0)
    {
        double scale = 0.0;
        for (int32_t k = 0; k < cone->dim; ++k) scale = fmax(scale, fabs(S[k]));
        const double floor = fmax(zero, 64.0 * SP_GEOM_U * m * scale);
        jacobi(nJ, sjj, vec);
        for (int32_t k = 0; k < nJ; ++k)
            for (int32_t p = 0; p < nI; ++p)
            {
                double t = 0.0;
                for (int32_t j = 0; j < nJ; ++j)
                    t += vec[(int64_t) j * nJ + k] * sji[(int64_t) j * nI + p];
                wji[(int64_t) k * nI + p] = t;
            }
        for (int32_t k = 0; k < nJ; ++k)
        {
            const double e = sjj[(int64_t) k * nJ + k];
            if (e < -floor) return false; /* S is not in the dual of the face */
            if (e <= floor)
            {
                for (int32_t p = 0; p < nI; ++p)
                    if (fabs(wji[(int64_t) k * nI + p]) > floor) return false;
                continue;
            }
            for (int32_t p = 0; p < nI; ++p)
                for (int32_t q = 0; q < nI; ++q)
                    mat[(int64_t) p * nI + q] +=
                        wji[(int64_t) k * nI + p] * wji[(int64_t) k * nI + q] / e;
        }
    }
    for (int64_t k = 0; k < (int64_t) nI * nI; ++k) low[k] = 0.0;
    for (int32_t e = 0; e < s.n; ++e)
    {
        int32_t i, j;
        sp_geometry_psd_pair(slot_at(s, e), &i, &j);
        const double v = sign * s.val[e];
        if (v == 0.0) continue;
        if (at[i] < 0 || at[j] < 0) return false; /* s is not the face's */
        low[(int64_t) at[i] * nI + at[j]] = low[(int64_t) at[j] * nI + at[i]] =
            i == j ? v : v * SP_GEOM_SQRT1_2;
    }
    if (!cholesky(nI, low)) return false;
    /* mat <- L^-1 mat, column by column, then row by row times L^-T. */
    for (int32_t c = 0; c < nI; ++c)
        for (int32_t i = 0; i < nI; ++i)
        {
            double t = mat[(int64_t) i * nI + c];
            for (int32_t k = 0; k < i; ++k)
                t -= low[(int64_t) i * nI + k] * mat[(int64_t) k * nI + c];
            mat[(int64_t) i * nI + c] = t / low[(int64_t) i * nI + i];
        }
    for (int32_t r = 0; r < nI; ++r)
        for (int32_t i = 0; i < nI; ++i)
        {
            double t = mat[(int64_t) r * nI + i];
            for (int32_t k = 0; k < i; ++k)
                t -= low[(int64_t) i * nI + k] * mat[(int64_t) r * nI + k];
            mat[(int64_t) r * nI + i] = t / low[(int64_t) i * nI + i];
        }
    for (int32_t p = 0; p < nI; ++p)
        for (int32_t q = 0; q < p; ++q)
            mat[(int64_t) p * nI + q] = mat[(int64_t) q * nI + p] =
                0.5 * (mat[(int64_t) p * nI + q] + mat[(int64_t) q * nI + p]);
    jacobi(nI, mat, NULL);
    double top = 0.0;
    for (int32_t p = 0; p < nI; ++p) top = fmax(top, mat[(int64_t) p * nI + p]);
    *lambda = top;
    return isfinite(top);
}

/* S + lambda sign s, dense, into b. */
SP_HD static void shifted(const SpConeShape *cone, SpSlice s, double sign,
                          const double *S, double lambda, double *b)
{
    for (int32_t k = 0; k < cone->dim; ++k) b[k] = S[k];
    for (int32_t k = 0; k < s.n; ++k) b[slot_at(s, k)] += lambda * (sign * s.val[k]);
}

/* The least lambda >= 0, up to rounding, with S + lambda sigma certified in K*,
 * starting from an estimate: geometric steps above it until the test passes, then
 * bisection. Members of K* past the least lambda are interior when sigma is (or,
 * for EXP y = z = 0, when s_x < 0), so the search ends. */
SP_HD static bool certified_search(const SpConeShape *cone, SpSlice s, double sign,
                                   const double *S, double scale, double estimate,
                                   double *lambda, SpGeometryWork w)
{
    double *b = w.doubles;
    const SpGeometryWork rest = {w.ints, w.doubles + cone->dim};
    const SpSlice dense = {cone->dim, NULL, b};
    double big = 0.0;
    for (int32_t k = 0; k < s.n; ++k) big = fmax(big, fabs(s.val[k]));
    shifted(cone, s, sign, S, 0.0, b);
    if (sp_geometry_dual(cone, dense, 1.0, rest) != SP_DUAL_UNCERTIFIED)
    {
        *lambda = 0.0;
        return true;
    }
    if (!(big > 0.0)) return false;
    const double base = estimate > 0.0 && isfinite(estimate) ? estimate : 0.0;
    double lo = base, hi = base, step = 16.0 * SP_GEOM_U * (base + scale / big);
    if (!(step > 0.0)) step = DBL_TRUE_MIN;
    bool found = false;
    if (base > 0.0)
    {
        shifted(cone, s, sign, S, base, b);
        found = sp_geometry_dual(cone, dense, 1.0, rest) != SP_DUAL_UNCERTIFIED;
    }
    for (int k = 0; !found; ++k, step *= 2.0)
    {
        hi = base + step;
        if (!isfinite(hi) || k > sp_fixed.geometry_search_steps) return false;
        shifted(cone, s, sign, S, hi, b);
        found = sp_geometry_dual(cone, dense, 1.0, rest) != SP_DUAL_UNCERTIFIED;
        if (!found) lo = hi;
    }
    for (int k = 0;
         k < sp_fixed.geometry_bisections && hi - lo > 4.0 * SP_GEOM_U * hi; ++k)
    {
        const double mid = lo + 0.5 * (hi - lo);
        if (mid <= lo || mid >= hi) break;
        shifted(cone, s, sign, S, mid, b);
        if (sp_geometry_dual(cone, dense, 1.0, rest) != SP_DUAL_UNCERTIFIED)
            hi = mid;
        else
            lo = mid;
    }
    *lambda = hi;
    return true;
}

/* The larger root of a l^2 + b l + c, or 0 when there is none to trust. */
SP_HD static double larger_root(double a, double b, double c)
{
    const double disc = b * b - 4.0 * a * c;
    if (!(a > 0.0) || !(disc >= 0.0)) return 0.0;
    const double r = sqrt(disc);
    const double root = b <= 0.0 ? (r - b) / (2.0 * a) : 2.0 * c / (-b - r);
    return root > 0.0 && isfinite(root) ? root : 0.0;
}

/* The least lambda with S + lambda sigma on the quadric of SOC or RSOC, from the
 * quadratic q(lambda) = 0 of the defining form: S and sigma scaled apart by powers
 * of two. An estimate: certified_search confirms it. */
SP_HD static double quadric_estimate(const SpConeShape *cone, SpSlice s, double sign,
                                     const double *S, double scale)
{
    double big = 0.0;
    for (int32_t k = 0; k < s.n; ++k) big = fmax(big, fabs(s.val[k]));
    if (!(big > 0.0) || !(scale > 0.0)) return 0.0;
    const int es = exponent_of(scale), eg = exponent_of(big);
    const int32_t head = cone->type == SPRUCE_SOC ? 1 : 2;
    double g[2] = {0.0, 0.0}, cross = 0.0, gg = 0.0, ss = 0.0;
    for (int32_t k = 0; k < s.n; ++k)
    {
        const int32_t t = slot_at(s, k);
        const double v = ldexp(sign * s.val[k], -eg);
        if (t < head)
            g[t] = v;
        else
        {
            gg += v * v;
            cross += v * ldexp(S[t], -es);
        }
    }
    for (int32_t t = head; t < cone->dim; ++t)
    {
        const double v = ldexp(S[t], -es);
        ss += v * v;
    }
    double a, b, c;
    const double s0 = ldexp(S[0], -es);
    if (head == 1)
    {
        a = g[0] * g[0] - gg;
        b = 2.0 * (s0 * g[0] - cross);
        c = s0 * s0 - ss;
    }
    else
    {
        const double s1 = ldexp(S[1], -es);
        a = 2.0 * g[0] * g[1] - gg;
        b = 2.0 * (s0 * g[1] + s1 * g[0]) - 2.0 * cross;
        c = 2.0 * s0 * s1 - ss;
    }
    return ldexp(larger_root(a, b, c), es - eg);
}

SP_HD static bool collapse_repair(const SpConeShape *cone, SpSlice s, double sign,
                                  const double *S, double scale, double *lambda,
                                  SpGeometryWork w)
{
    double estimate = 0.0;
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
            for (int32_t k = 0; k < s.n; ++k)
            {
                const double v = sign * s.val[k], t = S[slot_at(s, k)];
                if (v > 0.0 && t < 0.0) estimate = fmax(estimate, -t / v);
            }
            break;
        case SPRUCE_SOC:
        case SPRUCE_RSOC:
            estimate = quadric_estimate(cone, s, sign, S, scale);
            break;
        case SPRUCE_PSD:
            if (!psd_lambda(cone, NULL, 0, s, sign, S, 0.0, &estimate, w))
                estimate = 0.0;
            break;
        default: /* EXP and POW: the search alone */
            break;
    }
    return certified_search(cone, s, sign, S, scale, estimate, lambda, w);
}

/* sign * s at a slot of a small cone. */
SP_HD static double value_at(SpSlice s, double sign, int32_t slot)
{
    for (int32_t k = 0; k < s.n; ++k)
        if (slot_at(s, k) == slot) return sign * s.val[k];
    return 0.0;
}

/* RSOC u = 0 (axis a = 0) or v = 0 (a = 1), sigma = c e_a: with b the other axis,
 * lambda = (||s_x||^2 / (2 s_b) - s_a)^+ / c when s_b > 0, and (-s_a)^+ / c when
 * s_x = 0. */
SP_HD static bool rsoc_repair(const SpConeShape *cone, SpSlice s, double sign,
                              const double *S, double zero, int a, double *lambda)
{
    const double c = value_at(s, sign, a), sa = S[a], sb = S[1 - a];
    if (!(c > 0.0)) return false;
    double big = 0.0, sum = 0.0;
    for (int32_t t = 2; t < cone->dim; ++t) big = fmax(big, fabs(S[t]));
    const int e = big > 0.0 ? exponent_of(big) : 0;
    for (int32_t t = 2; t < cone->dim; ++t)
    {
        const double v = ldexp(S[t], -e);
        sum += v * v;
    }
    const double nx = ldexp(sqrt(sum), e);
    if (sb > zero)
    {
        const double q = nx / sqrt(2.0 * sb);
        *lambda = fmax(q * q - sa, 0.0) / c;
        if (isfinite(*lambda)) return true;
    }
    if (nx <= zero && sb >= -zero)
    {
        *lambda = fmax(-sa, 0.0) / c;
        return isfinite(*lambda);
    }
    return false;
}

/* EXP y = 0, sigma = c e_y: s_y + lambda c >= s_x (1 + log(s_z / -s_x)) when s_x < 0
 * and s_z > 0; s_y + lambda c >= 0 when s_x = 0. */
SP_HD static bool exp_y_repair(SpSlice s, double sign, const double *S, double zero,
                               double *lambda)
{
    const double c = value_at(s, sign, 1), sx = S[0], sy = S[1], sz = S[2];
    if (!(c > 0.0)) return false;
    if (sx < 0.0 && sz > 0.0)
    {
        const double need = sx * (1.0 + (log(sz) - log(-sx)));
        *lambda = fmax(need - sy, 0.0) / c;
        if (isfinite(*lambda)) return true;
    }
    if (fabs(sx) <= zero && sz >= -zero)
    {
        *lambda = fmax(-sy, 0.0) / c;
        return isfinite(*lambda);
    }
    return false;
}

/* EXP y = z = 0, sigma = (0, a, c): by search when s_x < 0, where lambda always
 * exists; with s_x = 0, s_y + lambda a >= 0 and s_z + lambda c >= 0. */
SP_HD static bool exp_yz_repair(const SpConeShape *cone, SpSlice s, double sign,
                                const double *S, double scale, double zero,
                                double *lambda, SpGeometryWork w)
{
    const double a = value_at(s, sign, 1), c = value_at(s, sign, 2);
    if (!(c > 0.0) || !(a >= 0.0) || value_at(s, sign, 0) != 0.0) return false;
    if (S[0] < 0.0 && certified_search(cone, s, sign, S, scale, 0.0, lambda, w))
        return true;
    if (!(fabs(S[0]) <= zero)) return false;
    double l = fmax(-S[2], 0.0) / c;
    if (a > 0.0)
        l = fmax(l, fmax(-S[1], 0.0) / a);
    else if (S[1] < -zero)
        return false;
    *lambda = l;
    return isfinite(l);
}

/* POW x = 0 (axis a = 0) or y = 0 (a = 1), sigma = c e_a: with b the other axis and
 * exponents p_a, p_b (alpha and 1 - alpha for x and y), s_a + lambda c >=
 * p_a (|s_z| (p_b / s_b)^p_b)^(1 / p_a) when s_b > 0, and >= 0 when s_z = 0. */
SP_HD static bool pow_repair(const SpConeShape *cone, SpSlice s, double sign,
                             const double *S, double zero, int a, double *lambda)
{
    const double c = value_at(s, sign, a), sa = S[a], sb = S[1 - a], sz = S[2];
    if (!(c > 0.0)) return false;
    const double pa = a == 0 ? cone->alpha : 1.0 - cone->alpha;
    const double log_pa = a == 0 ? log(cone->alpha) : log1p(-cone->alpha);
    const double log_pb = a == 0 ? log1p(-cone->alpha) : log(cone->alpha);
    const double pb = 1.0 - pa;
    if (sb > zero)
    {
        double need = 0.0;
        if (sz != 0.0)
            need = exp(log_pa + (log(fabs(sz)) + pb * (log_pb - log(sb))) / pa);
        *lambda = fmax(need - sa, 0.0) / c;
        if (isfinite(*lambda)) return true;
    }
    if (fabs(sz) <= zero && sb >= -zero)
    {
        *lambda = fmax(-sa, 0.0) / c;
        return isfinite(*lambda);
    }
    return false;
}

SP_HD bool sp_geometry_repair(const SpConeShape *cone, const SpFace *face,
                              const int32_t *index, SpSlice s, double sign,
                              const double *S, double tol, double *lambda,
                              SpGeometryWork work)
{
    *lambda = 0.0;
    double scale = 0.0;
    for (int32_t k = 0; k < cone->dim; ++k)
    {
        if (!isfinite(S[k])) return false;
        scale = fmax(scale, fabs(S[k]));
    }
    for (int32_t k = 0; k < s.n; ++k)
        if (!isfinite(s.val[k])) return false;
    const double zero = tol * scale;
    switch (face->kind)
    {
        case SP_FACE_COLLAPSE:
            return collapse_repair(cone, s, sign, S, scale, lambda, work);
        case SP_FACE_RSOC_U:
        case SP_FACE_RSOC_V:
            return rsoc_repair(cone, s, sign, S, zero,
                               face->kind == SP_FACE_RSOC_U ? 0 : 1, lambda);
        case SP_FACE_PSD:
            if (!psd_lambda(cone, index, face->n_index, s, sign, S, zero, lambda,
                            work))
                return false;
            *lambda = fmax(*lambda, 0.0);
            return true;
        case SP_FACE_EXP_Y:
            return exp_y_repair(s, sign, S, zero, lambda);
        case SP_FACE_EXP_YZ:
            return exp_yz_repair(cone, s, sign, S, scale, zero, lambda, work);
        case SP_FACE_POW_X:
        case SP_FACE_POW_Y:
            return pow_repair(cone, s, sign, S, zero,
                              face->kind == SP_FACE_POW_X ? 0 : 1, lambda);
        case SP_FACE_NONE:
            break;
    }
    return false;
}

/* ---- Kernel faces ------------------------------------------------------- */

SP_HD bool sp_geometry_kernel(const SpConeShape *cone, SpSlice s, double sign,
                              int32_t *index, double *sign_of, int32_t *n_index,
                              double *d, int32_t *map)
{
    *n_index = 0;
    *d = 0.0;
    if (cone->type != SPRUCE_PSD || cone->order < 2) return false;
    /* the diagonal: one positive value, on distinct indices (distinct slots) */
    int32_t m = 0;
    int64_t pairs = 0;
    double diagonal = 0.0;
    for (int32_t e = 0; e < s.n; ++e)
    {
        const double v = sign * s.val[e];
        if (!isfinite(v)) return false;
        if (v == 0.0) continue;
        int32_t i, j;
        sp_geometry_psd_pair(slot_at(s, e), &i, &j);
        if (i != j)
        {
            ++pairs;
            continue;
        }
        if (!(v > 0.0) || (m > 0 && v != diagonal)) return false;
        diagonal = v;
        index[m++] = i;
    }
    if (m < 2 || pairs != (int64_t) m * (m - 1) / 2) return false;
    sort_ints(index, m);
    for (int32_t i = 0; i < cone->order; ++i) map[i] = -1;
    for (int32_t a = 0; a < m; ++a)
    {
        map[index[a]] = a;
        sign_of[a] = 0.0;
    }
    sign_of[0] = 1.0;
    /* Every pair lies in S x S, and as many pairs as S has are distinct slots: each
     * pair is there once. The first pass reads the signs off the pairs of the least
     * index, j of the pair (i, j), i > j; the second checks every pair. */
    const double target = SP_SVEC_SQRT2 * diagonal;
    const double slack = sp_fixed.kernel_sqrt2_ulps * DBL_EPSILON * target;
    for (int pass = 0; pass < 2; ++pass)
        for (int32_t e = 0; e < s.n; ++e)
        {
            const double v = sign * s.val[e];
            if (v == 0.0) continue;
            int32_t i, j;
            sp_geometry_psd_pair(slot_at(s, e), &i, &j);
            if (i == j) continue;
            const int32_t a = map[i], b = map[j];
            if (a < 0 || b < 0) return false;
            if (pass == 0)
            {
                if (b == 0) sign_of[a] = v > 0.0 ? 1.0 : -1.0;
                continue;
            }
            if (!(fabs(fabs(v) - target) <= slack) ||
                (v > 0.0) != (sign_of[a] * sign_of[b] > 0.0))
                return false;
        }
    *n_index = m;
    *d = diagonal;
    return true;
}

SP_HD int64_t sp_geometry_kernel_repair_work(int32_t m)
{
    const int64_t k = m > 1 ? m - 1 : 0;
    return k * k + 2 * (int64_t) m + 1;
}

SP_HD bool sp_geometry_kernel_repair(const SpConeShape *cone, int32_t m,
                                     const int32_t *rows, const double *u,
                                     int32_t pivot, double d, const double *S,
                                     double eps, double *lambda, double *work)
{
    *lambda = 0.0;
    if (cone->type != SPRUCE_PSD || m < 1 || pivot < 0 || pivot >= m ||
        u[pivot] == 0.0 || !(d > 0.0) || !(eps >= 0.0))
        return false;
    const int32_t k = m - 1, p = rows[pivot];
    double *mat = work, *su = work + (int64_t) k * k, *g = su + m;
    double usq = 0.0;
    for (int32_t a = 0; a < m; ++a)
    {
        usq += u[a] * u[a];
        for (int32_t b = 0; b <= a; ++b)
            if (!isfinite(S[sp_geometry_psd_slot(rows[a], rows[b])])) return false;
    }
    /* Su on the rows, and u'Su */
    double usu = 0.0;
    for (int32_t a = 0; a < m; ++a)
    {
        double t = 0.0;
        for (int32_t b = 0; b < m; ++b)
            if (u[b] != 0.0) t += smat_entry(S, rows[a], rows[b]) * u[b];
        su[a] = t;
        usu += u[a] * t;
    }
    /* V'SV + eps V'V and g = V'Su on the rows but the pivot, with tau = u / u_p:
     * (V'SV)_ab = S_ab - tau_b S_ap - tau_a S_pb + tau_a tau_b S_pp, V'V = I + tau
     * tau' */
    const double up = u[pivot], spp = S[sp_geometry_psd_slot(p, p)];
    for (int32_t a = 0, x = 0; a < m; ++a)
    {
        if (a == pivot) continue;
        const double ta = u[a] / up, sap = smat_entry(S, rows[a], p);
        g[x] = su[a] - ta * su[pivot];
        for (int32_t b = 0, y = 0; b <= a; ++b)
        {
            if (b == pivot) continue;
            const double tb = u[b] / up;
            const double v = smat_entry(S, rows[a], rows[b]) - tb * sap -
                             ta * smat_entry(S, rows[b], p) + ta * tb * spp +
                             eps * ((a == b ? 1.0 : 0.0) + ta * tb);
            mat[(int64_t) x * k + y] = mat[(int64_t) y * k + x] = v;
            ++y;
        }
        ++x;
    }
    if (!cholesky(k, mat)) return false;
    /* g'(L L')^-1 g = |L^-1 g|^2 */
    double q = 0.0;
    for (int32_t a = 0; a < k; ++a)
    {
        double t = g[a];
        for (int32_t b = 0; b < a; ++b) t -= mat[(int64_t) a * k + b] * g[b];
        g[a] = t / mat[(int64_t) a * k + a];
        q += g[a] * g[a];
    }
    const double need = q - usu - eps * usq;
    *lambda = need > 0.0 ? need / (d * usq * usq) : 0.0;
    return isfinite(*lambda);
}

/* ---- Envelope steps ----------------------------------------------------- */

/* A certificate d being written. */
typedef struct
{
    int32_t *slot;
    double *val;
    int32_t n;
} Cert;

SP_HD static void put(Cert *d, int32_t slot, double v)
{
    d->slot[d->n] = slot;
    d->val[d->n++] = v;
}

/* The bound on coordinate `target` that d'x >= 0 gives over the intervals: d_j x_j
 * >= -sum_{l != j} d_l x_l, whose right side is at least -sup over the box, each
 * term at an end and the sum rounded up by a bound on its error; then outward. */
SP_HD static bool bound_from(const double *lo, const double *hi, const Cert *d,
                             int32_t target, bool upper, double *bound)
{
    double dj = 0.0, sum = 0.0, mag = 0.0;
    int32_t terms = 0;
    for (int32_t k = 0; k < d->n; ++k)
    {
        const double v = d->val[k];
        if (d->slot[k] == target)
        {
            dj = v;
            continue;
        }
        if (v == 0.0) continue;
        const double p = v * (v > 0.0 ? hi[d->slot[k]] : lo[d->slot[k]]);
        if (!isfinite(p)) return false;
        sum += p;
        mag += fabs(p);
        ++terms;
    }
    if (upper ? !(dj < 0.0) : !(dj > 0.0)) return false;
    if (terms == 0) /* d_j x_j >= 0 */
    {
        *bound = 0.0;
        return true;
    }
    const double sup =
        sum + 2.0 * gamma_k(terms + 1.0) * mag + (terms + 1.0) * DBL_TRUE_MIN;
    *bound = upper ? sp_up(sup / -dj) : sp_down(-sup / dj);
    return isfinite(*bound);
}

/* SOC t >= ||m||, m the points of the tail's intervals nearest zero: d = (1 + slack,
 * -m / ||m||), or e_t. */
SP_HD static bool soc_t_step(const SpConeShape *cone, const double *lo,
                             const double *hi, double slack, Cert *d)
{
    double big = 0.0, sum = 0.0;
    for (int32_t t = 1; t < cone->dim; ++t)
        big = fmax(big, fabs(nearest_zero(lo[t], hi[t])));
    if (!isfinite(big)) return false;
    if (big == 0.0)
    {
        put(d, 0, 1.0);
        return true;
    }
    const int e = exponent_of(big);
    for (int32_t t = 1; t < cone->dim; ++t)
    {
        const double v = ldexp(nearest_zero(lo[t], hi[t]), -e);
        sum += v * v;
    }
    const double norm = sqrt(sum);
    put(d, 0, 1.0 + slack);
    for (int32_t t = 1; t < cone->dim; ++t)
    {
        const double m = nearest_zero(lo[t], hi[t]);
        if (m != 0.0) put(d, t, -ldexp(m, -e) / norm);
    }
    return true;
}

/* SOC |x_i| <= B = (T^2 - sum_{l != i} m_l^2)^(1/2), the tangent at (T, m, +-B):
 * d = ((1 + slack) T, -m, -+B) / B, B kept at least slack^(1/2) T. */
SP_HD static bool soc_x_step(const SpConeShape *cone, const double *lo,
                             const double *hi, int32_t slot, bool upper,
                             double slack, Cert *d)
{
    const double top = hi[0];
    if (!(top > 0.0) || !isfinite(top)) return false;
    const int e = exponent_of(top);
    const double ts = ldexp(top, -e);
    double sum = 0.0;
    for (int32_t t = 1; t < cone->dim; ++t)
    {
        const double v = t == slot ? 0.0 : ldexp(nearest_zero(lo[t], hi[t]), -e);
        sum += v * v;
    }
    const double b2 = ts * ts - sum;
    if (!(b2 >= 0.0)) return false; /* the cone misses the box: see t */
    const double b = sqrt(fmax(b2, slack * ts * ts));
    put(d, 0, (1.0 + slack) * ts / b);
    for (int32_t t = 1; t < cone->dim; ++t)
    {
        const double m = nearest_zero(lo[t], hi[t]);
        if (t != slot && m != 0.0) put(d, t, -ldexp(m, -e) / b);
    }
    put(d, slot, upper ? -1.0 : 1.0);
    return true;
}

/* RSOC u >= ||m||^2 / (2 V) (axis a = 0; v for a = 1 with U): the tangent
 * d = (1 + slack, ||r||^2 / 2, -r), r = m / V; e_u when m = 0 or V is infinite. */
SP_HD static bool rsoc_axis_step(const SpConeShape *cone, const double *lo,
                                 const double *hi, int32_t a, double slack, Cert *d)
{
    const double top = hi[1 - a];
    double big = 0.0, rr = 0.0;
    for (int32_t t = 2; t < cone->dim; ++t)
        big = fmax(big, fabs(nearest_zero(lo[t], hi[t])));
    if (!isfinite(big)) return false;
    if (big == 0.0 || top == INFINITY)
    {
        put(d, a, 1.0);
        return true;
    }
    if (!(top > 0.0)) return false;
    for (int32_t t = 2; t < cone->dim; ++t)
    {
        const double r = nearest_zero(lo[t], hi[t]) / top;
        rr += r * r;
    }
    put(d, a, 1.0 + slack);
    put(d, 1 - a, 0.5 * rr);
    for (int32_t t = 2; t < cone->dim; ++t)
    {
        const double m = nearest_zero(lo[t], hi[t]);
        if (m != 0.0) put(d, t, -m / top);
    }
    return true;
}

/* RSOC |x_i| <= B = (2UV - sum_{l != i} m_l^2)^(1/2), the tangent at (U, V, m, +-B):
 * d = ((1 + 2 slack) V, U, -m, -+B) / B, B^2 kept at least 2 slack UV. */
SP_HD static bool rsoc_x_step(const SpConeShape *cone, const double *lo,
                              const double *hi, int32_t slot, bool upper,
                              double slack, Cert *d)
{
    const double u = hi[0], v = hi[1];
    if (!(u > 0.0 && v > 0.0) || !isfinite(u) || !isfinite(v)) return false;
    double big = fmax(u, v), sum = 0.0;
    for (int32_t t = 2; t < cone->dim; ++t)
        if (t != slot) big = fmax(big, fabs(nearest_zero(lo[t], hi[t])));
    if (!isfinite(big)) return false;
    const int e = exponent_of(big);
    const double us = ldexp(u, -e), vs = ldexp(v, -e), p = 2.0 * us * vs;
    for (int32_t t = 2; t < cone->dim; ++t)
    {
        const double w = t == slot ? 0.0 : ldexp(nearest_zero(lo[t], hi[t]), -e);
        sum += w * w;
    }
    const double b2 = p - sum;
    if (!(p > 0.0) || !(b2 >= 0.0)) return false;
    const double b = sqrt(fmax(b2, slack * p));
    put(d, 0, (1.0 + 2.0 * slack) * vs / b);
    put(d, 1, us / b);
    for (int32_t t = 2; t < cone->dim; ++t)
    {
        const double m = nearest_zero(lo[t], hi[t]);
        if (t != slot && m != 0.0) put(d, t, -ldexp(m, -e) / b);
    }
    put(d, slot, upper ? -1.0 : 1.0);
    return true;
}

/* PSD X_ii >= max_j m_ij^2 / (2 U_j), m_ij the point of x_ij's interval nearest zero
 * (x_ij = sqrt 2 X_ij): the tangent (1 + slack, r^2 / 2, -r) on (ii, jj, ij),
 * r = m_ij / U_j; e_ii when no j gives a bound. */
SP_HD static bool psd_diag_step(const SpConeShape *cone, const double *lo,
                                const double *hi, int32_t i, double slack, Cert *d)
{
    double best = 0.0, rate = 0.0;
    int32_t partner = -1;
    for (int32_t j = 0; j < cone->order; ++j)
    {
        if (j == i) continue;
        const int32_t sij = sp_geometry_psd_slot(i, j);
        const double m = nearest_zero(lo[sij], hi[sij]);
        const double top = hi[sp_geometry_psd_slot(j, j)];
        if (m == 0.0 || !isfinite(m) || !(top > 0.0) || !isfinite(top)) continue;
        const double r = m / top, gain = 0.5 * m * r;
        if (gain > best && isfinite(gain) && isfinite(r * r))
        {
            best = gain;
            rate = r;
            partner = j;
        }
    }
    const int32_t ii = sp_geometry_psd_slot(i, i);
    if (partner < 0)
    {
        put(d, ii, 1.0);
        return true;
    }
    put(d, ii, 1.0 + slack);
    put(d, sp_geometry_psd_slot(partner, partner), 0.5 * rate * rate);
    put(d, sp_geometry_psd_slot(i, partner), -rate);
    return true;
}

/* PSD |x_ij| <= sqrt 2 (U_i U_j)^(1/2): x_ij <= a X_ii + c X_jj with 2ac = 1 +
 * slack, a = (1 + slack) (U_j / 2U_i)^(1/2), c = (U_i / 2U_j)^(1/2). */
SP_HD static bool psd_off_step(const double *hi, int32_t slot, int32_t i, int32_t j,
                               bool upper, double slack, Cert *d)
{
    const int32_t ii = sp_geometry_psd_slot(i, i), jj = sp_geometry_psd_slot(j, j);
    const double ui = hi[ii], uj = hi[jj];
    if (!(ui > 0.0 && uj > 0.0) || !isfinite(ui) || !isfinite(uj)) return false;
    const double q = sqrt(uj) / sqrt(ui);
    put(d, ii, (1.0 + slack) * q * SP_GEOM_SQRT1_2);
    put(d, jj, SP_GEOM_SQRT1_2 / q);
    put(d, slot, upper ? -1.0 : 1.0);
    return true;
}

/* EXP z >= min over y in [y_lo, y_hi] of y exp(x_lo / y), attained at y*: the
 * tangent at (x_lo, y*, y* e^r), r = x_lo / y*, d = (-1, r - 1, (1 + slack) e^-r);
 * e_z (z >= 0) when the minimum is zero or out of range. */
SP_HD static bool exp_z_step(const double *lo, const double *hi, double slack,
                             Cert *d)
{
    const double xl = lo[0], yl = lo[1], yh = hi[1];
    double ys = 0.0, r = 0.0, w = 0.0;
    bool trivial = !(xl > -INFINITY) || !(yh > 0.0);
    if (!trivial)
    {
        if (xl <= 0.0) /* y exp(x / y) increases with y: least at y_lo > 0 */
            trivial = !(yl > 0.0);
        ys = xl <= 0.0 ? yl : fmin(fmax(xl, yl), yh); /* convex, least at x */
    }
    if (!trivial)
    {
        r = xl / ys;
        w = (1.0 + slack) * exp(-r);
        trivial = !isfinite(r) || !isfinite(w) || !(w >= DBL_MIN);
    }
    if (trivial)
    {
        put(d, 2, 1.0);
        return true;
    }
    put(d, 0, -1.0);
    put(d, 1, r - 1.0);
    put(d, 2, w);
    return true;
}

/* EXP x <= max over y in [y_lo, y_hi] of y log(z_hi / y), attained at y* (z_hi / e
 * when inside): the same tangent at (y* r, y*, z_hi), r = log(z_hi / y*). */
SP_HD static bool exp_x_step(const double *lo, const double *hi, double slack,
                             Cert *d)
{
    const double zh = hi[2], yl = lo[1], yh = hi[1];
    if (!(zh > 0.0) || !isfinite(zh) || !(yh > 0.0)) return false;
    const double peak = zh * exp(-1.0);
    double r = 1.0, w = (1.0 + slack) * exp(-1.0);
    if (!(peak >= yl && peak <= yh))
    {
        const double ys = peak < yl ? yl : yh;
        r = log(zh) - log(ys);
        w = (1.0 + slack) * (ys / zh);
    }
    if (!isfinite(r) || !(w > 0.0) || !isfinite(w)) return false;
    put(d, 0, -1.0);
    put(d, 1, r - 1.0);
    put(d, 2, w);
    return true;
}

/* POW |z| <= B = U_x^alpha U_y^(1 - alpha): the tangent at (U_x, U_y, +-B),
 * d = ((1 + slack) alpha B / U_x, (1 + slack) (1 - alpha) B / U_y, -+1). */
SP_HD static bool pow_z_step(const SpConeShape *cone, const double *hi, bool upper,
                             double slack, Cert *d)
{
    const double ux = hi[0], uy = hi[1], alpha = cone->alpha;
    if (!(ux > 0.0 && uy > 0.0) || !isfinite(ux) || !isfinite(uy)) return false;
    const double lx = log(ux), ly = log(uy);
    const double fx = exp((1.0 - alpha) * (ly - lx)), fy = exp(alpha * (lx - ly));
    if (!isfinite(fx) || !isfinite(fy)) return false;
    put(d, 0, (1.0 + slack) * alpha * fx);
    put(d, 1, (1.0 + slack) * (1.0 - alpha) * fy);
    put(d, 2, upper ? -1.0 : 1.0);
    return true;
}

/* POW x >= L = (m U_y^(alpha - 1))^(1 / alpha), m the least |z| (axis a = 0; y with
 * the exponents exchanged for a = 1): the tangent at (L, U_y, +-m), d =
 * (1 + slack) (alpha m / L, (1 - alpha) m / U_y) and -sign(z) on z; e_x when
 * m = 0. */
SP_HD static bool pow_axis_step(const SpConeShape *cone, const double *lo,
                                const double *hi, int32_t a, double slack, Cert *d)
{
    const double zn = nearest_zero(lo[2], hi[2]), other = hi[1 - a];
    const double pa = a == 0 ? cone->alpha : 1.0 - cone->alpha, pb = 1.0 - pa;
    double ra = 0.0, rb = 0.0;
    bool trivial = zn == 0.0 || !isfinite(zn) || !(other > 0.0) || !isfinite(other);
    if (!trivial)
    {
        const double lm = log(fabs(zn)), lu = log(other);
        const double ll = (lm - pb * lu) / pa;
        ra = exp(lm - ll);
        rb = exp(lm - lu);
        trivial = !isfinite(ra) || !isfinite(rb) || !(ra > 0.0) || !(rb > 0.0);
    }
    if (trivial)
    {
        put(d, a, 1.0);
        return true;
    }
    put(d, a, (1.0 + slack) * pa * ra);
    put(d, 1 - a, (1.0 + slack) * pb * rb);
    put(d, 2, zn > 0.0 ? -1.0 : 1.0);
    return true;
}

SP_HD static bool envelope_certificate(const SpConeShape *cone, const double *lo,
                                       const double *hi, int32_t slot, bool upper,
                                       double slack, Cert *d)
{
    int32_t i, j;
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
            if (upper) return false;
            put(d, slot, 1.0);
            return true;
        case SPRUCE_SOC:
            return slot == 0 ? !upper && soc_t_step(cone, lo, hi, slack, d)
                             : soc_x_step(cone, lo, hi, slot, upper, slack, d);
        case SPRUCE_RSOC:
            return slot < 2 ? !upper && rsoc_axis_step(cone, lo, hi, slot, slack, d)
                            : rsoc_x_step(cone, lo, hi, slot, upper, slack, d);
        case SPRUCE_PSD:
            sp_geometry_psd_pair(slot, &i, &j);
            return i == j ? !upper && psd_diag_step(cone, lo, hi, i, slack, d)
                          : psd_off_step(hi, slot, i, j, upper, slack, d);
        case SPRUCE_EXP:
            if (slot == 0) return upper && exp_x_step(lo, hi, slack, d);
            if (upper) return false;
            if (slot == 2) return exp_z_step(lo, hi, slack, d);
            put(d, 1, 1.0); /* y >= 0 */
            return true;
        case SPRUCE_POW:
            if (slot == 2) return pow_z_step(cone, hi, upper, slack, d);
            return !upper && pow_axis_step(cone, lo, hi, slot, slack, d);
    }
    return false;
}

SP_HD bool sp_geometry_envelope(const SpConeShape *cone, const double *lo,
                                const double *hi, int32_t slot, bool upper,
                                double slack, int32_t *d_slot, double *d_val,
                                int32_t *d_n, double *bound)
{
    Cert d = {d_slot, d_val, 0};
    *d_n = 0;
    if (!(slack > 0.0) || slot < 0 || slot >= cone->dim) return false;
    if (!envelope_certificate(cone, lo, hi, slot, upper, slack, &d)) return false;
    /* d is certified before it is used: a PSD certificate has three entries, for
     * which sp_geometry_slice_work asks 22 ints and 12 doubles. */
    int32_t ints[24];
    double doubles[16];
    const SpGeometryWork w = {ints, doubles};
    const SpSlice cert = {d.n, d.slot, d.val};
    if (sp_geometry_dual(cone, cert, 1.0, w) == SP_DUAL_UNCERTIFIED ||
        !bound_from(lo, hi, &d, slot, upper, bound))
        return false;
    *d_n = d.n;
    return true;
}

/* ---- Directions --------------------------------------------------------- */

SP_HD SpGeometrySize sp_geometry_direction_work(const SpConeShape *cone)
{
    SpGeometrySize size = {0, 0};
    if (cone->type == SPRUCE_PSD)
    {
        const int64_t m = cone->order;
        size.ints = 6 * (int64_t) cone->dim + 4;
        size.doubles = 2 * m * m + m;
    }
    return size;
}

/* c'x < 0, certified: the computed sum plus a bound on its rounding error. */
SP_HD static bool certified_negative(const double *c, const double *x, int32_t n)
{
    double sum = 0.0, mag = 0.0;
    int32_t terms = 0;
    for (int32_t k = 0; k < n; ++k)
    {
        if (x[k] == 0.0) continue;
        const double p = c[k] * x[k];
        if (!isfinite(p)) return false;
        sum += p;
        mag += fabs(p);
        ++terms;
    }
    return sum + 2.0 * gamma_k(terms + 1.0) * mag + (terms + 1.0) * DBL_TRUE_MIN <
           0.0;
}

/* SOC: e_t when c_t < 0, otherwise ((1 + kappa), -c_x / ||c_x||). */
SP_HD static bool soc_direction(const SpConeShape *cone, const double *c, double *x)
{
    if (c[0] < 0.0)
    {
        x[0] = 1.0;
        return true;
    }
    double big = 0.0, sum = 0.0;
    for (int32_t t = 1; t < cone->dim; ++t) big = fmax(big, fabs(c[t]));
    if (!(big > 0.0)) return false;
    const int e = exponent_of(big);
    for (int32_t t = 1; t < cone->dim; ++t)
    {
        const double v = ldexp(c[t], -e);
        sum += v * v;
    }
    const double norm = sqrt(sum);
    x[0] = 1.0 + 32.0 * gamma_k(cone->dim + 8.0);
    for (int32_t t = 1; t < cone->dim; ++t) x[t] = -ldexp(c[t], -e) / norm;
    return true;
}

/* RSOC: e_u or e_v for a negative cost there; otherwise (a, b, -c_x / ||c_x||) with
 * 2ab = 1 + kappa, a and b minimizing c_u a + c_v b. */
SP_HD static bool rsoc_direction(const SpConeShape *cone, const double *c, double *x)
{
    for (int32_t t = 0; t < 2; ++t)
        if (c[t] < 0.0)
        {
            x[t] = 1.0;
            return true;
        }
    double big = 0.0, sum = 0.0;
    for (int32_t t = 2; t < cone->dim; ++t) big = fmax(big, fabs(c[t]));
    if (!(big > 0.0)) return false;
    const int e = exponent_of(big);
    for (int32_t t = 2; t < cone->dim; ++t)
    {
        const double v = ldexp(c[t], -e);
        sum += v * v;
    }
    const double scaled = sqrt(sum), norm = ldexp(scaled, e);
    const double half = 0.5 * (1.0 + 32.0 * gamma_k(cone->dim + 8.0));
    const double cu = c[0], cv = c[1];
    double a, b;
    if (cu > 0.0 && cv > 0.0)
    {
        a = sqrt(half) * (sqrt(cv) / sqrt(cu));
        b = sqrt(half) * (sqrt(cu) / sqrt(cv));
    }
    else if (cu > 0.0)
    {
        a = 0.5 * norm / cu;
        b = half / a;
    }
    else
    {
        b = cv > 0.0 ? 0.5 * norm / cv : sqrt(half);
        a = half / b;
    }
    x[0] = a;
    x[1] = b;
    for (int32_t t = 2; t < cone->dim; ++t) x[t] = -ldexp(c[t], -e) / scaled;
    return true;
}

/* PSD: e_ii for a negative diagonal cost; otherwise v v' + eta I, v the unit
 * eigenvector of the least eigenvalue of smat c, eta enough for the certificate. */
SP_HD static bool psd_direction(const SpConeShape *cone, const double *c, double *x,
                                SpGeometryWork w)
{
    const int32_t m = cone->order;
    for (int32_t i = 0; i < m; ++i)
        if (c[sp_geometry_psd_slot(i, i)] < 0.0)
        {
            x[sp_geometry_psd_slot(i, i)] = 1.0;
            return true;
        }
    double big = 0.0;
    for (int32_t k = 0; k < cone->dim; ++k) big = fmax(big, fabs(c[k]));
    if (!(big > 0.0)) return false;
    const int e = exponent_of(big);
    double *a = w.doubles, *v = w.doubles + (int64_t) m * m;
    for (int32_t i = 0; i < m; ++i)
        for (int32_t j = 0; j < m; ++j)
            a[(int64_t) i * m + j] = ldexp(smat_entry(c, i, j), -e);
    jacobi(m, a, v);
    int32_t least = 0;
    for (int32_t k = 1; k < m; ++k)
        if (a[(int64_t) k * m + k] < a[(int64_t) least * m + least]) least = k;
    if (!(a[(int64_t) least * m + least] < 0.0)) return false;
    const double eta = 16.0 * (m + 1.0) * gamma_k(m + 8.0);
    for (int32_t i = 0; i < m; ++i)
        for (int32_t j = 0; j <= i; ++j)
        {
            const double vi = v[(int64_t) i * m + least],
                         vj = v[(int64_t) j * m + least];
            x[sp_geometry_psd_slot(i, j)] =
                i == j ? vi * vi + eta : (vi * vj) / SP_GEOM_SQRT1_2;
        }
    return true;
}

/* EXP: (-1, 0, 0) for c_x > 0, e_z for c_z < 0; otherwise (r, 1, (1 + kappa) e^r)
 * with r minimizing c'x along the boundary, or far enough out when c_z = 0. */
SP_HD static bool exp_direction(const double *c, double *x)
{
    const double cx = c[0], cy = c[1], cz = c[2];
    if (cx > 0.0)
    {
        x[0] = -1.0;
        return true;
    }
    if (cz < 0.0)
    {
        x[2] = 1.0;
        return true;
    }
    double r;
    if (cx == 0.0)
    {
        if (!(cy < 0.0)) return false; /* c is in K* */
        r = cz > 0.0 ? log(-cy) - log(cz) - 1.0 : 0.0;
    }
    else if (cz > 0.0)
        r = log(-cx) - log(cz);
    else
        r = cy > 0.0 ? 2.0 * cy / -cx : 1.0;
    const double kappa = 64.0 * DBL_EPSILON * (1.0 + 2.0 * fabs(r));
    const double z = (1.0 + kappa) * exp(r);
    if (!isfinite(r) || !isfinite(z) || !(z > 0.0)) return false;
    x[0] = r;
    x[1] = 1.0;
    x[2] = z;
    return true;
}

/* POW: e_x or e_y for a negative cost there; otherwise (a, b, -+a^alpha
 * b^(1 - alpha) / (1 + kappa)): a = alpha / c_x, b = (1 - alpha) / c_y, or a large
 * enough along an axis whose cost is zero. */
SP_HD static bool pow_direction(double alpha, const double *c, double *x)
{
    const double cx = c[0], cy = c[1], cz = c[2];
    for (int32_t t = 0; t < 2; ++t)
        if (c[t] < 0.0)
        {
            x[t] = 1.0;
            return true;
        }
    if (cz == 0.0) return false; /* c is in K* */
    const double lz = log(fabs(cz)), l4 = log(4.0);
    double la = 0.0, lb = 0.0;
    if (cx > 0.0) la = log(alpha) - log(cx);
    if (cy > 0.0) lb = log1p(-alpha) - log(cy);
    if (cx == 0.0 && cy > 0.0) la = (l4 + log(cy) - lz) / alpha + lb;
    if (cy == 0.0 && cx > 0.0) lb = (l4 + log(cx) - lz) / (1.0 - alpha) + la;
    const double kappa = 64.0 * DBL_EPSILON * (1.0 + 2.0 * (fabs(la) + fabs(lb)));
    const double a = exp(la), b = exp(lb);
    const double m = exp(alpha * la + (1.0 - alpha) * lb - log1p(kappa));
    if (!(a > 0.0 && b > 0.0 && m > 0.0) || !isfinite(a) || !isfinite(b) ||
        !isfinite(m))
        return false;
    x[0] = a;
    x[1] = b;
    x[2] = cz > 0.0 ? -m : m;
    return true;
}

SP_HD bool sp_geometry_direction(const SpConeShape *cone, const double *c, double *x,
                                 SpGeometryWork work)
{
    const int32_t n = cone->dim;
    bool built = false;
    for (int32_t k = 0; k < n; ++k)
    {
        x[k] = 0.0;
        if (!isfinite(c[k])) return false;
    }
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
            for (int32_t k = 0; k < n && !built; ++k)
                if (c[k] < 0.0)
                {
                    x[k] = 1.0;
                    built = true;
                }
            break;
        case SPRUCE_SOC:
            built = soc_direction(cone, c, x);
            break;
        case SPRUCE_RSOC:
            built = rsoc_direction(cone, c, x);
            break;
        case SPRUCE_PSD:
            built = psd_direction(cone, c, x, work);
            break;
        case SPRUCE_EXP:
            built = exp_direction(c, x);
            break;
        case SPRUCE_POW:
            built = pow_direction(cone->alpha, c, x);
            break;
    }
    if (built)
    {
        const SpSlice dense = {n, NULL, x};
        SpDual member; /* K is self-dual but for EXP and POW */
        if (cone->type == SPRUCE_EXP)
            member = exp_primal3(x);
        else if (cone->type == SPRUCE_POW)
            member = pow_test3(x, cone->alpha, false);
        else
            member = sp_geometry_dual(cone, dense, 1.0, work);
        if (member != SP_DUAL_UNCERTIFIED && certified_negative(c, x, n))
            return true;
    }
    for (int32_t k = 0; k < n; ++k) x[k] = 0.0;
    return false;
}
