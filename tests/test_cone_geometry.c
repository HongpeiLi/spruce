/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The cone geometry (design §6.8, §7, §8, §10, §11) against src/verify/cones.c,
 * which shares no code with it: every accepted slice lies in K* by its distances,
 * faces follow the table of §7, repaired multipliers lie in K*, envelope bounds hold
 * on points of the cone sampled from the box, and directions lie in K. */

#include "core/cone_geometry.h"
#include "test.h"
#include "verify/cones.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SQRT2 1.41421356237309504880
#define SLACK 1e-9

enum
{
    MAXD = 128, /* coordinates */
    MAXN = 12   /* PSD order */
};

/* Scratch of exactly the size a call asks for, on the heap, so that the sanitizers
 * catch a size that is short. */
static PfGeometryWork take(PfGeometrySize size)
{
    PfGeometryWork w;
    w.ints = malloc((size_t) (size.ints > 0 ? size.ints : 1) * sizeof(int32_t));
    w.doubles =
        malloc((size_t) (size.doubles > 0 ? size.doubles : 1) * sizeof(double));
    return w;
}

static void give(PfGeometryWork w)
{
    free(w.ints);
    free(w.doubles);
}

/* ---- Random numbers (xorshift64*) -------------------------------------------- */

static uint64_t state = 0x2545F4914F6CDD1Dull;

static double uniform(void)
{
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return (double) ((state * 2685821657736338717ull) >> 11) / 9007199254740992.0;
}

static double between(double a, double b)
{
    return a + (b - a) * uniform();
}

static double gauss(void)
{
    const double u = 1.0 - uniform(), v = uniform();
    return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v);
}

/* k distinct values of [0, n), in random order. */
static void pick(int32_t n, int32_t k, int32_t *out)
{
    int32_t all[MAXD];
    for (int32_t i = 0; i < n; ++i) all[i] = i;
    for (int32_t i = 0; i < k; ++i)
    {
        const int32_t j = i + (int32_t) (uniform() * (n - i));
        const int32_t t = all[i];
        all[i] = all[j];
        all[j] = t;
        out[i] = all[i];
    }
}

static void shuffle(int32_t n, int32_t *slot, double *val)
{
    for (int32_t i = n - 1; i > 0; --i)
    {
        const int32_t j = (int32_t) (uniform() * (i + 1));
        const int32_t s = slot[i];
        const double v = val[i];
        slot[i] = slot[j];
        val[i] = val[j];
        slot[j] = s;
        val[j] = v;
    }
}

/* ---- Cones, slices, the verifier --------------------------------------------- */

static PfConeShape cone_of(SpruceConeType type, int32_t dim)
{
    PfConeShape c = {type, dim, 0, 0.5};
    return c;
}

static PfConeShape psd_of(int32_t order)
{
    PfConeShape c = {SPRUCE_PSD, order * (order + 1) / 2, order, 0.5};
    return c;
}

static PfConeShape pow_of(double alpha)
{
    PfConeShape c = {SPRUCE_POW, 3, 0, alpha};
    return c;
}

/* Distance to K, or to K* when `dual`, by src/verify/cones.c. */
static double distance(const PfConeShape *c, const double *v, bool dual)
{
    static double w[MAXN * MAXN + MAXN];
    SpruceCone cone;
    memset(&cone, 0, sizeof(cone));
    cone.type = c->type;
    cone.dim = c->dim;
    cone.order = c->order;
    cone.alpha = c->alpha;
    return pf_verify_cone_distance(&cone, v, dual, w);
}

static double norm(const double *v, int32_t n)
{
    return pf_verify_norm2(v, n);
}

static PfSlice dense(const PfConeShape *c, const double *v)
{
    PfSlice s = {c->dim, NULL, v};
    return s;
}

static PfSlice sparse(int32_t n, const int32_t *slot, const double *val)
{
    PfSlice s = {n, slot, val};
    return s;
}

static void densify(const PfConeShape *c, PfSlice s, double sign, double *v)
{
    for (int32_t k = 0; k < c->dim; ++k) v[k] = 0.0;
    for (int32_t k = 0; k < s.n; ++k) v[s.slot ? s.slot[k] : k] = sign * s.val[k];
}

static PfDual dual(const PfConeShape *c, PfSlice s, double sign)
{
    const PfGeometryWork w = take(pf_geometry_slice_work(c, s.n));
    const PfDual d = pf_geometry_dual(c, s, sign, w);
    give(w);
    return d;
}

static unsigned support(const PfConeShape *c, PfSlice s)
{
    const PfGeometryWork w = take(pf_geometry_slice_work(c, s.n));
    const unsigned flags = pf_geometry_support(c, s, w);
    give(w);
    return flags;
}

static PfFace face(const PfConeShape *c, PfSlice s, double sign, int32_t *index)
{
    const PfGeometryWork w = take(pf_geometry_slice_work(c, s.n));
    const PfFace f = pf_geometry_face(c, s, sign, index, w);
    give(w);
    return f;
}

/* An accepted slice lies within 1e-14 ||s|| of K*, up to the distance's own
 * rounding among subnormal numbers. */
static int sound(const PfConeShape *c, PfSlice s, double sign)
{
    double v[MAXD];
    if (dual(c, s, sign) == PF_DUAL_UNCERTIFIED) return 0;
    densify(c, s, sign, v);
    CHECK(distance(c, v, true) <= 1e-14 * norm(v, c->dim) + 4.0 * DBL_TRUE_MIN);
    return 0;
}

static bool finite_all(int32_t n, const double *v)
{
    for (int32_t k = 0; k < n; ++k)
        if (!isfinite(v[k])) return false;
    return true;
}

static int sound_both(const PfConeShape *c, PfSlice s)
{
    CHECK(sound(c, s, 1.0) == 0);
    CHECK(sound(c, s, -1.0) == 0);
    return 0;
}

/* X = Q diag(lambda) Q', Q a product of two random Householder reflections. */
static void random_psd(int32_t n, const double *lambda, double *X)
{
    double Q[MAXN * MAXN], u[MAXN];
    for (int32_t i = 0; i < n * n; ++i) Q[i] = (i % (n + 1)) == 0;
    for (int r = 0; r < 2; ++r)
    {
        double uu = 0.0;
        for (int32_t i = 0; i < n; ++i) uu += (u[i] = gauss()) * u[i];
        for (int32_t i = 0; i < n; ++i) /* Q <- Q H */
        {
            double qu = 0.0;
            for (int32_t k = 0; k < n; ++k) qu += Q[i * n + k] * u[k];
            for (int32_t k = 0; k < n; ++k) Q[i * n + k] -= 2.0 * qu * u[k] / uu;
        }
    }
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j)
        {
            double sum = 0.0;
            for (int32_t k = 0; k < n; ++k)
                sum += Q[i * n + k] * lambda[k] * Q[j * n + k];
            X[i * n + j] = sum;
        }
    for (int32_t i = 0; i < n; ++i) /* exactly symmetric */
        for (int32_t j = 0; j < i; ++j) X[j * n + i] = X[i * n + j];
}

/* The svec entries of the n x n X placed on matrix indices idx of a larger cone,
 * nonzero ones only, shuffled. */
static int32_t psd_slice(int32_t n, const double *X, const int32_t *idx,
                         double scale, int32_t *slot, double *val)
{
    int32_t k = 0;
    for (int32_t p = 0; p < n; ++p)
        for (int32_t q = 0; q <= p; ++q)
        {
            const double v = X[p * n + q] * (p == q ? 1.0 : SQRT2) * scale;
            if (v == 0.0) continue;
            slot[k] = pf_geometry_psd_slot(idx[p], idx[q]);
            val[k++] = v;
        }
    shuffle(k, slot, val);
    return k;
}

/* ---- PSD slots ------------------------------------------------------------------
 */

static int slots(void)
{
    int32_t slot = 0;
    for (int32_t i = 0; i < 2000; ++i)
        for (int32_t j = 0; j <= i; ++j, ++slot)
        {
            int32_t a, b;
            pf_geometry_psd_pair(slot, &a, &b);
            CHECK(a == i && b == j);
            CHECK(pf_geometry_psd_slot(i, j) == slot &&
                  pf_geometry_psd_slot(j, i) == slot);
        }
    /* the last slot of the largest order whose dimension is an int32 */
    const int32_t top = 65534;
    const int32_t last = (int32_t) ((int64_t) top * (top + 1) / 2 + top);
    int32_t a, b;
    pf_geometry_psd_pair(last, &a, &b);
    CHECK(a == top && b == top && pf_geometry_psd_slot(top, top) == last);
    return 0;
}

/* ---- Certified membership ----------------------------------------------------- */

/* pf_geometry_unit_dual against pf_geometry_dual on the unit slice of every slot,
 * and pf_geometry_psd_diagonal against the slots' pairs. */
static int unit_duals(void)
{
    PfConeShape shapes[64];
    int32_t n = 0;
    for (int32_t d = 1; d <= 8; ++d)
    {
        shapes[n++] = cone_of(SPRUCE_NONNEGATIVE, d);
        shapes[n++] = cone_of(SPRUCE_SOC, d);
        if (d >= 2) shapes[n++] = cone_of(SPRUCE_RSOC, d);
    }
    for (int32_t order = 1; order <= 30; ++order) shapes[n++] = psd_of(order);
    shapes[n++] = cone_of(SPRUCE_EXP, 3);
    shapes[n++] = pow_of(0.1);
    shapes[n++] = pow_of(0.5);
    shapes[n++] = pow_of(0.9);
    const double one = 1.0;
    for (int32_t c = 0; c < n; ++c)
        for (int32_t slot = 0; slot < shapes[c].dim; ++slot)
        {
            const PfSlice unit = sparse(1, &slot, &one);
            const bool certified =
                dual(&shapes[c], unit, 1.0) != PF_DUAL_UNCERTIFIED;
            CHECK(pf_geometry_unit_dual(&shapes[c], slot) == certified);
        }
    int32_t slot = 0;
    for (int32_t i = 0; i < 2000; ++i)
        for (int32_t j = 0; j <= i; ++j, ++slot)
            CHECK(pf_geometry_psd_diagonal(slot) == (i == j));
    const int32_t top = 65534;
    CHECK(pf_geometry_psd_diagonal(pf_geometry_psd_slot(top, top)));
    CHECK(!pf_geometry_psd_diagonal(pf_geometry_psd_slot(top, top - 1)));
    return 0;
}

static const double scales[] = {1.0, 1e150, 1e-150, 1e300, 1e-300, 1e-310};
enum
{
    NSCALES = sizeof(scales) / sizeof(scales[0])
};

static int second_order(void)
{
    const double deltas[] = {
        1.0,    1e-3,  1e-6, 1e-10, 1e-12, 4 * DBL_EPSILON, 0.0, -4 * DBL_EPSILON,
        -1e-12, -1e-6, -1.0};
    const int32_t dim = 60;
    const PfConeShape c = cone_of(SPRUCE_SOC, dim);
    for (int trial = 0; trial < 4000; ++trial)
    {
        const int32_t tail = 1 + trial % 30;
        const double delta = deltas[trial % 11],
                     scale = scales[trial / 11 % NSCALES];
        int32_t slot[MAXD];
        double val[MAXD], x[MAXD];
        pick(dim - 1, tail, slot);
        for (int32_t k = 0; k < tail; ++k)
        {
            ++slot[k];
            x[k] = gauss();
        }
        slot[tail] = 0;
        x[tail] = norm(x, tail) * (1.0 + delta);
        for (int32_t k = 0; k <= tail; ++k) val[k] = x[k] * scale;
        shuffle(tail + 1, slot, val);
        const PfSlice s = sparse(tail + 1, slot, val);
        CHECK(sound_both(&c, s) == 0);
        CHECK(dual(&c, s, -1.0) == PF_DUAL_UNCERTIFIED);
        if (delta >= 1e-12 && scale >= 1e-300)
            CHECK(dual(&c, s, 1.0) == PF_DUAL_INTERIOR);
        if (delta <= -1e-12) CHECK(dual(&c, s, 1.0) == PF_DUAL_UNCERTIFIED);
    }
    /* Exact boundaries coupling three coordinates or more are refused, at any
     * scale; one tail entry compares exactly. */
    const double tuples[][4] = {
        {5, 3, 4, 0}, {3, 2, 2, 1}, {7, 2, 3, 6}, {9, 1, 4, 8}};
    for (int k = 0; k < 4; ++k)
        for (int e = -500; e <= 500; e += 250)
        {
            double v[4];
            for (int i = 0; i < 4; ++i) v[i] = ldexp(tuples[k][i], e);
            const PfConeShape soc = cone_of(SPRUCE_SOC, 4);
            CHECK(dual(&soc, dense(&soc, v), 1.0) == PF_DUAL_UNCERTIFIED);
        }
    const int32_t two[] = {7, 0};
    const double on[] = {-1.0, 1.0}, in[] = {1.0, 1.0 + DBL_EPSILON};
    const double out[] = {1.0 + DBL_EPSILON, 1.0};
    CHECK(dual(&c, sparse(2, two, on), 1.0) == PF_DUAL_BOUNDARY);
    CHECK(dual(&c, sparse(2, two, in), 1.0) == PF_DUAL_INTERIOR);
    CHECK(dual(&c, sparse(2, two, out), 1.0) == PF_DUAL_UNCERTIFIED);
    const double t[] = {2.0}, zero[] = {0.0};
    const int32_t head[] = {0};
    CHECK(dual(&c, sparse(1, head, t), 1.0) == PF_DUAL_INTERIOR);
    CHECK(dual(&c, sparse(1, head, t), -1.0) == PF_DUAL_UNCERTIFIED);
    CHECK(dual(&c, sparse(1, head, zero), 1.0) == PF_DUAL_BOUNDARY);
    CHECK(dual(&c, sparse(0, head, t), 1.0) == PF_DUAL_BOUNDARY);
    return 0;
}

static int rotated(void)
{
    const double deltas[] = {1.0, 1e-3, 1e-8, 1e-12, 0.0, -1e-12, -1e-6, -1.0};
    const int32_t dim = 40;
    const PfConeShape c = cone_of(SPRUCE_RSOC, dim);
    for (int trial = 0; trial < 4000; ++trial)
    {
        const int32_t tail = 1 + trial % 20;
        const double delta = deltas[trial % 8], scale = scales[trial / 8 % NSCALES];
        int32_t slot[MAXD];
        double val[MAXD];
        pick(dim - 2, tail, slot);
        double q = 0.0;
        for (int32_t k = 0; k < tail; ++k)
        {
            slot[k] += 2;
            val[k] = gauss();
            q += val[k] * val[k];
        }
        /* u and v far apart sometimes: the direct form keeps their product exact */
        const double u = exp(between(-18.0, 18.0)) * sqrt(q);
        slot[tail] = 0;
        val[tail] = u;
        slot[tail + 1] = 1;
        val[tail + 1] = q * (1.0 + delta) / (2.0 * u);
        for (int32_t k = 0; k < tail + 2; ++k) val[k] *= scale;
        shuffle(tail + 2, slot, val);
        const PfSlice s = sparse(tail + 2, slot, val);
        CHECK(sound_both(&c, s) == 0);
        const bool plain = scale >= 1e-150 && finite_all(tail + 2, val);
        if (delta >= 1e-12 && plain) CHECK(dual(&c, s, 1.0) == PF_DUAL_INTERIOR);
        if (delta <= -1e-12 && plain) CHECK(dual(&c, s, 1.0) == PF_DUAL_UNCERTIFIED);
    }
    const PfConeShape r3 = cone_of(SPRUCE_RSOC, 3), r4 = cone_of(SPRUCE_RSOC, 4);
    const double b1[] = {1, 2, 2}, b2[] = {0.5, 1, 1}, b3[] = {2, 4.5, 3, 3};
    CHECK(dual(&r3, dense(&r3, b1), 1.0) == PF_DUAL_UNCERTIFIED);
    CHECK(dual(&r3, dense(&r3, b2), 1.0) == PF_DUAL_UNCERTIFIED);
    CHECK(dual(&r4, dense(&r4, b3), 1.0) == PF_DUAL_UNCERTIFIED);
    const double far[] = {1e8, 1e-8, 0}, axis[] = {3, 0, 0}, other[] = {0, 3, 0};
    const double leak[] = {3, 0, 1e-300}, neg[] = {-1, 1, 0}, zero[] = {0, 0, 0};
    CHECK(dual(&r3, dense(&r3, far), 1.0) == PF_DUAL_INTERIOR);
    CHECK(dual(&r3, dense(&r3, axis), 1.0) == PF_DUAL_BOUNDARY);
    CHECK(dual(&r3, dense(&r3, other), 1.0) == PF_DUAL_BOUNDARY);
    CHECK(dual(&r3, dense(&r3, leak), 1.0) == PF_DUAL_UNCERTIFIED);
    CHECK(dual(&r3, dense(&r3, neg), 1.0) == PF_DUAL_UNCERTIFIED);
    CHECK(dual(&r3, dense(&r3, zero), 1.0) == PF_DUAL_BOUNDARY);
    return 0;
}

static int semidefinite(void)
{
    const PfConeShape c = psd_of(MAXN);
    for (int trial = 0; trial < 3000; ++trial)
    {
        const int32_t n = 1 + trial % 7, kind = trial / 7 % 6;
        const double scale = scales[trial / 42 % 5]; /* no subnormals */
        int32_t idx[MAXN], slot[MAXD];
        double lambda[MAXN], X[MAXN * MAXN], val[MAXD];
        pick(MAXN, n, idx);
        for (int32_t k = 0; k < n; ++k) lambda[k] = between(0.1, 2.0);
        double least = 0.1; /* kind 0: definite, well inside */
        if (kind == 1) least = 1e-9;
        if (kind == 2) least = 4.0 * DBL_EPSILON * (uniform() - 0.5); /* rounding */
        if (kind == 3) least = -1e-9;
        if (kind == 4) /* repeated eigenvalues */
            for (int32_t k = 0; k < n; ++k) lambda[k] = 1.5;
        if (kind == 5) least = 0.0; /* a zero eigenvalue */
        if (kind != 0 && kind != 4) lambda[n - 1] = least;
        if (kind == 5 && n > 2) lambda[0] = lambda[n - 1] = 0.0; /* repeated zero */
        random_psd(n, lambda, X);
        const int32_t k = psd_slice(n, X, idx, scale, slot, val);
        const PfSlice s = sparse(k, slot, val);
        CHECK(sound_both(&c, s) == 0);
        if (kind == 0 || kind == 1 || kind == 4)
            CHECK(dual(&c, s, 1.0) == PF_DUAL_BOUNDARY);
        if (kind == 3 || (kind == 5 && n >= 2))
            CHECK(dual(&c, s, 1.0) == PF_DUAL_UNCERTIFIED);
    }
    /* A full slice is interior; diagonal and zero-row slices are decided by sign. */
    const PfConeShape p2 = psd_of(2), p3 = psd_of(3);
    const double full[] = {1, 0.5 * SQRT2, 1}, ones[] = {1, SQRT2, 1};
    const double diag[] = {1, 0, 0, 0, 0, 3}, leak[] = {1, 0, 0, 0, 0.1, 3};
    const double neg[] = {1, 0, -1e-300};
    CHECK(dual(&p2, dense(&p2, full), 1.0) == PF_DUAL_INTERIOR);
    CHECK(dual(&p2, dense(&p2, ones), 1.0) == PF_DUAL_UNCERTIFIED);
    CHECK(dual(&p3, dense(&p3, diag), 1.0) == PF_DUAL_BOUNDARY);
    CHECK(dual(&p3, dense(&p3, leak), 1.0) == PF_DUAL_UNCERTIFIED);
    CHECK(dual(&p2, dense(&p2, neg), 1.0) == PF_DUAL_UNCERTIFIED);
    /* Badly scaled: D X D with D = diag(1e100, 1, 1e-100) and a tridiagonal X. */
    const double X[] = {2, 1, 0, 1, 2, 1, 0, 1, 2}, D[] = {1e100, 1, 1e-100};
    double Y[9];
    for (int i = 0; i < 9; ++i) Y[i] = D[i / 3] * X[i] * D[i % 3];
    const int32_t idx[] = {3, 9, 5};
    int32_t slot[16];
    double val[16];
    const int32_t k = psd_slice(3, Y, idx, 1.0, slot, val);
    CHECK(dual(&c, sparse(k, slot, val), 1.0) == PF_DUAL_BOUNDARY);
    /* The identity of the full order. */
    double I[MAXD];
    for (int32_t i = 0, t = 0; i < MAXN; ++i)
        for (int32_t j = 0; j <= i; ++j) I[t++] = i == j;
    CHECK(dual(&c, dense(&c, I), 1.0) == PF_DUAL_INTERIOR);
    CHECK(dual(&c, dense(&c, I), -1.0) == PF_DUAL_UNCERTIFIED);
    return 0;
}

/* Whether the entries are finite normal numbers: subnormal ones lose the precision
 * that placed the point near the boundary. */
static bool normal3(const double *v)
{
    for (int k = 0; k < 3; ++k)
        if (!isfinite(v[k]) || (v[k] != 0.0 && fabs(v[k]) < DBL_MIN)) return false;
    return true;
}

static int exponential(void)
{
    const PfConeShape c = cone_of(SPRUCE_EXP, 3);
    const double deltas[] = {
        1.0, 1e-3, 1e-8, 4 * DBL_EPSILON, 0.0, -4 * DBL_EPSILON, -1e-8, -1.0};
    for (int trial = 0; trial < 6000; ++trial)
    {
        const double delta = deltas[trial % 8], scale = scales[trial / 8 % NSCALES];
        /* Dual boundary: w = -u e^(v / u) / e, here with r = v / u. */
        const double u = -exp(between(-5.0, 5.0)), r = between(-40.0, 40.0);
        const double v[3] = {u * scale, r * u * scale,
                             -u * exp(r - 1.0) * (1.0 + delta) * scale};
        const PfSlice s = dense(&c, v);
        CHECK(sound_both(&c, s) == 0);
        if (delta >= 1e-8 && normal3(v)) CHECK(dual(&c, s, 1.0) == PF_DUAL_INTERIOR);
        if (fabs(delta) <= 4 * DBL_EPSILON && normal3(v))
            CHECK(dual(&c, s, 1.0) != PF_DUAL_INTERIOR);
    }
    /* Boundary rays of K*: the face {u = 0, v, w >= 0} by sign. */
    const double rays[][3] = {{0, 1, 0}, {0, 0, 1}, {0, 2, 3}, {0, 0, 0}};
    for (int k = 0; k < 4; ++k)
        CHECK(dual(&c, dense(&c, rays[k]), 1.0) == PF_DUAL_BOUNDARY);
    const double strangers[][3] = {
        {0, -1, 1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, -1e-300}, {-1e-300, 0, 0}};
    for (int k = 0; k < 5; ++k)
        CHECK(dual(&c, dense(&c, strangers[k]), 1.0) == PF_DUAL_UNCERTIFIED);
    /* The curved boundary is never certified. */
    for (double v = -30.0; v <= 30.0; v += 0.37)
    {
        const double b[3] = {-1.0, v, exp(-v - 1.0)};
        CHECK(dual(&c, dense(&c, b), 1.0) == PF_DUAL_UNCERTIFIED);
        CHECK(sound(&c, dense(&c, b), 1.0) == 0);
    }
    /* exp(v / u) underflows: interior. */
    const double edge[] = {-1e-300, 1e300, 1e-300};
    CHECK(dual(&c, dense(&c, edge), 1.0) == PF_DUAL_INTERIOR);
    CHECK(sound(&c, dense(&c, edge), 1.0) == 0);
    return 0;
}

static int power(void)
{
    const double alphas[] = {0.5, 0.3, 0.01, 0.99, 1.0 / 3.0};
    const double deltas[] = {
        0.5, 1e-3, 1e-8, 4 * DBL_EPSILON, 0.0, -4 * DBL_EPSILON, -1e-8, -1.0};
    for (int trial = 0; trial < 6000; ++trial)
    {
        const PfConeShape c = pow_of(alphas[trial % 5]);
        const double a = c.alpha, delta = deltas[trial / 5 % 8];
        const double scale = scales[trial / 40 % NSCALES];
        const double u = exp(between(-5.0, 5.0)), v = exp(between(-5.0, 5.0));
        const double w = pow(u / a, a) * pow(v / (1.0 - a), 1.0 - a) * (1.0 - delta);
        const double d[3] = {u * scale, v * scale, (trial & 1 ? w : -w) * scale};
        const PfSlice s = dense(&c, d);
        CHECK(sound_both(&c, s) == 0);
        if (delta >= 1e-8 && normal3(d)) CHECK(dual(&c, s, 1.0) == PF_DUAL_INTERIOR);
        if (fabs(delta) <= 4 * DBL_EPSILON && normal3(d))
            CHECK(dual(&c, s, 1.0) != PF_DUAL_INTERIOR);
    }
    const PfConeShape c = pow_of(0.3);
    const double rays[][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 0}};
    for (int k = 0; k < 3; ++k)
        CHECK(dual(&c, dense(&c, rays[k]), 1.0) == PF_DUAL_BOUNDARY);
    const double inside[] = {1, 1, 0};
    CHECK(dual(&c, dense(&c, inside), 1.0) == PF_DUAL_INTERIOR);
    const double strangers[][3] = {{1, 0, 1e-300}, {-1, 1, 0}, {0, 0, 1}};
    for (int k = 0; k < 3; ++k)
        CHECK(dual(&c, dense(&c, strangers[k]), 1.0) == PF_DUAL_UNCERTIFIED);
    return 0;
}

static int supports(void)
{
    const PfConeShape soc = cone_of(SPRUCE_SOC, 3), p2 = psd_of(2);
    const PfConeShape ex = cone_of(SPRUCE_EXP, 3), rs = cone_of(SPRUCE_RSOC, 3);
    const double in[] = {2, 1, 1}, out[] = {1, 2, 0}, zero[] = {0, 0, 0};
    const unsigned below = PF_SUPPORT_BELOW, above = PF_SUPPORT_ABOVE;
    const unsigned interior = PF_SUPPORT_INTERIOR;
    CHECK(support(&soc, dense(&soc, in)) == (below | interior));
    const double minus[] = {-2, -1, -1};
    CHECK(support(&soc, dense(&soc, minus)) == (above | interior));
    CHECK(support(&soc, dense(&soc, out)) == 0);
    CHECK(support(&soc, dense(&soc, zero)) == (below | above));
    const double mixed[] = {1, 0, -1}, pd[] = {2, 0, 3};
    CHECK(support(&p2, dense(&p2, mixed)) == 0);
    CHECK(support(&p2, dense(&p2, pd)) == (below | interior));
    const double e1[] = {-1, 0, 1}, e2[] = {1, 0, -1}, face[] = {0, 1, 0};
    CHECK(support(&ex, dense(&ex, e1)) == (below | interior));
    CHECK(support(&ex, dense(&ex, e2)) == (above | interior));
    CHECK(support(&ex, dense(&ex, face)) == below);
    const double axis[] = {-1, 0, 0};
    CHECK(support(&rs, dense(&rs, axis)) == above);
    /* The support agrees with the test of both signs. */
    for (int trial = 0; trial < 2000; ++trial)
    {
        const PfConeShape cones[] = {soc, rs, ex, pow_of(0.4), psd_of(3)};
        const PfConeShape *c = &cones[trial % 5];
        double v[6];
        for (int32_t k = 0; k < c->dim; ++k)
            v[k] = trial % 3 ? gauss() : fabs(gauss());
        if (c->type == SPRUCE_SOC) v[0] = (trial % 2 ? 3.0 : -3.0) + v[0];
        const PfSlice s = dense(c, v);
        const unsigned f = support(c, s);
        const PfDual up = dual(c, s, 1.0), down = dual(c, s, -1.0);
        CHECK(((f & below) != 0) == (up != PF_DUAL_UNCERTIFIED));
        CHECK(((f & above) != 0) == (down != PF_DUAL_UNCERTIFIED));
        CHECK(((f & interior) != 0) ==
              (up == PF_DUAL_INTERIOR || down == PF_DUAL_INTERIOR));
    }
    return 0;
}

/* ---- Faces ----------------------------------------------------------------------
 */

static PfFace face_of(const PfConeShape *c, const double *v, int32_t *index)
{
    return face(c, dense(c, v), 1.0, index);
}

/* Roles of the coordinates, one character per slot: K kept, Z zero, + and -
 * orthant coordinates. */
static int roles(const PfConeShape *c, const PfFace *f, const int32_t *index,
                 const char *expected)
{
    static const char code[] = "KZ+-";
    for (int32_t k = 0; k < c->dim; ++k)
        CHECK(code[pf_geometry_role(c, f, index, k)] == expected[k]);
    return 0;
}

static int faces(void)
{
    int32_t index[MAXN];
    PfFace f;
    /* any cone: sigma interior collapses it */
    const PfConeShape soc = cone_of(SPRUCE_SOC, 3), rs = cone_of(SPRUCE_RSOC, 4);
    const double soc_in[] = {2, 1, 0.5}, soc_ray[] = {1, 1, 0},
                 rs_in[] = {1, 2, 0.5, 0};
    f = face_of(&soc, soc_in, index);
    CHECK(f.kind == PF_FACE_COLLAPSE && roles(&soc, &f, index, "ZZZ") == 0);
    CHECK(face_of(&soc, soc_ray, index).kind == PF_FACE_NONE); /* a ray of SOC */
    f = face_of(&rs, rs_in, index);
    CHECK(f.kind == PF_FACE_COLLAPSE && roles(&rs, &f, index, "ZZZZ") == 0);
    /* RSOC axes */
    const double eu[] = {3, 0, 0, 0}, ev[] = {0, 2, 0, 0};
    f = face_of(&rs, eu, index);
    CHECK(f.kind == PF_FACE_RSOC_U && roles(&rs, &f, index, "Z+ZZ") == 0);
    f = face_of(&rs, ev, index);
    CHECK(f.kind == PF_FACE_RSOC_V && roles(&rs, &f, index, "+ZZZ") == 0);
    const PfConeShape pair = cone_of(SPRUCE_RSOC, 2);
    f = face_of(&pair, eu, index);
    CHECK(f.kind == PF_FACE_RSOC_U && roles(&pair, &f, index, "Z+") == 0);
    /* PSD: I = {1, 3} of order 4, the rest {0, 2} kept as PSD of order 2 */
    const PfConeShape p4 = psd_of(4), p3 = psd_of(3);
    double s4[10] = {0};
    s4[pf_geometry_psd_slot(1, 1)] = 2.0;
    s4[pf_geometry_psd_slot(3, 3)] = 1.0;
    s4[pf_geometry_psd_slot(3, 1)] = 0.5 * SQRT2;
    f = face_of(&p4, s4, index);
    CHECK(f.kind == PF_FACE_PSD && f.n_index == 2 && index[0] == 1 && index[1] == 3);
    /* slots: 00 10 11 20 21 22 30 31 32 33 */
    CHECK(roles(&p4, &f, index, "KZZKZKZZZZ") == 0);
    CHECK(pf_geometry_reduced_order(&p4, &f) == 2);
    /* one index left: an orthant coordinate */
    double s3[6] = {0};
    s3[pf_geometry_psd_slot(0, 0)] = 1.0;
    s3[pf_geometry_psd_slot(2, 2)] = 1.0;
    s3[pf_geometry_psd_slot(2, 0)] = -0.5;
    f = face_of(&p3, s3, index);
    CHECK(f.kind == PF_FACE_PSD && f.n_index == 2 &&
          roles(&p3, &f, index, "ZZ+ZZZ") == 0);
    CHECK(pf_geometry_reduced_order(&p3, &f) == 0);
    /* a single diagonal (affine STRUCTURAL e_r) */
    double e22[6] = {0};
    e22[pf_geometry_psd_slot(2, 2)] = 1.0;
    f = face_of(&p3, e22, index);
    CHECK(f.kind == PF_FACE_PSD && f.n_index == 1 && index[0] == 2);
    CHECK(roles(&p3, &f, index, "KKKZZZ") == 0 &&
          pf_geometry_reduced_order(&p3, &f) == 2);
    /* definite on every index: collapse; a zero diagonal with its row: none */
    const double full[] = {2, 0.1, 3, 0, 0.2, 1};
    CHECK(face_of(&p3, full, index).kind == PF_FACE_COLLAPSE);
    const double leak[] = {0, 0.1, 3, 0, 0, 1};
    CHECK(face_of(&p3, leak, index).kind == PF_FACE_NONE);
    /* EXP */
    const PfConeShape ex = cone_of(SPRUCE_EXP, 3);
    const double ey[] = {0, 2, 0}, eyz[] = {0, 1, 3}, ez[] = {0, 0, 1};
    const double ex_in[] = {-1, 0, 1}, ex_curve[] = {-1, 0, exp(-1.0)};
    f = face_of(&ex, ey, index);
    CHECK(f.kind == PF_FACE_EXP_Y && roles(&ex, &f, index, "-Z+") == 0);
    f = face_of(&ex, eyz, index);
    CHECK(f.kind == PF_FACE_EXP_YZ && roles(&ex, &f, index, "-ZZ") == 0);
    CHECK(face_of(&ex, ez, index).kind == PF_FACE_EXP_YZ);
    CHECK(face_of(&ex, ex_in, index).kind == PF_FACE_COLLAPSE);
    CHECK(face_of(&ex, ex_curve, index).kind == PF_FACE_NONE);
    /* POW */
    const PfConeShape pw = pow_of(0.3);
    const double px[] = {2, 0, 0}, py[] = {0, 5, 0}, p_in[] = {1, 1, 0.5};
    f = face_of(&pw, px, index);
    CHECK(f.kind == PF_FACE_POW_X && roles(&pw, &f, index, "Z+Z") == 0);
    f = face_of(&pw, py, index);
    CHECK(f.kind == PF_FACE_POW_Y && roles(&pw, &f, index, "+ZZ") == 0);
    CHECK(face_of(&pw, p_in, index).kind == PF_FACE_COLLAPSE);
    /* a negated slice exposes from above; zero and uncertified slices nothing */
    const double neg_u[] = {-3, 0, 0, 0}, zero[] = {0, 0, 0, 0};
    CHECK(face(&rs, dense(&rs, neg_u), -1.0, index).kind == PF_FACE_RSOC_U);
    CHECK(face_of(&rs, neg_u, index).kind == PF_FACE_NONE);
    CHECK(face_of(&rs, zero, index).kind == PF_FACE_NONE);
    /* affine STRUCTURAL: e_r of an SOC t collapses it */
    const double et[] = {1, 0, 0};
    CHECK(face_of(&soc, et, index).kind == PF_FACE_COLLAPSE);
    return 0;
}

/* ---- Repair
 * ----------------------------------------------------------------------- */

/* Membership in K*, from the definitions in spruce.h in long double: independent of
 * the library, and resolving points far out of balance, which the distances do not
 * always. PSD goes to the distance. */
static bool in_dual(const PfConeShape *c, const double *v)
{
    typedef long double R;
    R sum = 0.0L;
    switch (c->type)
    {
        case SPRUCE_NONNEGATIVE:
            for (int32_t k = 0; k < c->dim; ++k)
                if (v[k] < 0.0) return false;
            return true;
        case SPRUCE_SOC:
            for (int32_t k = 1; k < c->dim; ++k) sum += (R) v[k] * v[k];
            return v[0] >= 0.0 && (R) v[0] * v[0] >= sum;
        case SPRUCE_RSOC:
            for (int32_t k = 2; k < c->dim; ++k) sum += (R) v[k] * v[k];
            return v[0] >= 0.0 && v[1] >= 0.0 && 2.0L * v[0] * v[1] >= sum;
        case SPRUCE_PSD:
            return distance(c, v, true) == 0.0;
        case SPRUCE_EXP:
            if (v[0] == 0.0) return v[1] >= 0.0 && v[2] >= 0.0;
            return v[0] < 0.0 && v[2] > 0.0 &&
                   logl(-(R) v[0]) + (R) v[1] / v[0] <= 1.0L + logl((R) v[2]);
        case SPRUCE_POW:
            if (v[0] < 0.0 || v[1] < 0.0) return false;
            if (v[2] == 0.0) return true;
            if (v[0] == 0.0 || v[1] == 0.0) return false;
            return c->alpha * logl((R) v[0] / c->alpha) +
                       (1.0L - c->alpha) * logl((R) v[1] / (1.0L - c->alpha)) >=
                   logl(fabsl((R) v[2]));
    }
    return false;
}

/* How much less than lambda must leave S + lambda sigma outside K*. A collapse
 * returns the least lambda that certifies, which exceeds the least one by about the
 * rounding bound of the test over the margin of sigma. */
static double backoff = 1e-4;

/* S + lambda sigma lies within 1e-12 of K*, and lambda is the least: a little less
 * leaves it outside. */
static int repaired(const PfConeShape *c, PfSlice s, double sign, const double *S,
                    double lambda, bool least)
{
    double v[MAXD], b[MAXD];
    densify(c, s, sign, v);
    CHECK(lambda >= 0.0 && isfinite(lambda));
    for (int32_t k = 0; k < c->dim; ++k) b[k] = S[k] + lambda * v[k];
    const double size = norm(S, c->dim) + lambda * norm(v, c->dim);
    CHECK(distance(c, b, true) <= 1e-12 * size);
    if (least && lambda > 0.0)
    {
        for (int32_t k = 0; k < c->dim; ++k)
            b[k] = S[k] + (1.0 - backoff) * lambda * v[k];
        CHECK(!in_dual(c, b));
    }
    return 0;
}

/* Classifies sign * s, repairs S along it, and checks the result. */
static int repair_case(const PfConeShape *c, PfSlice s, double sign, const double *S,
                       double tol, PfFaceKind kind, bool exists)
{
    int32_t index[MAXN];
    double lambda = -1.0;
    const PfFace f = face(c, s, sign, index);
    CHECK(f.kind == kind);
    const PfGeometryWork w = take(pf_geometry_repair_work(c));
    const bool found = pf_geometry_repair(c, &f, index, s, sign, S, tol, &lambda, w);
    give(w);
    CHECK(found == exists);
    if (found) CHECK(repaired(c, s, sign, S, lambda, true) == 0);
    return 0;
}

static int repair_collapse(void)
{
    for (int trial = 0; trial < 3000; ++trial)
    {
        const int type = trial % 6;
        PfConeShape c = cone_of(SPRUCE_SOC, 2 + trial % 9);
        double sigma[MAXD], S[MAXD];
        const double margin = trial / 6 % 3 == 0   ? 1.0
                              : trial / 6 % 3 == 1 ? 1e-3
                                                   : 1e-8;
        const double scale = trial / 18 % 3 == 0   ? 1.0
                             : trial / 18 % 3 == 1 ? 1e100
                                                   : 1e-100;
        if (type == 0) /* SOC */
        {
            for (int32_t k = 1; k < c.dim; ++k) sigma[k] = gauss();
            sigma[0] = norm(sigma + 1, c.dim - 1) * (1.0 + margin);
        }
        else if (type == 1) /* RSOC */
        {
            c = cone_of(SPRUCE_RSOC, 3 + trial % 7);
            double q = 0.0;
            for (int32_t k = 2; k < c.dim; ++k) q += (sigma[k] = gauss()) * sigma[k];
            sigma[0] = exp(between(-3.0, 3.0));
            sigma[1] = (q + 1e-300) * (1.0 + margin) / (2.0 * sigma[0]);
        }
        else if (type == 2) /* PSD */
        {
            c = psd_of(1 + trial % 6);
            double lambda[MAXN], X[MAXN * MAXN];
            int32_t idx[MAXN], slot[MAXD];
            double val[MAXD];
            for (int32_t k = 0; k < c.order; ++k)
            {
                lambda[k] = between(1.0, 2.0);
                idx[k] = k;
            }
            lambda[0] = margin;
            random_psd(c.order, lambda, X);
            const int32_t n = psd_slice(c.order, X, idx, 1.0, slot, val);
            densify(&c, sparse(n, slot, val), 1.0, sigma);
        }
        else if (type == 3) /* EXP: u < 0 and w above -u e^(v/u) / e */
        {
            c = cone_of(SPRUCE_EXP, 3);
            sigma[0] = -exp(between(-2.0, 2.0));
            sigma[1] = between(-3.0, 3.0);
            sigma[2] = -sigma[0] * exp(sigma[1] / sigma[0] - 1.0) * (1.0 + margin);
        }
        else if (type == 4) /* POW */
        {
            c = pow_of(between(0.05, 0.95));
            sigma[0] = exp(between(-2.0, 2.0));
            sigma[1] = exp(between(-2.0, 2.0));
            sigma[2] = between(-1.0, 1.0) * pow(sigma[0] / c.alpha, c.alpha) *
                       pow(sigma[1] / (1.0 - c.alpha), 1.0 - c.alpha) /
                       (1.0 + margin);
        }
        else
        {
            c = cone_of(SPRUCE_NONNEGATIVE, 1 + trial % 5);
            for (int32_t k = 0; k < c.dim; ++k) sigma[k] = between(0.1, 2.0);
        }
        for (int32_t k = 0; k < c.dim; ++k) S[k] = gauss() * scale;
        if (trial % 7 == 0) /* already in K*: lambda = 0 */
            for (int32_t k = 0; k < c.dim; ++k) S[k] = sigma[k] * scale;
        const PfSlice s = dense(&c, sigma);
        CHECK(dual(&c, s, 1.0) == PF_DUAL_INTERIOR);
        backoff = margin >= 1e-3 ? 1e-4 : 1e-2;
        CHECK(repair_case(&c, s, 1.0, S, 0.0, PF_FACE_COLLAPSE, true) == 0);
    }
    backoff = 1e-4;
    return 0;
}

static int repair_rsoc(void)
{
    const PfConeShape c = cone_of(SPRUCE_RSOC, 5);
    for (int trial = 0; trial < 2000; ++trial)
    {
        const int axis = trial % 2;
        double sig[5] = {0}, S[5];
        sig[axis] = between(0.1, 3.0);
        for (int k = 0; k < 5; ++k) S[k] = gauss();
        S[1 - axis] = fabs(S[1 - axis]); /* in the dual of the face */
        const PfFaceKind kind = axis == 0 ? PF_FACE_RSOC_U : PF_FACE_RSOC_V;
        CHECK(repair_case(&c, dense(&c, sig), 1.0, S, 0.0, kind, true) == 0);
        /* s_v = 0: exists only with s_x = 0 */
        S[1 - axis] = 0.0;
        CHECK(repair_case(&c, dense(&c, sig), 1.0, S, 0.0, kind, false) == 0);
        S[2] = S[3] = S[4] = 0.0;
        CHECK(repair_case(&c, dense(&c, sig), 1.0, S, 0.0, kind, true) == 0);
        /* at a tolerance: s_v and s_x within it count as zero */
        S[1 - axis] = 1e-20;
        S[3] = 1e-20;
        CHECK(repair_case(&c, dense(&c, sig), 1.0, S, 1e-12, kind, true) == 0);
        S[3] = 1.0;
        CHECK(repair_case(&c, dense(&c, sig), 1.0, S, 1e-12, kind, false) == 0);
        CHECK(repair_case(&c, dense(&c, sig), 1.0, S, 0.0, kind, true) == 0);
        /* outside the dual of the face */
        S[1 - axis] = -1.0;
        CHECK(repair_case(&c, dense(&c, sig), 1.0, S, 0.0, kind, false) == 0);
    }
    return 0;
}

static int repair_psd(void)
{
    for (int trial = 0; trial < 2000; ++trial)
    {
        const PfConeShape c = psd_of(2 + trial % 6);
        const int32_t m = c.order, nI = 1 + (int32_t) (uniform() * (m - 1));
        const int32_t nJ = m - nI, rank = (int32_t) (uniform() * (nJ + 1));
        int32_t perm[MAXN], I[MAXN], J[MAXN];
        pick(m, m, perm);
        for (int32_t k = 0; k < nI; ++k) I[k] = perm[k];
        for (int32_t k = 0; k < nJ; ++k) J[k] = perm[nI + k];
        /* sigma: definite on I */
        double lambda[MAXN], D[MAXN * MAXN], SJJ[MAXN * MAXN], sigma[MAXD], S[MAXD];
        int32_t slot[MAXD];
        double val[MAXD];
        for (int32_t k = 0; k < nI; ++k) lambda[k] = between(0.2, 2.0);
        random_psd(nI, lambda, D);
        const int32_t n = psd_slice(nI, D, I, 1.0, slot, val);
        densify(&c, sparse(n, slot, val), 1.0, sigma);
        /* S: S_JJ PSD of the given rank, S_JI = S_JJ Y in its range, S_II any */
        for (int32_t k = 0; k < nJ; ++k)
            lambda[k] = k < rank ? between(0.1, 2.0) : 0.0;
        random_psd(nJ, lambda, SJJ);
        double Y[MAXN * MAXN];
        for (int32_t k = 0; k < nJ * nI; ++k) Y[k] = gauss();
        for (int32_t k = 0; k < c.dim; ++k) S[k] = 0.0;
        for (int32_t a = 0; a < nJ; ++a)
        {
            for (int32_t b = 0; b <= a; ++b)
                S[pf_geometry_psd_slot(J[a], J[b])] =
                    SJJ[a * nJ + b] * (a == b ? 1 : SQRT2);
            for (int32_t p = 0; p < nI; ++p)
            {
                double t = 0.0;
                for (int32_t b = 0; b < nJ; ++b)
                    t += SJJ[a * nJ + b] * Y[b * nI + p];
                S[pf_geometry_psd_slot(J[a], I[p])] = t * SQRT2;
            }
        }
        for (int32_t p = 0; p < nI; ++p)
            for (int32_t q = 0; q <= p; ++q)
                S[pf_geometry_psd_slot(I[p], I[q])] = gauss() * (p == q ? 1 : SQRT2);
        const PfSlice s = dense(&c, sigma);
        CHECK(repair_case(&c, s, 1.0, S, 0.0, PF_FACE_PSD, true) == 0);
        /* the range condition fails: a coupling to a null direction of S_JJ */
        if (rank < nJ)
        {
            for (int32_t a = 0; a < nJ; ++a)
                for (int32_t b = 0; b <= a; ++b)
                    S[pf_geometry_psd_slot(J[a], J[b])] =
                        a == b && a < rank ? 1.0 : 0.0; /* diag(1, .., 0, ..) */
            for (int32_t a = 0; a < nJ; ++a)
                for (int32_t p = 0; p < nI; ++p)
                    S[pf_geometry_psd_slot(J[a], I[p])] = a < rank ? gauss() : 0.0;
            CHECK(repair_case(&c, s, 1.0, S, 0.0, PF_FACE_PSD, true) == 0);
            S[pf_geometry_psd_slot(J[nJ - 1], I[0])] = 0.3;
            CHECK(repair_case(&c, s, 1.0, S, 0.0, PF_FACE_PSD, false) == 0);
            /* within the tolerance, relative to max |S|, it counts as zero */
            double top = 0.0;
            S[pf_geometry_psd_slot(J[nJ - 1], I[0])] = 0.0;
            for (int32_t k = 0; k < c.dim; ++k) top = fmax(top, fabs(S[k]));
            S[pf_geometry_psd_slot(J[nJ - 1], I[0])] = 1e-3 * 1e-12 * top;
            CHECK(repair_case(&c, s, 1.0, S, 1e-12, PF_FACE_PSD, true) == 0);
        }
        /* S_JJ not PSD: outside the dual of the face */
        if (nJ > 0)
        {
            S[pf_geometry_psd_slot(J[0], J[0])] = -1.0;
            CHECK(repair_case(&c, s, 1.0, S, 0.0, PF_FACE_PSD, false) == 0);
        }
    }
    return 0;
}

static int repair_exp_pow(void)
{
    const PfConeShape ex = cone_of(SPRUCE_EXP, 3);
    for (int trial = 0; trial < 3000; ++trial)
    {
        const double c = between(0.1, 3.0);
        const double scale = trial % 3 == 0 ? 1.0 : trial % 3 == 1 ? 1e80 : 1e-80;
        /* EXP y = 0: S in {s_x <= 0, s_z >= 0} */
        const double ey[3] = {0, c, 0};
        double S[3] = {-fabs(gauss()) * scale, gauss() * scale,
                       fabs(gauss()) * scale};
        CHECK(repair_case(&ex, dense(&ex, ey), 1.0, S, 0.0, PF_FACE_EXP_Y, true) ==
              0);
        const double sx = S[0], sz = S[2];
        S[0] = 0.0; /* s_x = 0: s_y + lambda c >= 0 */
        CHECK(repair_case(&ex, dense(&ex, ey), 1.0, S, 0.0, PF_FACE_EXP_Y, true) ==
              0);
        S[0] = sx;
        S[2] = 0.0; /* s_x < 0, s_z = 0: none */
        CHECK(repair_case(&ex, dense(&ex, ey), 1.0, S, 0.0, PF_FACE_EXP_Y, false) ==
              0);
        S[2] = sz;
        /* EXP y = z = 0, sigma = (0, a, c); with a = 0 the least lambda grows as
         * |s_x| e^(s_y / s_x), kept finite here (overflow is a case below) */
        const double a = trial % 4 == 0 ? 0.0 : between(0.1, 2.0);
        const double eyz[3] = {0, a, c};
        S[1] = fmax(S[1], 20.0 * S[0]); /* s_y / s_x <= 20 */
        CHECK(repair_case(&ex, dense(&ex, eyz), 1.0, S, 0.0, PF_FACE_EXP_YZ, true) ==
              0);
        S[0] = 0.0;
        S[1] = -fabs(S[1]) - scale; /* s_y < 0: needs a > 0 */
        CHECK(repair_case(&ex, dense(&ex, eyz), 1.0, S, 0.0, PF_FACE_EXP_YZ,
                          a > 0.0) == 0);
        S[1] = -S[1];
        CHECK(repair_case(&ex, dense(&ex, eyz), 1.0, S, 0.0, PF_FACE_EXP_YZ, true) ==
              0);
        /* POW x = 0 and y = 0 */
        const PfConeShape pw = pow_of(between(0.05, 0.95));
        for (int axis = 0; axis < 2; ++axis)
        {
            const PfFaceKind kind = axis == 0 ? PF_FACE_POW_X : PF_FACE_POW_Y;
            double e[3] = {0, 0, 0}, P[3];
            e[axis] = c;
            for (int k = 0; k < 3; ++k) P[k] = gauss() * scale;
            P[1 - axis] = fabs(P[1 - axis]);
            CHECK(repair_case(&pw, dense(&pw, e), 1.0, P, 0.0, kind, true) == 0);
            P[1 - axis] = 0.0; /* s_b = 0: exists only with s_z = 0 */
            CHECK(repair_case(&pw, dense(&pw, e), 1.0, P, 0.0, kind, false) == 0);
            P[2] = 0.0;
            CHECK(repair_case(&pw, dense(&pw, e), 1.0, P, 0.0, kind, true) == 0);
        }
    }
    /* the least lambda overflows: none is finite */
    const double huge[3] = {-1.0, -1000.0, 0.0}, ez[3] = {0, 0, 1};
    CHECK(repair_case(&ex, dense(&ex, ez), 1.0, huge, 0.0, PF_FACE_EXP_YZ, false) ==
          0);
    return 0;
}

/* ---- Envelopes -------------------------------------------------------------------
 */

/* A step's certificate is certified by both codes, its bound is near `expect`
 * (unless NaN) and holds on every sampled point of K in the box. */
static int check_step(const PfConeShape *c, const double *lo, const double *hi,
                      int32_t slot, bool upper, double expect, double tolerance)
{
    int32_t ds[MAXD], dn;
    double dv[MAXD], bound, v[MAXD], x[MAXD];
    const bool ok =
        pf_geometry_envelope(c, lo, hi, slot, upper, SLACK, ds, dv, &dn, &bound);
    CHECK(ok);
    const PfSlice d = sparse(dn, ds, dv);
    CHECK(dual(c, d, 1.0) != PF_DUAL_UNCERTIFIED);
    densify(c, d, 1.0, v);
    CHECK(distance(c, v, true) <= 1e-15 * norm(v, c->dim));
    double size = fabs(expect);
    for (int32_t k = 0; k < c->dim; ++k)
    {
        if (isfinite(lo[k])) size = fmax(size, fabs(lo[k]));
        if (isfinite(hi[k])) size = fmax(size, fabs(hi[k]));
    }
    if (!isnan(expect)) CHECK(fabs(bound - expect) <= tolerance * size);
    double span[MAXD], base[MAXD];
    for (int32_t k = 0; k < c->dim; ++k)
    {
        base[k] = isfinite(lo[k]) ? lo[k] : hi[k] - 10.0 * (fabs(hi[k]) + 1.0);
        span[k] =
            (isfinite(hi[k]) ? hi[k] : lo[k] + 10.0 * (fabs(lo[k]) + 1.0)) - base[k];
    }
    for (int sample = 0; sample < 400; ++sample)
    {
        for (int32_t k = 0; k < c->dim; ++k) x[k] = base[k] + span[k] * uniform();
        if (distance(c, x, false) > 0.0) continue;
        CHECK(upper ? x[slot] <= bound : x[slot] >= bound);
    }
    return 0;
}

/* p times `scale`, and a box around it, each side out by up to `r` of |p_k| +
 * 0.1 scale. */
static void box(int32_t n, double *p, double r, double scale, double *lo, double *hi)
{
    for (int32_t k = 0; k < n; ++k)
    {
        p[k] *= scale;
        const double w = r * (fabs(p[k]) + 0.1 * scale);
        lo[k] = p[k] - w * uniform();
        hi[k] = p[k] + w * uniform();
    }
}

static double nearest(double lo, double hi)
{
    return lo > 0.0 ? lo : hi < 0.0 ? hi : 0.0;
}

/* Envelopes are positively homogeneous: boxes at these scales give scaled bounds. */
static double box_scale(int trial)
{
    return trial % 3 == 0 ? 1.0 : trial % 3 == 1 ? 1e100 : 1e-100;
}

static int envelope_soc(void)
{
    for (int trial = 0; trial < 600; ++trial)
    {
        const PfConeShape c = cone_of(SPRUCE_SOC, 2 + trial % 5);
        const int32_t n = c.dim;
        double p[MAXD], lo[MAXD], hi[MAXD];
        for (int32_t k = 1; k < n; ++k) p[k] = gauss();
        p[0] = norm(p + 1, n - 1) * between(1.05, 2.0) + 0.05;
        box(n, p, between(0.05, 0.6), box_scale(trial), lo, hi);
        double mm = 0.0;
        for (int32_t k = 1; k < n; ++k)
            mm += nearest(lo[k], hi[k]) * nearest(lo[k], hi[k]);
        CHECK(check_step(&c, lo, hi, 0, false, sqrt(mm), 1e-8) == 0);
        for (int32_t i = 1; i < n; ++i)
        {
            const double m = nearest(lo[i], hi[i]);
            const double b2 = hi[0] * hi[0] - (mm - m * m);
            const double expect = b2 > 1e-6 * hi[0] * hi[0] ? sqrt(b2) : NAN;
            CHECK(check_step(&c, lo, hi, i, true, expect, 1e-6) == 0);
            CHECK(check_step(&c, lo, hi, i, false, isnan(expect) ? NAN : -expect,
                             1e-6) == 0);
        }
    }
    /* B = 0: the tail fills T exactly; the bound stays valid */
    const PfConeShape c = cone_of(SPRUCE_SOC, 3);
    const double lo[] = {0, 3, 4}, hi[] = {5, 3.5, 4.5};
    CHECK(check_step(&c, lo, hi, 1, true, NAN, 0.0) == 0);
    /* an infinite T gives no bound on x */
    const double open[] = {0, PF_INF, 1};
    int32_t ds[4], dn;
    double dv[4], bound;
    CHECK(!pf_geometry_envelope(&c, lo, open, 1, true, SLACK, ds, dv, &dn, &bound));
    return 0;
}

static int envelope_rsoc(void)
{
    for (int trial = 0; trial < 600; ++trial)
    {
        const PfConeShape c = cone_of(SPRUCE_RSOC, 3 + trial % 4);
        const int32_t n = c.dim;
        double p[MAXD], lo[MAXD], hi[MAXD];
        double q = 0.0;
        for (int32_t k = 2; k < n; ++k) q += (p[k] = gauss()) * p[k];
        p[0] = exp(between(-1.0, 1.0));
        p[1] = (q + 0.1) * between(1.05, 2.0) / (2.0 * p[0]);
        box(n, p, between(0.05, 0.5), box_scale(trial), lo, hi);
        double mm = 0.0;
        for (int32_t k = 2; k < n; ++k)
            mm += nearest(lo[k], hi[k]) * nearest(lo[k], hi[k]);
        CHECK(check_step(&c, lo, hi, 0, false, mm / (2.0 * hi[1]), 1e-8) == 0);
        CHECK(check_step(&c, lo, hi, 1, false, mm / (2.0 * hi[0]), 1e-8) == 0);
        for (int32_t i = 2; i < n; ++i)
        {
            const double m = nearest(lo[i], hi[i]);
            const double b2 = 2.0 * hi[0] * hi[1] - (mm - m * m);
            const double expect = b2 > 1e-6 * hi[0] * hi[1] ? sqrt(b2) : NAN;
            CHECK(check_step(&c, lo, hi, i, true, expect, 1e-6) == 0);
            CHECK(check_step(&c, lo, hi, i, false, isnan(expect) ? NAN : -expect,
                             1e-6) == 0);
        }
    }
    return 0;
}

static int envelope_psd(void)
{
    for (int trial = 0; trial < 300; ++trial)
    {
        const PfConeShape c = psd_of(2 + trial % 3);
        const int32_t m = c.order;
        double lambda[MAXN], X[MAXN * MAXN], p[MAXD], lo[MAXD], hi[MAXD];
        for (int32_t k = 0; k < m; ++k) lambda[k] = between(0.2, 2.0);
        random_psd(m, lambda, X);
        for (int32_t i = 0; i < m; ++i)
            for (int32_t j = 0; j <= i; ++j)
                p[pf_geometry_psd_slot(i, j)] =
                    X[i * m + j] * (i == j ? 1.0 : SQRT2);
        box(c.dim, p, between(0.02, 0.3), box_scale(trial), lo, hi);
        for (int32_t i = 0; i < m; ++i)
        {
            double best = 0.0;
            for (int32_t j = 0; j < m; ++j)
            {
                if (j == i) continue;
                const int32_t s = pf_geometry_psd_slot(i, j);
                const double t = nearest(lo[s], hi[s]);
                best = fmax(best, t * t / (2.0 * hi[pf_geometry_psd_slot(j, j)]));
            }
            CHECK(check_step(&c, lo, hi, pf_geometry_psd_slot(i, i), false, best,
                             1e-8) == 0);
            for (int32_t j = 0; j < i; ++j)
            {
                const double b = SQRT2 * sqrt(hi[pf_geometry_psd_slot(i, i)] *
                                              hi[pf_geometry_psd_slot(j, j)]);
                const int32_t s = pf_geometry_psd_slot(i, j);
                CHECK(check_step(&c, lo, hi, s, true, b, 1e-8) == 0);
                CHECK(check_step(&c, lo, hi, s, false, -b, 1e-8) == 0);
            }
        }
    }
    return 0;
}

static int envelope_exp(void)
{
    const PfConeShape c = cone_of(SPRUCE_EXP, 3);
    for (int trial = 0; trial < 1500; ++trial)
    {
        double p[3], lo[3], hi[3];
        p[1] = between(0.3, 3.0);
        p[0] = between(-3.0, 3.0);
        p[2] = p[1] * exp(p[0] / p[1]) * between(1.05, 3.0);
        box(3, p, between(0.05, 0.8), box_scale(trial), lo, hi);
        /* the extremes by a fine grid over y in the box */
        double zmin = INFINITY, xmax = -INFINITY;
        const double y0 = fmax(lo[1], 1e-12 * hi[1]);
        for (int k = 0; k <= 20000; ++k)
        {
            const double y = y0 + (hi[1] - y0) * k / 20000.0;
            zmin = fmin(zmin, y * exp(lo[0] / y));
            xmax = fmax(xmax, y * log(hi[2] / y));
        }
        CHECK(check_step(&c, lo, hi, 2, false,
                         lo[1] > 0.0 || lo[0] > 0.0 ? zmin : NAN, 1e-6) == 0);
        CHECK(check_step(&c, lo, hi, 0, true, xmax, 1e-6) == 0);
        CHECK(check_step(&c, lo, hi, 1, false, 0.0, 0.0) == 0);
    }
    /* boundary rays: y in [0, 0] gives z >= 0 only; an infinite z_hi no bound on x
     */
    const double lo[] = {-1, 0, 0}, hi[] = {0, 0, 2}, open[] = {0, 1, PF_INF};
    CHECK(check_step(&c, lo, hi, 2, false, 0.0, 0.0) == 0);
    int32_t ds[3], dn;
    double dv[3], bound;
    CHECK(!pf_geometry_envelope(&c, lo, open, 0, true, SLACK, ds, dv, &dn, &bound));
    CHECK(!pf_geometry_envelope(&c, lo, hi, 0, true, SLACK, ds, dv, &dn, &bound));
    return 0;
}

static int envelope_pow(void)
{
    for (int trial = 0; trial < 1500; ++trial)
    {
        const PfConeShape c = pow_of(between(0.05, 0.95));
        const double a = c.alpha;
        double p[3], lo[3], hi[3];
        p[0] = between(0.3, 3.0);
        p[1] = between(0.3, 3.0);
        p[2] = (trial % 2 ? 1.0 : -1.0) * pow(p[0], a) * pow(p[1], 1.0 - a) *
               between(0.2, 0.9);
        box(3, p, between(0.05, 0.6), box_scale(trial), lo, hi);
        const double b = pow(hi[0], a) * pow(hi[1], 1.0 - a);
        CHECK(check_step(&c, lo, hi, 2, true, b, 1e-6) == 0);
        CHECK(check_step(&c, lo, hi, 2, false, -b, 1e-6) == 0);
        const double mz = fabs(nearest(lo[2], hi[2]));
        const double lx = pow(mz * pow(hi[1], a - 1.0), 1.0 / a);
        const double ly = pow(mz * pow(hi[0], -a), 1.0 / (1.0 - a));
        CHECK(check_step(&c, lo, hi, 0, false, lx, 1e-6) == 0);
        CHECK(check_step(&c, lo, hi, 1, false, ly, 1e-6) == 0);
    }
    return 0;
}

/* ---- Directions
 * -------------------------------------------------------------------- */

/* For c outside K*, a direction in K with c'x < 0; none for c in K*. */
static int direct(const PfConeShape *c, const double *cost, bool exists)
{
    double x[MAXD];
    const PfGeometryWork w = take(pf_geometry_direction_work(c));
    const bool found = pf_geometry_direction(c, cost, x, w);
    give(w);
    CHECK(found == exists);
    if (!found) return 0;
    CHECK(distance(c, x, false) <= 1e-15 * norm(x, c->dim));
    double dot = 0.0;
    for (int32_t k = 0; k < c->dim; ++k) dot += cost[k] * x[k];
    CHECK(dot < 0.0);
    return 0;
}

static int directions(void)
{
    const PfConeShape soc = cone_of(SPRUCE_SOC, 3), rs = cone_of(SPRUCE_RSOC, 3);
    const PfConeShape p2 = psd_of(2), ex = cone_of(SPRUCE_EXP, 3), pw = pow_of(0.5);
    const PfConeShape nn = cone_of(SPRUCE_NONNEGATIVE, 3);
    const double s1[] = {1, 2, 0}, s2[] = {-1, 0, 0}, s3[] = {3, 1, 1},
                 s4[] = {0, 0, 1};
    CHECK(direct(&soc, s1, true) == 0 && direct(&soc, s2, true) == 0);
    CHECK(direct(&soc, s3, false) == 0 && direct(&soc, s4, true) == 0);
    const double r1[] = {1, 1, 2}, r2[] = {0, 1, 1}, r3[] = {0, 0, 1},
                 r4[] = {1, 0, 1};
    const double r5[] = {2, 2, 1}, r6[] = {1, -1, 0};
    CHECK(direct(&rs, r1, true) == 0 && direct(&rs, r2, true) == 0);
    CHECK(direct(&rs, r3, true) == 0 && direct(&rs, r4, true) == 0);
    CHECK(direct(&rs, r5, false) == 0 && direct(&rs, r6, true) == 0);
    const double q1[] = {1, 2 * SQRT2, 1}, q2[] = {-1, 0, 1}, q3[] = {2, SQRT2, 2};
    CHECK(direct(&p2, q1, true) == 0 && direct(&p2, q2, true) == 0);
    CHECK(direct(&p2, q3, false) == 0);
    const double e1[] = {1, 0, 0}, e2[] = {0, 0, -1}, e3[] = {0, -1, 1};
    const double e4[] = {0, -1, 0}, e5[] = {-1, 0, 0}, e6[] = {-1, 5, 0};
    const double e7[] = {-1, 0, 0.1}, e8[] = {-1, 0, 1}, e9[] = {0, 1, 1};
    CHECK(direct(&ex, e1, true) == 0 && direct(&ex, e2, true) == 0);
    CHECK(direct(&ex, e3, true) == 0 && direct(&ex, e4, true) == 0);
    CHECK(direct(&ex, e5, true) == 0 && direct(&ex, e6, true) == 0);
    CHECK(direct(&ex, e7, true) == 0 && direct(&ex, e8, false) == 0);
    CHECK(direct(&ex, e9, false) == 0);
    const double w1[] = {-1, 1, 0}, w2[] = {1, 1, 3}, w3[] = {0, 1, 1};
    const double w4[] = {1, 0, 1}, w5[] = {0, 0, 1}, w6[] = {1, 1, 1};
    CHECK(direct(&pw, w1, true) == 0 && direct(&pw, w2, true) == 0);
    CHECK(direct(&pw, w3, true) == 0 && direct(&pw, w4, true) == 0);
    CHECK(direct(&pw, w5, true) == 0 && direct(&pw, w6, false) == 0);
    const double n1[] = {1, -1, 2}, n2[] = {1, 0, 2};
    CHECK(direct(&nn, n1, true) == 0 && direct(&nn, n2, false) == 0);
    /* Random costs: clearly outside K* gives a direction; whatever is returned is
     * checked. */
    for (int trial = 0; trial < 6000; ++trial)
    {
        const PfConeShape cones[] = {
            cone_of(SPRUCE_SOC, 2 + trial % 6), cone_of(SPRUCE_RSOC, 2 + trial % 6),
            psd_of(1 + trial % 6), ex, pow_of(between(0.02, 0.98))};
        const PfConeShape *c = &cones[trial % 5];
        double cost[MAXD], x[MAXD];
        const double scale = trial % 3 == 0 ? 1.0 : trial % 3 == 1 ? 1e100 : 1e-100;
        for (int32_t k = 0; k < c->dim; ++k) cost[k] = gauss() * scale;
        const PfGeometryWork w = take(pf_geometry_direction_work(c));
        const bool found = pf_geometry_direction(c, cost, x, w);
        give(w);
        const double gap = distance(c, cost, true) / norm(cost, c->dim);
        if (gap > 1e-6) CHECK(found);
        if (found) CHECK(direct(c, cost, true) == 0);
        if (gap == 0.0) CHECK(!found);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(slots, failures);
    RUN(unit_duals, failures);
    RUN(second_order, failures);
    RUN(rotated, failures);
    RUN(semidefinite, failures);
    RUN(exponential, failures);
    RUN(power, failures);
    RUN(supports, failures);
    RUN(faces, failures);
    RUN(repair_collapse, failures);
    RUN(repair_rsoc, failures);
    RUN(repair_psd, failures);
    RUN(repair_exp_pow, failures);
    RUN(envelope_soc, failures);
    RUN(envelope_rsoc, failures);
    RUN(envelope_psd, failures);
    RUN(envelope_exp, failures);
    RUN(envelope_pow, failures);
    RUN(directions, failures);
    return failures != 0;
}
