/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The geometry of the cones, without a workspace: membership in K*, supports, faces,
 * repairs, envelopes and directions.
 *
 * Every function is pure (and SP_HD, numerics.h): it reads its arguments, writes its
 * outputs and the scratch the caller passes, allocates nothing and keeps no state,
 * so that any thread may call it. Its iteration limits are the fixed values
 * geometry_* of options.def. The scratch a call needs is given by the *_work
 * functions; calls on small cones need none.
 *
 * Conventions are those of spruce.h: SOC (t, x), RSOC (u, v, x) with ||x||^2 <= 2uv,
 * PSD as the row-major lower svec with sqrt 2 off the diagonal (slot i(i+1)/2 + j
 * holds X_ij, i >= j), EXP (x, y, z) with y exp(x / y) <= z, POW (x, y, z) with
 * x^alpha y^(1 - alpha) >= |z|. A vector over a cone is a slice: its nonzero entries
 * by slot, distinct, in any order. */

#ifndef SP_CONE_GEOMETRY_H
#define SP_CONE_GEOMETRY_H

#include "core/numerics.h"
#include "spruce/spruce.h"

#include <stdbool.h>
#include <stdint.h>

/* A cone as the geometry needs it. dim is the number of coordinates; order is the
 * matrix order of a PSD cone (dim = order (order + 1) / 2); alpha that of a POW
 * cone. */
typedef struct
{
    SpruceConeType type;
    int32_t dim;
    int32_t order;
    double alpha;
} SpConeShape;

/* A vector over a cone's coordinates: n entries val[k] at slots slot[k], distinct
 * and in [0, dim), in any order; zero values are allowed and ignored. slot == NULL
 * makes it dense: n = dim and entry k at slot k. */
typedef struct
{
    int32_t n;
    const int32_t *slot;
    const double *val;
} SpSlice;

/* Scratch passed by the caller, sized by the *_work functions. */
typedef struct
{
    int32_t *ints;
    double *doubles;
} SpGeometryWork;

typedef struct
{
    int64_t ints, doubles;
} SpGeometrySize;

/* ---- PSD slots ---------------------------------------------------------- */

/* The factor of an off-diagonal entry in the svec: slot (i, j) holds sqrt2 X_ij. */
#define SP_SVEC_SQRT2 1.41421356237309504880

/* The slot of X_ij in the svec, for either order of i and j. */
SP_HD static inline int32_t sp_geometry_psd_slot(int32_t i, int32_t j)
{
    const int64_t hi = i >= j ? i : j, lo = i >= j ? j : i;
    return (int32_t) (hi * (hi + 1) / 2 + lo);
}

/* The matrix indices i >= j of a slot. */
SP_HD static inline void sp_geometry_psd_pair(int32_t slot, int32_t *i, int32_t *j)
{
    int64_t r = (int64_t) ((sqrt(8.0 * (double) slot + 1.0) - 1.0) * 0.5);
    while (r > 0 && r * (r + 1) / 2 > slot) --r;
    while ((r + 1) * (r + 2) / 2 <= slot) ++r;
    *i = (int32_t) r;
    *j = (int32_t) (slot - r * (r + 1) / 2);
}

/* Whether a slot is a diagonal X_rr: slot r (r + 3) / 2, where 8 slot + 9 is the
 * square (2 r + 3)^2, which the rounded square root finds exactly below 2^52. */
SP_HD static inline bool sp_geometry_psd_diagonal(int32_t slot)
{
    const int64_t n = 8 * (int64_t) slot + 9;
    const int64_t q = (int64_t) sqrt((double) n);
    return q * q == n;
}

/* ---- The probe ---------------------------------------------------------- */

/* The weight of a slot in a vector e interior to K: <sigma, e> > 0 for every
 * nonzero sigma in K*, which tells the side a slice can be supported on. A nonzero
 * slice whose entries all weigh zero lies in neither K* nor -K*: so
 * sp_geometry_support finds it, and so the support cache screens rows. */
SP_HD static inline double sp_geometry_probe(const SpConeShape *cone, int32_t slot)
{
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
            return 1.0;
        case SPRUCE_SOC:
            return slot == 0 ? 1.0 : 0.0;
        case SPRUCE_RSOC:
            return slot < 2 ? 1.0 : 0.0;
        case SPRUCE_PSD:
            return sp_geometry_psd_diagonal(slot) ? 1.0 : 0.0;
        case SPRUCE_EXP:
            return slot == 0 ? -1.0 : 1.0; /* (-1, 1, 1): exp(-1) < 1 */
        case SPRUCE_POW:
            return slot < 2 ? 1.0 : 0.0;
    }
    return 0.0;
}

/* ---- Certified membership in K* ----------------------------------------- */

/* Whether sign * s lies in the dual cone, certified: accepted only when rounding
 * cannot have produced it. BOUNDARY is a member on the boundary of K*, which only
 * exact comparisons decide (signs, an SOC slice with one tail entry, a PSD slice
 * that is zero on the indices whose diagonal is zero); INTERIOR is certified in the
 * interior, by strict signs or by a margin beyond the rounding of its test. Boundary
 * slices that couple coordinates through rounded arithmetic are never accepted. A
 * PSD slice is tested on the matrix indices it touches; it is interior only when it
 * touches every index. */
typedef enum
{
    SP_DUAL_UNCERTIFIED = 0,
    SP_DUAL_BOUNDARY,
    SP_DUAL_INTERIOR
} SpDual;

SP_HD SpDual sp_geometry_dual(const SpConeShape *cone, SpSlice s, double sign,
                              SpGeometryWork work);

/* Whether the unit vector e_slot lies in K*, as sp_geometry_dual certifies it, in
 * closed form: K* holds the unit vectors of the orthant, of t of an SOC, of u and v
 * of an RSOC, of the diagonal of a PSD cone (a unit off-diagonal entry lies in rows
 * whose diagonal is zero), of v and w of EXP's dual (u = 0, v, w >= 0) and of u and
 * v of POW's, and no other. A row of G asks it of its slot (sp_support_unit), so
 * that it costs no slice and no scratch. */
SP_HD static inline bool sp_geometry_unit_dual(const SpConeShape *cone, int32_t slot)
{
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
            return true;
        case SPRUCE_SOC:
            return slot == 0;
        case SPRUCE_RSOC:
        case SPRUCE_POW:
            return slot < 2;
        case SPRUCE_PSD:
            return sp_geometry_psd_diagonal(slot);
        case SPRUCE_EXP:
            return slot != 0;
    }
    return false;
}

/* Scratch for sp_geometry_dual, sp_geometry_support and sp_geometry_face on a
 * slice of n entries (n = dim for a dense one): none but for PSD. */
SP_HD SpGeometrySize sp_geometry_slice_work(const SpConeShape *cone, int32_t n);

/* The supports of a slice: BELOW when s is in K*, so that s'x >= 0 on K;
 * ABOVE when -s is; INTERIOR when the side it is supported on is interior. A zero
 * slice is supported both ways. */
enum
{
    SP_SUPPORT_BELOW = 1,
    SP_SUPPORT_ABOVE = 2,
    SP_SUPPORT_INTERIOR = 4
};

SP_HD unsigned sp_geometry_support(const SpConeShape *cone, SpSlice s,
                                   SpGeometryWork work);

/* ---- Faces -------------------------------------------------------------- */

/* The face K ∩ σ^⊥ a certified σ = sign * s exposes, when it is a coordinate face.
 * Other boundary vectors of K* expose faces that are not coordinate subspaces, and
 * a zero or uncertified σ exposes nothing: SP_FACE_NONE. */
typedef enum
{
    SP_FACE_NONE = 0,
    SP_FACE_COLLAPSE, /* σ interior: every coordinate is zero */
    SP_FACE_RSOC_U,   /* σ = c e_u: u and x zero, v >= 0 */
    SP_FACE_RSOC_V,   /* σ = c e_v: v and x zero, u >= 0 */
    SP_FACE_PSD,      /* smat σ zero outside I x I, positive definite on I proper:
                         X_ij zero for i or j in I, PSD on the rest */
    SP_FACE_EXP_Y,    /* σ = c e_y: y zero, x <= 0, z >= 0 */
    SP_FACE_EXP_YZ,   /* σ = (0, a, c), a >= 0, c > 0: y and z zero, x <= 0 */
    SP_FACE_POW_X,    /* σ = c e_x: x and z zero, y >= 0 */
    SP_FACE_POW_Y     /* σ = c e_y: y and z zero, x >= 0 */
} SpFaceKind;

typedef struct
{
    SpFaceKind kind;
    int32_t n_index; /* SP_FACE_PSD: |I|, written increasing to `index` */
} SpFace;

/* Classifies sign * s. For PSD, `index` receives I (capacity min(order, n)); other
 * types leave it alone. */
SP_HD SpFace sp_geometry_face(const SpConeShape *cone, SpSlice s, double sign,
                              int32_t *index, SpGeometryWork work);

/* What becomes of a coordinate on a face: it stays in the reduced cone, it is zero,
 * or it leaves as an orthant coordinate with that sign. */
typedef enum
{
    SP_ROLE_KEPT = 0,
    SP_ROLE_ZERO,
    SP_ROLE_NONNEGATIVE,
    SP_ROLE_NONPOSITIVE
} SpRole;

SP_HD SpRole sp_geometry_role(const SpConeShape *cone, const SpFace *face,
                              const int32_t *index, int32_t slot);

/* The order of the PSD cone left by a face (0 when none is left); every other
 * face leaves no cone. */
SP_HD int32_t sp_geometry_reduced_order(const SpConeShape *cone, const SpFace *face);

/* ---- Repair ------------------------------------------------------------- */

/* The least lambda >= 0 with S + lambda σ in K*, σ = sign * s the slice that exposes
 * `face` (with `index` as sp_geometry_face wrote it) and S the cone multiplier,
 * dense over the cone. Existence is judged at tol times max |S_k|: a closed
 * form is used while its divisor exceeds that, and otherwise an obstruction within
 * it counts as zero. Returns false when no lambda exists, or none is finite.
 * Collapses, and EXP y = z = 0 with s_x < 0, return the least lambda for which S +
 * lambda σ is certified in K*, by search; proper faces the closed form, on the
 * boundary of K* up to rounding. */
SP_HD bool sp_geometry_repair(const SpConeShape *cone, const SpFace *face,
                              const int32_t *index, SpSlice s, double sign,
                              const double *S, double tol, double *lambda,
                              SpGeometryWork work);

SP_HD SpGeometrySize sp_geometry_repair_work(const SpConeShape *cone);

/* ---- Kernel faces ------------------------------------------------------- */

/* A PSD slice sign * s = w uu', w > 0, with |u_j| equal on S = supp u and |S| >= 2,
 * exposes the face {X in K : Xu = 0}, which is not a coordinate face: X = V Y V'
 * with V a basis of u^⊥, a PSD cone of order one less. Such a σ lies on the boundary
 * of K*, where sp_geometry_dual certifies nothing that couples coordinates; it is
 * recognized by its pattern instead. Its diagonal entries are one value d > 0 on S,
 * and it has an entry for every pair of S and no other; the entry of the pair (a, b)
 * is t_a t_b sqrt(2) d, its sign exactly that of a rank-one pattern and its
 * magnitude within kernel_sqrt2_ulps units in the last place of sqrt(2) d (the
 * rounding of sqrt 2), the one place where the slice is taken as the rank-one matrix
 * it stands for. On success `index` receives S, increasing, t (in `sign_of`) the
 * signs ±1 of u on it, t = +1 at the least index, *n_index |S| and *d the diagonal
 * value. `map` is scratch of cone->order entries. */
SP_HD bool sp_geometry_kernel(const SpConeShape *cone, SpSlice s, double sign,
                              int32_t *index, double *sign_of, int32_t *n_index,
                              double *d, int32_t *map);

/* Whether values X_ii = a > 0 and X_jj = b > 0 and the svec slot s of X_ij (sqrt 2
 * X_ij), each the side over the coefficient of a row of one entry, hold their 2 x 2
 * principal minor at zero: |s^2 / 2 - ab| <= 2 kernel_sqrt2_ulps DBL_EPSILON ab.
 * The row of X_ij carries the rounding of sqrt 2 in its coefficient, which its
 * square doubles, and the divisions and products of the test round a few times
 * more; a minor ab - c^2 = delta ab apart lets the rows differ by about sqrt(2
 * delta), so the test is exact to those roundings and no looser. Products below
 * DBL_MIN are refused. */
SP_HD bool sp_geometry_singular_minor(double a, double b, double s);

/* The ratio of a merged pair (restrict_kernel's merges): with X_ii = a, X_jj = b and
 * the svec slot s of X_ij as above, row j of X is sign(s) sqrt(b / a) times row i.
 * Its magnitude comes from the diagonals, which carry no sqrt 2; a child's ratio to
 * its root is its parent's times this one, in that order, wherever it is computed,
 * so that a rule and the primitive find the same doubles. */
SP_HD double sp_geometry_merge_ratio(double a, double b, double s);

/* Whether a pair (i, j) off a merge's forest, whose minor is singular
 * (sp_geometry_singular_minor of a, b, s), agrees with the ratios ri and rj of i and
 * j to their common root, so that its rows realize the proof term of u = rj e_i - ri
 * e_j as a pair of the tree does: its sign is that of ri rj, and |rj / ri| is
 * sqrt(b / a) within kernel_sqrt2_ulps units in the last place per pair on the paths
 * from the root to i and j, `path` of them, as each of the ratios multiplied along
 * them rounds a few times; and the weight 1 / (ri^2 + rj^2) is finite and positive,
 * with its products by ri^2 and rj^2. */
SP_HD bool sp_geometry_merge_consistent(double ri, double rj, double a, double b,
                                        double s, int32_t path);

/* A face {X in K : Xk = 0 for k in N} of a PSD cone of order n, X = V Y V' (the
 * faces of restrict_kernel). The matrix indices P leave; row p of X, p in P, is
 * sum_j t_pj X_j. over kept indices j, so that Y is X on the kept indices and V is
 * the identity on them and t_p' on row p. The kernel directions k_p = e_p -
 * sum_j t_pj e_j, p in P, span N = null(V'). The face's proof terms give L =
 * sum_e w_e u_e u_e', each u_e in N, together spanning it: LV = 0 and range L = N.
 * A term may also move S along C_e = u_e e_i' + e_i u_e', i = couple[e], at any
 * weight (its rows realize it at no cost, as they realize u_e u_e'): V'C_e V = 0,
 * so that the reduced multiplier stays. Row p of t: entries start[q] .. start[q +
 * 1] of `kept` and `t`, q the place of p in `leaving`, kept indices increasing; term
 * e: entries term_start[e] .. term_start[e + 1] of term_index and term_u, indices
 * increasing, weight w[e] > 0; couple NULL, or -1 for a term without C_e. */
typedef struct
{
    int32_t order;
    int32_t n_leaving;
    const int32_t *leaving; /* P, increasing */
    const int32_t *start;   /* [n_leaving + 1] */
    const int32_t *kept;
    const double *t;
    int32_t n_terms;
    const int32_t *term_start; /* [n_terms + 1] */
    const int32_t *term_index;
    const double *term_u;
    const double *w;
    const int32_t *couple; /* [n_terms], or NULL */
} SpKernelFace;

/* The repair of such a face: the least lambda >= 0 with S + Σ_e eta_e C_e + lambda
 * L >= -eps I on the principal submatrix of S (dense over the cone) on the m matrix
 * indices `rows`, increasing, which hold P; V, the k_p, u_e and C_e restricted to
 * them. In the basis [V, K] of R^m, K the columns k_p, L is zero but on its block
 * K'LK, and C_e on the blocks that couple V and K; with A = [V, K]'(S + eps I)[V,
 * K], the Schur complement on A11 = V'(S + eps I)V turns the condition into
 * lambda K'LK - N >= 0, N = A21 A11^-1 A12 - A22 (V'K = 0, so eps does not enter
 * A12). One dense Cholesky factorization of A11, of order m - |P|. K'LK is summed
 * term by term, each at the square of the support of K'u_e: the leaving indices
 * of u_e and the children of its kept ones. The weights eta (written to eta,
 * n_terms entries, when couple is given; 0 for a term without C_e) make the
 * coupling A12 least, in the norm of A11^-1 that a singular V'SV inflates, by one
 * Cholesky factorization of the normal equations of the terms with C_e alone: a
 * coupling outside the range of V'SV asks a lambda of the order of 1 / eps. C_e
 * moves A12 only along V'e_i (for merges, the root's column of V: one direction
 * per group), so that this removes it where V'SV has one zero eigenvalue; where
 * it has several, as at an optimum whose X has rank above one, a part of it no C_e
 * reaches is left, and lambda grows like 1 / eps. Then, for one leaving index,
 * lambda = max(0, N / K'LK), and otherwise the largest eigenvalue of R^-1 N R^-T, R
 * R' = K'LK, by the cyclic Jacobi method. For P = {p}, L = d uu' and no C_e that
 * is lambda d |u|^4 = max(0, g'(V'SV + eps V'V)^-1 g - u'Su - eps |u|^2), g = V'Su.
 * Returns false when A11 or K'LK is not positive definite, a t entry is a leaving
 * index, an index of P is not in `rows`, S is not finite on the rows, or lambda is
 * not finite; t entries and u_e entries at kept indices off the rows are left out.
 */
SP_HD bool sp_geometry_kernel_repair(const SpConeShape *cone,
                                     const SpKernelFace *face, int32_t m,
                                     const int32_t *rows, const double *S,
                                     double eps, double *lambda, double *eta,
                                     SpGeometryWork work);

SP_HD SpGeometrySize sp_geometry_kernel_repair_work(const SpKernelFace *face,
                                                    int32_t m);

/* ---- Envelope steps ----------------------------------------------------- */

/* One step of the cone envelopes: a bound on coordinate `slot` (an upper one when
 * `upper` is set) over the intervals [lo, hi] of the cone's coordinates (dense over
 * the cone, infinite ends allowed), with its certificate: d in K*, certified, with
 * d'x >= 0 on K, whose terms over the other coordinates' intervals give the bound.
 * The tangent is inflated by `slack`, a small share such as 1e-9, so that d is
 * certified, which loosens the bound by about that share. d is written sparse to
 * d_slot, d_val (capacity dim for SOC and RSOC, 3 otherwise). The bound is rounded
 * outward. Returns false when the cone gives no finite bound there. */
SP_HD bool sp_geometry_envelope(const SpConeShape *cone, const double *lo,
                                const double *hi, int32_t slot, bool upper,
                                double slack, int32_t *d_slot, double *d_val,
                                int32_t *d_n, double *bound);

/* ---- Directions --------------------------------------------------------- */

/* For a cost c (dense over the cone) certified outside K*: a direction x in K,
 * certified, with c'x < 0, certified. Returns false otherwise. */
SP_HD bool sp_geometry_direction(const SpConeShape *cone, const double *c, double *x,
                                 SpGeometryWork work);

SP_HD SpGeometrySize sp_geometry_direction_work(const SpConeShape *cone);

#endif
