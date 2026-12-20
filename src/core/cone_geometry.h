/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The geometry of the cones, without a workspace (design §6.8, §7, §8, §10, §11).
 *
 * Every function is PF_HD and pure: it reads its arguments, writes its outputs and
 * the scratch the caller passes, allocates nothing and keeps no state, so that
 * threads (M4) and the device (M5) call it as the host does. The scratch a call
 * needs is given by the *_work functions; calls on small cones need none.
 *
 * Conventions are those of spruce.h: SOC (t, x), RSOC (u, v, x) with
 * ||x||^2 <= 2uv, PSD as the row-major lower svec with sqrt 2 off the diagonal
 * (slot i(i+1)/2 + j holds X_ij, i >= j), EXP (x, y, z) with y exp(x / y) <= z,
 * POW (x, y, z) with x^alpha y^(1 - alpha) >= |z|. A vector over a cone is a slice:
 * its nonzero entries by slot, distinct, in any order. */

#ifndef PF_CONE_GEOMETRY_H
#define PF_CONE_GEOMETRY_H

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
} PfConeShape;

/* A vector over a cone's coordinates: n entries val[k] at slots slot[k], distinct
 * and in [0, dim), in any order; zero values are allowed and ignored. slot == NULL
 * makes it dense: n = dim and entry k at slot k. */
typedef struct
{
    int32_t n;
    const int32_t *slot;
    const double *val;
} PfSlice;

/* Scratch passed by the caller, sized by the *_work functions. */
typedef struct
{
    int32_t *ints;
    double *doubles;
} PfGeometryWork;

typedef struct
{
    int64_t ints, doubles;
} PfGeometrySize;

/* ---- PSD slots ---------------------------------------------------------------- */

/* The slot of X_ij in the svec, for either order of i and j. */
PF_HD static inline int32_t pf_geometry_psd_slot(int32_t i, int32_t j)
{
    const int64_t hi = i >= j ? i : j, lo = i >= j ? j : i;
    return (int32_t) (hi * (hi + 1) / 2 + lo);
}

/* The matrix indices i >= j of a slot. */
PF_HD static inline void pf_geometry_psd_pair(int32_t slot, int32_t *i, int32_t *j)
{
    int64_t r = (int64_t) ((sqrt(8.0 * (double) slot + 1.0) - 1.0) * 0.5);
    while (r > 0 && r * (r + 1) / 2 > slot) --r;
    while ((r + 1) * (r + 2) / 2 <= slot) ++r;
    *i = (int32_t) r;
    *j = (int32_t) (slot - r * (r + 1) / 2);
}

/* Whether a slot is a diagonal X_rr: slot r (r + 3) / 2, where 8 slot + 9 is the
 * square (2 r + 3)^2, which the rounded square root finds exactly below 2^52. */
PF_HD static inline bool pf_geometry_psd_diagonal(int32_t slot)
{
    const int64_t n = 8 * (int64_t) slot + 9;
    const int64_t q = (int64_t) sqrt((double) n);
    return q * q == n;
}

/* ---- The probe ---------------------------------------------------------------- */

/* The weight of a slot in a vector e interior to K: <sigma, e> > 0 for every
 * nonzero sigma in K*, which tells the side a slice can be supported on. A nonzero
 * slice whose entries all weigh zero lies in neither K* nor -K*: so
 * pf_geometry_support finds it, and so the support cache screens rows (design
 * §6.8). */
PF_HD static inline double pf_geometry_probe(const PfConeShape *cone, int32_t slot)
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
            return pf_geometry_psd_diagonal(slot) ? 1.0 : 0.0;
        case SPRUCE_EXP:
            return slot == 0 ? -1.0 : 1.0; /* (-1, 1, 1): exp(-1) < 1 */
        case SPRUCE_POW:
            return slot < 2 ? 1.0 : 0.0;
    }
    return 0.0;
}

/* ---- Certified membership in K* (§11) --------------------------------------- */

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
    PF_DUAL_UNCERTIFIED = 0,
    PF_DUAL_BOUNDARY,
    PF_DUAL_INTERIOR
} PfDual;

PF_HD PfDual pf_geometry_dual(const PfConeShape *cone, PfSlice s, double sign,
                              PfGeometryWork work);

/* Whether the unit vector e_slot lies in K*, as pf_geometry_dual certifies it, in
 * closed form: K* holds the unit vectors of the orthant, of t of an SOC, of u and v
 * of an RSOC, of the diagonal of a PSD cone (a unit off-diagonal entry lies in rows
 * whose diagonal is zero), of v and w of EXP's dual (u = 0, v, w >= 0) and of u and
 * v of POW's, and no other. A row of G asks it of its slot (pf_support_unit), so
 * that it costs no slice and no scratch. */
PF_HD static inline bool pf_geometry_unit_dual(const PfConeShape *cone, int32_t slot)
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
            return pf_geometry_psd_diagonal(slot);
        case SPRUCE_EXP:
            return slot != 0;
    }
    return false;
}

/* Scratch for pf_geometry_dual, pf_geometry_support and pf_geometry_face on a
 * slice of n entries (n = dim for a dense one): none but for PSD. */
PF_HD PfGeometrySize pf_geometry_slice_work(const PfConeShape *cone, int32_t n);

/* The supports of a slice (§6.8): BELOW when s is in K*, so that s'x >= 0 on K;
 * ABOVE when -s is; INTERIOR when the side it is supported on is interior. A zero
 * slice is supported both ways. */
enum
{
    PF_SUPPORT_BELOW = 1,
    PF_SUPPORT_ABOVE = 2,
    PF_SUPPORT_INTERIOR = 4
};

PF_HD unsigned pf_geometry_support(const PfConeShape *cone, PfSlice s,
                                   PfGeometryWork work);

/* ---- Faces (§7) ------------------------------------------------------------ */

/* The face K ∩ σ^⊥ a certified σ = sign * s exposes, when it is a coordinate face.
 * Other boundary vectors of K* expose faces that are not coordinate subspaces, and
 * a zero or uncertified σ exposes nothing: PF_FACE_NONE. */
typedef enum
{
    PF_FACE_NONE = 0,
    PF_FACE_COLLAPSE, /* σ interior: every coordinate is zero */
    PF_FACE_RSOC_U,   /* σ = c e_u: u and x zero, v >= 0 */
    PF_FACE_RSOC_V,   /* σ = c e_v: v and x zero, u >= 0 */
    PF_FACE_PSD,      /* smat σ zero outside I x I, positive definite on I proper:
                         X_ij zero for i or j in I, PSD on the rest */
    PF_FACE_EXP_Y,    /* σ = c e_y: y zero, x <= 0, z >= 0 */
    PF_FACE_EXP_YZ,   /* σ = (0, a, c), a >= 0, c > 0: y and z zero, x <= 0 */
    PF_FACE_POW_X,    /* σ = c e_x: x and z zero, y >= 0 */
    PF_FACE_POW_Y     /* σ = c e_y: y and z zero, x >= 0 */
} PfFaceKind;

typedef struct
{
    PfFaceKind kind;
    int32_t n_index; /* PF_FACE_PSD: |I|, written increasing to `index` */
} PfFace;

/* Classifies sign * s. For PSD, `index` receives I (capacity min(order, n)); other
 * types leave it alone. */
PF_HD PfFace pf_geometry_face(const PfConeShape *cone, PfSlice s, double sign,
                              int32_t *index, PfGeometryWork work);

/* What becomes of a coordinate on a face: it stays in the reduced cone, it is zero,
 * or it leaves as an orthant coordinate with that sign. */
typedef enum
{
    PF_ROLE_KEPT = 0,
    PF_ROLE_ZERO,
    PF_ROLE_NONNEGATIVE,
    PF_ROLE_NONPOSITIVE
} PfRole;

PF_HD PfRole pf_geometry_role(const PfConeShape *cone, const PfFace *face,
                              const int32_t *index, int32_t slot);

/* The order of the PSD cone left by a face (0 when none is left); every other
 * face leaves no cone. */
PF_HD int32_t pf_geometry_reduced_order(const PfConeShape *cone, const PfFace *face);

/* ---- Repair (§10) ------------------------------------------------------------ */

/* The least lambda >= 0 with S + lambda σ in K*, σ = sign * s the slice that exposes
 * `face` (with `index` as pf_geometry_face wrote it) and S the cone multiplier,
 * dense over the cone. Existence is judged at tol times max |S_k| (§10): a closed
 * form is used while its divisor exceeds that, and otherwise an obstruction within
 * it counts as zero. Returns false when no lambda exists, or none is finite.
 * Collapses, and EXP y = z = 0 with s_x < 0, return the least lambda for which S +
 * lambda σ is certified in K*, by search; proper faces the closed form, on the
 * boundary of K* up to rounding. */
PF_HD bool pf_geometry_repair(const PfConeShape *cone, const PfFace *face,
                              const int32_t *index, PfSlice s, double sign,
                              const double *S, double tol, double *lambda,
                              PfGeometryWork work);

PF_HD PfGeometrySize pf_geometry_repair_work(const PfConeShape *cone);

/* ---- Envelope steps (§8) ------------------------------------------------------ */

/* One step of the cone envelopes: a bound on coordinate `slot` (an upper one when
 * `upper` is set) over the intervals [lo, hi] of the cone's coordinates (dense over
 * the cone, infinite ends allowed), with its certificate: d in K*, certified, with
 * d'x >= 0 on K, whose terms over the other coordinates' intervals give the bound.
 * The tangent is inflated by `slack` (cone_slack, 1e-9) so that d is certified,
 * which loosens the bound by about that share. d is written sparse to d_slot,
 * d_val (capacity dim for SOC and RSOC, 3 otherwise). The bound is rounded
 * outward. Returns false when the cone gives no finite bound there. */
PF_HD bool pf_geometry_envelope(const PfConeShape *cone, const double *lo,
                                const double *hi, int32_t slot, bool upper,
                                double slack, int32_t *d_slot, double *d_val,
                                int32_t *d_n, double *bound);

/* ---- Directions -------------------------------------------------------------- */

/* For a cost c (dense over the cone) certified outside K*: a direction x in K,
 * certified, with c'x < 0, certified. Returns false otherwise. */
PF_HD bool pf_geometry_direction(const PfConeShape *cone, const double *c, double *x,
                                 PfGeometryWork work);

PF_HD PfGeometrySize pf_geometry_direction_work(const PfConeShape *cone);

#endif
