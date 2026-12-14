/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* restrict_cone(k, F, proof): reduces cone k to the face or section F that the proof
 * establishes exactly on the stored data (design §7). Its zero coordinates leave the
 * problem, its orthant coordinates leave the cone (box columns, or rows of A for
 * affine ones), and the rest is the reduced cone, which keeps the index k.
 *
 * The forms (PfRestrictForm), each read exactly (pf_exact_zero):
 *
 *   ORTHANT     affine cone k is an orthant (pf_cone_orthant): each row of G
 *               becomes the row g_r'x >= -h_r of A. The build applies it to every
 *               affine orthant cone (pf_restrict_orthants).
 *   EXPOSED     side s of row i of A is exactly 0, each column of the row outside
 *               the direct cones has the bound its term takes at the row's extreme
 *               toward s exactly 0 (pf_forcing_box), each slice of the row is
 *               supported toward s, and its slice on direct cone k, negated for a
 *               lower side, is a σ in K* that exposes a coordinate face (§7's
 *               table, pf_geometry_face). Meeting the side puts each slice at zero,
 *               so x_k lies in K ∩ σ^⊥. Several rows, each with its side and each
 *               proved so, expose the intersection of their faces, the coordinates
 *               zero on any of them zero (each face is K ∩ {x_Z = 0}); σ is the sum
 *               of their slices, whose face must be that one, so that a collapse
 *               proved row by row repairs as one.
 *   STRUCTURAL  coordinates of affine cone k identically zero (no row of G, or one
 *               without entries and with h exactly 0), named by their slots:
 *               σ = Σ e_r, in K*, exposes the face.
 *   SECTION     SOC or RSOC tail coordinates, or POW z, are zero: held by a row of
 *               one entry with sides exactly 0 (direct), or identically zero
 *               coordinates named by their slots (affine). K ∩ {x_s = 0} is the
 *               cone without them; POW leaves x, y >= 0.
 *   EMPTY       coordinates of direct cone k in no row, Q, R or G, of cost exactly
 *               0, forming SOC or RSOC tail coordinates, PSD indices with their
 *               rows and columns, or POW z, project out; or every coordinate is
 *               empty and the cost is certified in K*, and the cone goes at 0.
 *
 * Each form gives every coordinate a role (pf_geometry_role, PfRole): kept, zero,
 * or an orthant coordinate with a sign; what is left of an orthant shape leaves as
 * orthant coordinates too (pf_settle_roles). A direct cone has a role per slot; an
 * affine cone one per entry of its index map (design §6.7), a PSD index standing for
 * its row and column: zero, kept, or the one index left, whose diagonal is an
 * orthant coordinate. Forward: a direct coordinate that is zero leaves the problem
 * as a column at value 0 (its entries leave their rows, nothing folds), with the row
 * of one entry that held it for a SECTION; a signed one leaves the cone and takes
 * the bound 0 on its side. A row of G that is zero is removed when identically zero
 * and otherwise moves to A as g_r'x = -h_r; a signed one moves as the inequality; a
 * signed coordinate without a row of G moves as the row 0 >= 0 (or <= 0), and a zero
 * one leaves nothing. The kept coordinates form the reduced cone, in slot order (a
 * PSD principal submatrix keeps its indices in increasing order).
 *
 * Record, the cone as it was, then what the form adds:
 *
 *   (k, alpha) (form, 0) (type, affine) (order, 0) (dim, 0)
 *   direct:  (x, mark)...  its dim columns in slot order, each marked 1 when it is
 *                          in Z of an EXPOSED face and 0 otherwise
 *   affine:  (base, base_coord) (e, mark)...  its base and index map, each entry
 *                          marked 1 when it is in Z of a STRUCTURAL face (a PSD
 * index with its row and column) the face list reads the faces from this part alone
 *                  (recover/faces.h)
 *   (M, 0) (m, 0)  the coordinates that moved to A, which became rows m, m + 1, ...
 *   (r, 0)...      each, in the order of their rows of A
 *   ORTHANT ends here. The other forms go on:
 *   (R, 0) (r, 0)...             coordinates whose rows of G were removed,
 *                                identically zero (one without a row of G leaves
 *                                nothing: its ẑ is 0)
 *   (P, face)                    EXPOSED: its P proof rows (0 otherwise); the face
 *   (row, side) (snapshot, 0)... EXPOSED: each proof row of A, with its side and
 *                                its snapshot
 *   (n, sign) (slot, value)...   σ = sign * slice, n entries (EXPOSED, STRUCTURAL):
 *                                the row's slice, or the sum of the signed slices
 *   (n, 0) (i, 0)...             the face's index set I (PSD)
 *   (n, 0) (r, 0)...             STRUCTURAL: the coordinates of σ
 *   (Z, 0) Z columns             the direct coordinates that left at 0
 *                                (pf_record_zero_column)
 *
 * Inverses. PRIMAL and RAY: zero coordinates 0, so that the point lies in K;
 * signed ones keep their values; rows of G keep x as it is. DUAL (FARKAS the same
 * without the gradient): each moved row of G takes the multiplier of its row of A,
 * ẑ_r = y_i; a removed row ẑ_r = 0; each zero column its normal from its
 * stationarity at the record's stage, or, for a SECTION, its row of one entry takes
 * its gradient so that its cone multiplier is 0. The cone's multiplier S = -z_K
 * (-ẑ_K) then lies in the dual of the face, not always in K*: the repair (design
 * §10) adds the least λ >= 0 with S + λσ in K* to the proof's multiplier, y_i of
 * each exposing row (its other columns absorbing -λ a_il through its snapshot) or
 * ẑ_r of the coordinates of σ, which no stationarity reads (they are empty). The
 * side and bounds of the proof are exactly 0, so λ changes neither objective nor
 * complementarity. A collapse (σ interior) always has one; a proper face only where
 * the geometry finds one at the caller's tolerance, and otherwise the recovery
 * fails (PfRecoverState.failed). With face_normals a proper face skips the repair
 * and returns the normal of the face. */

#include "coordinates.h"

#include <stdlib.h>
#include <string.h>

#define RESTRICT_HEADER 5

/* ---- What a form proves ------------------------------------------------ */

typedef struct
{
    PfConeShape shape;
    bool affine;
    int32_t roles;   /* slots of a direct cone, entries of an affine one's map */
    uint8_t *role;   /* per slot or entry: PfRole */
    int32_t *single; /* per slot: SECTION of a direct cone, its row; else -1 */
    int32_t order;   /* of the PSD cone left */
    int32_t kept;
    /* EXPOSED and STRUCTURAL: σ = sign * (sigma_slot, sigma_val), its face and,
     * for PSD, the index set I */
    int32_t n_sigma;
    int32_t *sigma_slot;
    double *sigma_val, sign;
    PfFace face;
    int32_t *index;
    /* EXPOSED: the proof rows and their sides */
    int32_t n_proof;
    int32_t *proof_row;
    PfSide *proof_side;
} Restriction;

static void release(Restriction *r)
{
    free(r->role);
    free(r->single);
    free(r->sigma_slot);
    free(r->sigma_val);
    free(r->index);
    free(r->proof_row);
    free(r->proof_side);
}

/* The arrays of a restriction of cone k: per slot of a direct cone, per entry of an
 * affine one; σ over the slots of a direct cone, over the proof's `proved` slots of
 * an affine one. */
static PfStatus prepare(const PfWorkspace *ws, int32_t k, int32_t proved,
                        Restriction *r)
{
    memset(r, 0, sizeof(*r));
    r->shape = pf_cone_shape(ws, k);
    r->affine = ws->cones.cone[k].affine;
    r->roles = r->affine ? pf_cone_indices(&ws->cones.cone[k]) : r->shape.dim;
    const int32_t roles = r->roles > 0 ? r->roles : 1;
    const int32_t sigma = r->affine ? (proved > 0 ? proved : 1) : roles;
    const size_t order = (size_t) r->shape.order + 1;
    r->role = calloc((size_t) roles, sizeof(uint8_t));
    r->single = r->affine ? NULL : malloc((size_t) roles * sizeof(int32_t));
    r->sigma_slot = malloc((size_t) sigma * sizeof(int32_t));
    r->sigma_val = malloc((size_t) sigma * sizeof(double));
    r->index = malloc(order * sizeof(int32_t));
    if (!r->role || (!r->affine && !r->single) || !r->sigma_slot || !r->sigma_val ||
        !r->index)
        return PF_NO_MEMORY;
    for (int32_t s = 0; !r->affine && s < r->roles; ++s) r->single[s] = -1;
    r->sign = 1.0;
    return PF_OK;
}

/* The roles of the face σ exposes, settled; false when it exposes none. */
static bool face_roles(Restriction *r, PfGeometryWork work)
{
    const PfSlice sigma = {r->n_sigma, r->sigma_slot, r->sigma_val};
    r->face = pf_geometry_face(&r->shape, sigma, r->sign, r->index, work);
    if (r->face.kind == PF_FACE_NONE) return false;
    for (int32_t s = 0; s < r->shape.dim; ++s)
        r->role[s] = (uint8_t) pf_geometry_role(&r->shape, &r->face, r->index, s);
    r->kept = pf_settle_roles(&r->shape, r->role, &r->order);
    return true;
}

/* Row `row` of an EXPOSED proof and its side: `row` and `side` alone when count is
 * 0, else entry t of the list (pf_exposed_entry). */
static void exposed_row(const PfConeProof *proof, int32_t t, int32_t *row,
                        PfSide *side)
{
    if (proof->count == 0)
    {
        *row = proof->row;
        *side = proof->side;
        return;
    }
    const int32_t e = proof->rows[t];
    *row = e >= 0 ? e : -1 - e;
    *side = e >= 0 ? PF_UPPER : PF_LOWER;
}

/* Row i forcing toward `side`: its box columns at bounds exactly 0, every slice
 * supported toward the side; *at receives its slice on cone k. */
static PfStatus forcing(const PfWorkspace *ws, int32_t k, int32_t i, PfSide side,
                        PfRowSlices *slices, int32_t *at)
{
    *at = -1;
    if (i < 0 || i >= ws->m || !pf_forcing_box(ws, i, side)) return PF_REJECTED;
    PfStatus status = pf_row_slices(ws, i, slices);
    const double sign = side == PF_UPPER ? 1.0 : -1.0;
    for (int32_t t = 0; status == PF_OK && t < slices->count; ++t)
    {
        const PfConeShape shape = pf_cone_shape(ws, slices->cone[t]);
        const PfSlice slice = pf_row_slice(slices, t);
        const PfGeometryWork work = pf_row_slices_work(slices, &shape, slice.n);
        if (!work.ints)
            status = PF_NO_MEMORY;
        else if (pf_geometry_dual(&shape, slice, sign, work) == PF_DUAL_UNCERTIFIED)
            status = PF_REJECTED;
        else if (slices->cone[t] == k)
            *at = t;
    }
    return status == PF_OK && *at < 0 ? PF_REJECTED : status;
}

typedef struct
{
    int32_t slot, order;
    double val;
} Term;

static int by_slot(const void *a, const void *b)
{
    const Term *x = a, *y = b;
    if (x->slot != y->slot) return x->slot < y->slot ? -1 : 1;
    return (x->order > y->order) - (x->order < y->order);
}

/* Several proof rows: each forcing, each slice on k exposing a face; the face is
 * their intersection, whose zero coordinates are those zero on any (each face is K
 * ∩ {x_Z = 0}, and these faces imply no other zero). σ, the sum of the signed
 * slices, must expose exactly it: its face gives the roles and the repair's σ.
 * Rejected when it does not (its sum rounded) or when a row repeats. */
static PfStatus exposed_rows(const PfWorkspace *ws, int32_t k,
                             const PfConeProof *proof, Restriction *r)
{
    const int32_t dim = r->shape.dim, n = proof->count;
    uint8_t *zero = calloc((size_t) dim, sizeof(uint8_t));
    Term *terms = NULL;
    int64_t count = 0, capacity = 0;
    PfRowSlices slices = {0};
    PfStatus status = zero ? PF_OK : PF_NO_MEMORY;
    for (int32_t t = 0; status == PF_OK && t < n; ++t)
    {
        int32_t i, at;
        PfSide side;
        exposed_row(proof, t, &i, &side);
        for (int32_t u = 0; u < t; ++u)
            if (r->proof_row[u] == i) status = PF_REJECTED;
        if (status == PF_OK) status = forcing(ws, k, i, side, &slices, &at);
        if (status != PF_OK) break;
        r->proof_row[t] = i;
        r->proof_side[t] = side;
        const double sign = side == PF_UPPER ? 1.0 : -1.0;
        const PfSlice slice = pf_row_slice(&slices, at);
        const PfGeometryWork work = pf_row_slices_work(&slices, &r->shape, slice.n);
        if (!work.ints || pf_grow((void **) &terms, &capacity, count + slice.n,
                                  sizeof(Term)) != PF_OK)
        {
            status = PF_NO_MEMORY;
            break;
        }
        const PfFace face = pf_geometry_face(&r->shape, slice, sign, r->index, work);
        if (face.kind == PF_FACE_NONE)
        {
            status = PF_REJECTED;
            break;
        }
        for (int32_t s = 0; s < dim; ++s)
            if (pf_geometry_role(&r->shape, &face, r->index, s) == PF_ROLE_ZERO)
                zero[s] = 1;
        for (int32_t e = 0; e < slice.n; ++e, ++count)
            terms[count] =
                (Term){slice.slot[e], (int32_t) count, sign * slice.val[e]};
    }
    if (status == PF_OK)
    {
        /* σ: the terms by slot, summed in the order of the rows */
        if (count > 1) qsort(terms, (size_t) count, sizeof(Term), by_slot);
        r->n_sigma = 0;
        for (int64_t e = 0; e < count;)
        {
            double sum = 0.0;
            const int32_t slot = terms[e].slot;
            for (; e < count && terms[e].slot == slot; ++e) sum += terms[e].val;
            if (sum == 0.0) continue;
            r->sigma_slot[r->n_sigma] = slot;
            r->sigma_val[r->n_sigma++] = sum;
        }
        r->sign = 1.0;
        PfRowSlices scratch = {0};
        const PfGeometryWork work =
            pf_row_slices_work(&scratch, &r->shape, r->n_sigma);
        if (!work.ints)
            status = PF_NO_MEMORY;
        else if (!face_roles(r, work))
            status = PF_REJECTED;
        for (int32_t s = 0; status == PF_OK && s < dim; ++s)
            if ((r->role[s] == PF_ROLE_ZERO) != (zero[s] != 0)) status = PF_REJECTED;
        pf_row_slices_free(&scratch);
    }
    pf_row_slices_free(&slices);
    free(zero);
    free(terms);
    return status;
}

/* EXPOSED: one proof row, its slice on cone k the σ; or several (exposed_rows). */
static PfStatus exposed(const PfWorkspace *ws, int32_t k, const PfConeProof *proof,
                        Restriction *r)
{
    if (ws->cones.cone[k].affine || proof->count < 0) return PF_REJECTED;
    r->n_proof = proof->count > 0 ? proof->count : 1;
    r->proof_row = malloc((size_t) r->n_proof * sizeof(int32_t));
    r->proof_side = malloc((size_t) r->n_proof * sizeof(PfSide));
    if (!r->proof_row || !r->proof_side) return PF_NO_MEMORY;
    if (proof->count > 1) return exposed_rows(ws, k, proof, r);
    int32_t at;
    exposed_row(proof, 0, &r->proof_row[0], &r->proof_side[0]);
    PfRowSlices slices = {0};
    PfStatus status =
        forcing(ws, k, r->proof_row[0], r->proof_side[0], &slices, &at);
    if (status == PF_OK)
    {
        const PfSlice slice = pf_row_slice(&slices, at);
        const PfGeometryWork work = pf_row_slices_work(&slices, &r->shape, slice.n);
        r->n_sigma = slice.n;
        memcpy(r->sigma_slot, slice.slot, (size_t) slice.n * sizeof(int32_t));
        memcpy(r->sigma_val, slice.val, (size_t) slice.n * sizeof(double));
        r->sign = r->proof_side[0] == PF_UPPER ? 1.0 : -1.0;
        if (!work.ints)
            status = PF_NO_MEMORY;
        else if (!face_roles(r, work))
            status = PF_REJECTED;
    }
    pf_row_slices_free(&slices);
    return status;
}

PfFaceKind pf_exposed_face(const PfWorkspace *ws, int32_t k,
                           const PfConeProof *proof)
{
    if (k < 0 || k >= ws->cones.count || !ws->cones.cone[k].live ||
        proof->form != PF_RESTRICT_EXPOSED)
        return PF_FACE_NONE;
    Restriction r;
    PfStatus status = prepare(ws, k, 0, &r);
    if (status == PF_OK) status = exposed(ws, k, proof, &r);
    const PfFaceKind kind = status == PF_OK ? r.face.kind : PF_FACE_NONE;
    release(&r);
    return kind;
}

/* The rows of a proof's list: `rows[count]`, or `row` alone. */
static int32_t proof_rows(const PfConeProof *proof, const int32_t **rows)
{
    *rows = proof->count > 0 ? proof->rows : &proof->row;
    return proof->count > 0 ? proof->count : 1;
}

static int compare_ints(const void *a, const void *b)
{
    const int32_t x = *(const int32_t *) a, y = *(const int32_t *) b;
    return (x > y) - (x < y);
}

/* The proof's slots of affine cone k, distinct, each an identically zero coordinate
 * (without a row of G, or with one that has no entry and h exactly 0), into σ in
 * increasing order, each with the value 1; false otherwise. */
static bool zero_slots(const PfWorkspace *ws, int32_t k, const PfConeProof *proof,
                       Restriction *r)
{
    const int32_t *slots;
    const int32_t count = proof_rows(proof, &slots);
    for (int32_t t = 0; t < count; ++t)
    {
        const int32_t s = slots[t];
        if (s < 0 || s >= r->shape.dim) return false;
        const int32_t g = pf_cone_row_at(&ws->cones, k, s, NULL);
        if (g >= 0 && !pf_affine_zero(ws, g)) return false;
        r->sigma_slot[t] = s;
        r->sigma_val[t] = 1.0;
    }
    if (count > 1)
        qsort(r->sigma_slot, (size_t) count, sizeof(int32_t), compare_ints);
    for (int32_t t = 1; t < count; ++t)
        if (r->sigma_slot[t] == r->sigma_slot[t - 1]) return false;
    r->n_sigma = count;
    return true;
}

/* The roles of an affine cone on the face σ exposes, per entry of its map: for PSD
 * an index of I is zero, and the one index left, if one is, an orthant coordinate
 * (pf_geometry_role, which the slots of an index pair follow); another type's
 * slots as the geometry gives them, settled. */
static void affine_roles(Restriction *r)
{
    if (r->shape.type != PREFOS_PSD)
    {
        for (int32_t s = 0; s < r->shape.dim; ++s)
            r->role[s] =
                (uint8_t) pf_geometry_role(&r->shape, &r->face, r->index, s);
        r->kept = pf_settle_roles(&r->shape, r->role, &r->order);
        return;
    }
    const bool collapse = r->face.kind != PF_FACE_PSD;
    const int32_t left = collapse ? 0 : r->shape.order - r->face.n_index;
    for (int32_t i = 0; i < r->shape.order; ++i)
        r->role[i] = collapse    ? PF_ROLE_ZERO
                     : left == 1 ? PF_ROLE_NONNEGATIVE
                                 : PF_ROLE_KEPT;
    for (int32_t t = 0; !collapse && t < r->face.n_index; ++t)
        r->role[r->index[t]] = PF_ROLE_ZERO;
    r->order = left > 1 ? left : 0;
    r->kept = (int32_t) ((int64_t) r->order * (r->order + 1) / 2);
}

/* STRUCTURAL: σ = Σ e_r over the proof's coordinates. */
static PfStatus structural(const PfWorkspace *ws, int32_t k,
                           const PfConeProof *proof, Restriction *r)
{
    if (!r->affine || !zero_slots(ws, k, proof, r)) return PF_REJECTED;
    PfRowSlices scratch = {0};
    const PfGeometryWork work = pf_row_slices_work(&scratch, &r->shape, r->n_sigma);
    const PfSlice sigma = {r->n_sigma, r->sigma_slot, r->sigma_val};
    if (work.ints)
        r->face = pf_geometry_face(&r->shape, sigma, r->sign, r->index, work);
    pf_row_slices_free(&scratch);
    if (!work.ints) return PF_NO_MEMORY;
    if (r->face.kind == PF_FACE_NONE) return PF_REJECTED;
    affine_roles(r);
    return PF_OK;
}

/* SECTION: rows of one entry with sides exactly 0 (direct) or identically zero
 * coordinates (affine), at tail coordinates or POW z. */
static PfStatus section(const PfWorkspace *ws, int32_t k, const PfConeProof *proof,
                        Restriction *r)
{
    if (r->affine)
    {
        if (r->shape.type == PREFOS_PSD || !zero_slots(ws, k, proof, r))
            return PF_REJECTED;
        for (int32_t t = 0; t < r->n_sigma; ++t)
            r->role[r->sigma_slot[t]] = PF_ROLE_ZERO;
        r->n_sigma = 0;
    }
    else
    {
        const int32_t *rows;
        const int32_t count = proof_rows(proof, &rows);
        for (int32_t t = 0; t < count; ++t)
        {
            const int32_t i = rows[t];
            if (i < 0 || i >= ws->m || !pf_zero_singleton_row(ws, i))
                return PF_REJECTED;
            const int32_t j = pf_matrix_cols(&ws->A, i)[0];
            if (pf_cone_of_col(&ws->cones, j) != k) return PF_REJECTED;
            const int32_t s = ws->cones.col_slot[j];
            if (r->role[s] == PF_ROLE_ZERO) return PF_REJECTED;
            r->role[s] = PF_ROLE_ZERO;
            r->single[s] = i;
        }
    }
    for (int32_t s = 0; s < r->shape.dim; ++s)
        if (r->role[s] == PF_ROLE_ZERO && !pf_section_slot(&r->shape, s))
            return PF_REJECTED;
    r->kept = pf_settle_roles(&r->shape, r->role, &r->order);
    return PF_OK;
}

static PfStatus empty(const PfWorkspace *ws, int32_t k, Restriction *r)
{
    const PfEmptyKind kind = pf_cone_empty(ws, k, r->role);
    if (kind != PF_EMPTY_PART && kind != PF_EMPTY_WHOLE) return PF_REJECTED;
    r->kept = pf_settle_roles(&r->shape, r->role, &r->order);
    return PF_OK;
}

/* ---- Forward ------------------------------------------------------------ */

/* How a coordinate of an affine cone leaves for its role: -1 stays (or, without a
 * row of G, g = -1, leaves nothing), -2 its row of G removed (identically zero),
 * otherwise moved as that PfAffineMove. */
static int32_t affine_fate(const PfWorkspace *ws, int32_t g, PfRole role)
{
    switch (role)
    {
        case PF_ROLE_KEPT:
            return -1;
        case PF_ROLE_ZERO:
            return g < 0                   ? -1
                   : pf_affine_zero(ws, g) ? -2
                                           : (int32_t) PF_AFFINE_EQUAL;
        case PF_ROLE_NONNEGATIVE:
            return (int32_t) PF_AFFINE_AT_LEAST;
        case PF_ROLE_NONPOSITIVE:
            return (int32_t) PF_AFFINE_AT_MOST;
    }
    return -1;
}

/* The role of the slot of X_ij of an affine PSD cone: zero when either index is, an
 * orthant coordinate on the one index left. */
static PfRole pair_role(const Restriction *r, int32_t i, int32_t j)
{
    if (r->role[i] == PF_ROLE_ZERO || r->role[j] == PF_ROLE_ZERO)
        return PF_ROLE_ZERO;
    return (PfRole) r->role[i];
}

/* A coordinate of an affine cone that leaves: its slot, its row of G (-1: none) and
 * its fate (affine_fate). */
typedef struct
{
    int32_t slot, row, fate;
} Leaving;

/* Adds slot s of an affine cone, with its role and its row of G g (-1: none), to
 * the coordinates that leave when the role makes it. */
static void add_leaving(const PfWorkspace *ws, int32_t s, PfRole role, int32_t g,
                        Leaving *list, int64_t *count)
{
    const int32_t fate = affine_fate(ws, g, role);
    if (fate != -1) list[(*count)++] = (Leaving){s, g, fate};
}

/* The coordinates of affine cone k that leave under the roles, in slot order: its
 * rows of G that do not stay, and the coordinates without one that move. Those are
 * signed slots of a vector cone, or the diagonal of the one PSD index left; so a PSD
 * cone is read by rows of the triangle, its rows of G and that diagonal, another
 * type by its slots. Returns their number, or -1 when memory runs out. */
static int64_t leaving(const PfWorkspace *ws, int32_t k, const Restriction *r,
                       Leaving **out)
{
    const PfCones *c = &ws->cones;
    const int32_t *rows = pf_cone_rows(c, k), n_rows = c->cone[k].n_rows;
    const bool psd = r->shape.type == PREFOS_PSD;
    Leaving *list =
        malloc((size_t) (n_rows + (psd ? r->shape.order : r->shape.dim) + 1) *
               sizeof(Leaving));
    if (!list) return -1;
    int64_t count = 0;
    if (!psd)
    {
        for (int32_t s = 0, t = 0; s < r->shape.dim; ++s)
            add_leaving(ws, s, (PfRole) r->role[s],
                        t < n_rows && c->row_slot[rows[t]] == s ? rows[t++] : -1,
                        list, &count);
        *out = list;
        return count;
    }
    for (int32_t i = 0, t = 0; i < r->shape.order; ++i)
    {
        /* row i of the triangle, slots from .. from + i holding X_ij */
        const int32_t from = pf_geometry_psd_slot(i, 0);
        bool held = false; /* the diagonal has a row of G */
        for (; t < n_rows && c->row_slot[rows[t]] <= from + i; ++t)
        {
            const int32_t s = c->row_slot[rows[t]];
            held = s == from + i;
            add_leaving(ws, s, pair_role(r, i, s - from), rows[t], list, &count);
        }
        if (!held && r->role[i] == PF_ROLE_NONNEGATIVE)
            add_leaving(ws, from + i, PF_ROLE_NONNEGATIVE, -1, list, &count);
    }
    *out = list;
    return count;
}

/* The cone before the change. A direct cone's columns, each with its mark: 1 for a
 * coordinate a face makes zero (`role` given), 0 otherwise; an affine cone's base
 * and index map, each entry so marked. */
static void record_cone(PfTape *tape, const PfCones *c, int32_t k,
                        PfRestrictForm form, const uint8_t *role)
{
    const PfConeInfo *cone = &c->cone[k];
    pf_tape_begin(tape, PF_REC_RESTRICT_CONE);
    pf_tape_push(tape, k, cone->alpha);
    pf_tape_push(tape, (int32_t) form, 0.0);
    pf_tape_push(tape, (int32_t) cone->type, cone->affine ? 1.0 : 0.0);
    pf_tape_push(tape, cone->order, 0.0);
    pf_tape_push(tape, cone->dim, 0.0);
    const int32_t *map = cone->affine ? pf_cone_index(c, k) : pf_cone_coords(c, k);
    const int32_t entries = cone->affine ? pf_cone_indices(cone) : cone->dim;
    if (cone->affine) pf_tape_push(tape, cone->base, (double) cone->base_coord);
    for (int32_t e = 0; e < entries; ++e)
        pf_tape_push(tape, map[e], role && role[e] == PF_ROLE_ZERO ? 1.0 : 0.0);
}

/* The coordinates of an affine cone that leave, moved then removed. */
static void record_rows(PfWorkspace *ws, int32_t k, const Leaving *out, int64_t n)
{
    int32_t moved = 0, removed = 0;
    for (int64_t t = 0; t < n; ++t)
    {
        moved += out[t].fate >= 0;
        removed += out[t].fate == -2;
    }
    pf_tape_push(ws->tape, moved, 0.0);
    pf_tape_push(ws->tape, ws->m, 0.0);
    for (int64_t t = 0; t < n; ++t)
        if (out[t].fate >= 0)
            pf_tape_push(ws->tape, pf_affine_coord(&ws->cones, k, out[t].slot), 0.0);
    pf_tape_push(ws->tape, removed, 0.0);
    for (int64_t t = 0; t < n; ++t)
        if (out[t].fate == -2) pf_tape_push(ws->tape, ws->g_coord[out[t].row], 0.0);
}

static void record(PfWorkspace *ws, int32_t k, const PfConeProof *proof,
                   const Restriction *r, const int32_t *snapshot, const Leaving *out,
                   int64_t n_out)
{
    PfTape *tape = ws->tape;
    const PfConeInfo *cone = &ws->cones.cone[k];
    const bool face =
        proof->form == PF_RESTRICT_EXPOSED || proof->form == PF_RESTRICT_STRUCTURAL;
    record_cone(tape, &ws->cones, k, proof->form, face ? r->role : NULL);
    record_rows(ws, k, out, n_out);
    const int32_t n_proof = proof->form == PF_RESTRICT_EXPOSED ? r->n_proof : 0;
    pf_tape_push(tape, n_proof, face ? (double) r->face.kind : 0.0);
    for (int32_t t = 0; t < n_proof; ++t)
    {
        pf_tape_push(tape, r->proof_row[t], (double) r->proof_side[t]);
        pf_tape_push(tape, snapshot[t], 0.0);
    }
    pf_tape_push(tape, face ? r->n_sigma : 0, r->sign);
    for (int32_t t = 0; face && t < r->n_sigma; ++t)
        pf_tape_push(tape, r->sigma_slot[t], r->sigma_val[t]);
    const int32_t n_index =
        face && r->face.kind == PF_FACE_PSD ? r->face.n_index : 0;
    pf_tape_push(tape, n_index, 0.0);
    for (int32_t t = 0; t < n_index; ++t) pf_tape_push(tape, r->index[t], 0.0);
    const bool structural = proof->form == PF_RESTRICT_STRUCTURAL;
    pf_tape_push(tape, structural ? r->n_sigma : 0, 0.0);
    for (int32_t t = 0; structural && t < r->n_sigma; ++t)
        pf_tape_push(tape, pf_affine_coord(&ws->cones, k, r->sigma_slot[t]), 0.0);
    int32_t zero = 0;
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    for (int32_t s = 0; !cone->affine && s < r->shape.dim; ++s)
        zero += r->role[s] == PF_ROLE_ZERO;
    pf_tape_push(tape, zero, 0.0);
    for (int32_t s = 0; !cone->affine && s < r->shape.dim; ++s)
        if (r->role[s] == PF_ROLE_ZERO)
            pf_record_zero_column(tape, ws, coords[s], r->single[s]);
    pf_tape_end(tape);
}

/* The entries cone k keeps, for pf_ws_cone_restrict: those whose role is KEPT, for
 * a direct PSD cone the indices whose diagonal is kept (its kept slots are the pairs
 * of kept indices). Returns their number. */
static int32_t kept_entries(const Restriction *r, int32_t *keep)
{
    int32_t kept = 0;
    if (!r->affine && r->shape.type == PREFOS_PSD)
    {
        for (int32_t i = 0; i < r->shape.order; ++i)
            if (r->role[pf_geometry_psd_slot(i, i)] == PF_ROLE_KEPT)
                keep[kept++] = i;
        return kept;
    }
    for (int32_t e = 0; e < r->roles; ++e)
        if (r->role[e] == PF_ROLE_KEPT) keep[kept++] = e;
    return kept;
}

/* Applies the roles: the coordinates of an affine cone leave first (the membership
 * function requires it), then the cone keeps its kept entries, then the direct
 * coordinates that left it take their bounds or leave the problem. */
static PfStatus apply(PfWorkspace *ws, int32_t k, const Restriction *r,
                      const Leaving *out, int64_t n_out)
{
    const int32_t dim = r->shape.dim;
    int32_t *old = r->affine ? NULL : malloc((size_t) dim * sizeof(int32_t));
    int32_t *keep = malloc((size_t) (r->roles > 0 ? r->roles : 1) * sizeof(int32_t));
    if ((!r->affine && !old) || !keep)
    {
        free(old);
        free(keep);
        return PF_NO_MEMORY;
    }
    if (old)
        memcpy(old, pf_cone_coords(&ws->cones, k), (size_t) dim * sizeof(int32_t));
    const int32_t kept = kept_entries(r, keep);
    for (int64_t t = 0; t < n_out && !ws->failed; ++t)
        if (out[t].fate == -2)
            pf_ws_remove_affine(ws, out[t].row);
        else
            pf_ws_move_affine(ws, out[t].row, (PfAffineMove) out[t].fate);
    if (!ws->failed) pf_ws_cone_restrict(ws, k, kept, keep);
    for (int32_t s = 0; !r->affine && s < dim && !ws->failed; ++s)
    {
        const int32_t j = old[s];
        switch ((PfRole) r->role[s])
        {
            case PF_ROLE_ZERO:
                pf_ws_remove_col(ws, j, PF_COL_FIXED);
                if (r->single[s] >= 0) pf_ws_remove_row(ws, r->single[s]);
                break;
            case PF_ROLE_NONNEGATIVE:
                pf_ws_set_bound(ws, j, PF_LOWER, 0.0);
                break;
            case PF_ROLE_NONPOSITIVE:
                pf_ws_set_bound(ws, j, PF_UPPER, 0.0);
                break;
            case PF_ROLE_KEPT:
                break;
        }
    }
    free(old);
    free(keep);
    return ws->failed ? PF_NO_MEMORY : PF_OK;
}

/* ORTHANT: every coordinate of affine cone k moves to A as g_r'x >= -h_r (0 >= 0
 * without a row of G), in slot order; the rows of A are the next ones, ws->m on. */
static PfStatus orthant(PfWorkspace *ws, int32_t k)
{
    const PfConeInfo *cone = &ws->cones.cone[k];
    if (!cone->affine || !pf_cone_is_orthant(&ws->cones, k)) return PF_REJECTED;
    if (ws->tape->failed) return PF_NO_MEMORY;
    const int32_t dim = cone->dim, first = ws->m;
    record_cone(ws->tape, &ws->cones, k, PF_RESTRICT_ORTHANT, NULL);
    pf_tape_push(ws->tape, dim, 0.0);
    pf_tape_push(ws->tape, first, 0.0);
    for (int32_t s = 0; s < dim; ++s)
        pf_tape_push(ws->tape, pf_affine_coord(&ws->cones, k, s), 0.0);
    pf_tape_end(ws->tape);
    if (ws->tape->failed) return PF_NO_MEMORY;
    /* the rows of G in slot order, read before they leave */
    const int32_t n_rows = cone->n_rows;
    int32_t *rows = malloc((size_t) (n_rows > 0 ? n_rows : 1) * sizeof(int32_t));
    if (!rows) return PF_NO_MEMORY;
    memcpy(rows, pf_cone_rows(&ws->cones, k), (size_t) n_rows * sizeof(int32_t));
    PfStatus status = PF_OK;
    for (int32_t s = 0, t = 0; s < dim && status == PF_OK; ++s)
    {
        const int32_t g =
            t < n_rows && ws->cones.row_slot[rows[t]] == s ? rows[t++] : -1;
        if (pf_ws_move_affine(ws, g, PF_AFFINE_AT_LEAST) != first + s)
            status = PF_NO_MEMORY;
    }
    free(rows);
    if (status == PF_OK) pf_ws_cone_restrict(ws, k, 0, NULL);
    return status == PF_OK && !ws->failed ? PF_OK : PF_NO_MEMORY;
}

PfStatus pf_restrict_cone(PfWorkspace *ws, int32_t k, const PfConeProof *proof)
{
    if (k < 0 || k >= ws->cones.count || !ws->cones.cone[k].live || !proof)
        return PF_REJECTED;
    if (proof->form == PF_RESTRICT_ORTHANT) return orthant(ws, k);
    if (ws->tape->failed) return PF_NO_MEMORY;
    Restriction r;
    const int32_t *listed;
    PfStatus status = prepare(ws, k, proof_rows(proof, &listed), &r);
    if (status == PF_OK)
    {
        switch (proof->form)
        {
            case PF_RESTRICT_EXPOSED:
                status = exposed(ws, k, proof, &r);
                break;
            case PF_RESTRICT_STRUCTURAL:
                status = structural(ws, k, proof, &r);
                break;
            case PF_RESTRICT_SECTION:
                status = section(ws, k, proof, &r);
                break;
            case PF_RESTRICT_EMPTY:
                status = empty(ws, k, &r);
                break;
            default: /* REDUNDANT: the envelopes', not built (design §8) */
                status = PF_REJECTED;
                break;
        }
    }
    int32_t *snapshot = NULL;
    if (status == PF_OK && r.n_proof > 0)
    {
        snapshot = malloc((size_t) r.n_proof * sizeof(int32_t));
        if (!snapshot) status = PF_NO_MEMORY;
        for (int32_t t = 0; snapshot && t < r.n_proof; ++t)
            snapshot[t] = pf_snapshot_row(ws, r.proof_row[t]);
    }
    Leaving *out = NULL;
    int64_t n_out = 0;
    if (status == PF_OK && r.affine && (n_out = leaving(ws, k, &r, &out)) < 0)
        status = PF_NO_MEMORY;
    if (status == PF_OK)
    {
        record(ws, k, proof, &r, snapshot, out, n_out);
        status = ws->tape->failed ? PF_NO_MEMORY : apply(ws, k, &r, out, n_out);
    }
    free(out);
    free(snapshot);
    release(&r);
    return status;
}

PfStatus pf_restrict_orthants(PfWorkspace *ws)
{
    const PfConeProof proof = {PF_RESTRICT_ORTHANT, -1, PF_LOWER, 0, NULL};
    for (int32_t k = 0; k < ws->cones.count; ++k)
    {
        const PfConeInfo *cone = &ws->cones.cone[k];
        if (!cone->live || !cone->affine || !pf_cone_is_orthant(&ws->cones, k))
            continue;
        const PfStatus status = pf_restrict_cone(ws, k, &proof);
        if (status != PF_OK) return status;
    }
    return PF_OK;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    int32_t k, dim, moved, first_row, removed;
    PfRestrictForm form;
    PfConeShape shape;
    bool affine;
    int32_t base_coord; /* affine: its base's first coordinate */
    const int32_t *map; /* columns of a direct cone, index map of an affine one */
    const int32_t *moved_row, *removed_row;
    /* the forms but ORTHANT */
    int32_t n_proof, n_sigma, n_rows, zero;
    PfFace face;
    double sign;
    const int32_t *proof, *sigma_slot, *index, *rows; /* proof: (row, snapshot)... */
    const double *proof_side, *sigma_val;             /* at the rows' entries */
    int64_t columns; /* the entry of the first zero column */
} RestrictRecord;

static RestrictRecord decode(const PfRecord *r)
{
    RestrictRecord d;
    memset(&d, 0, sizeof(d));
    d.k = r->idx[0];
    d.form = (PfRestrictForm) r->idx[1];
    d.shape.type = (PreFOSConeType) r->idx[2];
    d.affine = r->val[2] != 0.0;
    d.shape.order = r->idx[3];
    d.shape.dim = d.dim = r->idx[4];
    d.shape.alpha = r->val[0];
    int64_t at = RESTRICT_HEADER;
    if (d.affine) d.base_coord = (int32_t) r->val[at++];
    d.map = r->idx + at;
    at += d.affine && d.shape.type == PREFOS_PSD ? d.shape.order : d.dim;
    d.moved = r->idx[at];
    d.first_row = r->idx[at + 1];
    d.moved_row = r->idx + at + 2;
    if (d.form == PF_RESTRICT_ORTHANT) return d;
    at += 2 + d.moved;
    d.removed = r->idx[at];
    d.removed_row = r->idx + at + 1;
    at += 1 + d.removed;
    d.n_proof = r->idx[at];
    d.face.kind = (PfFaceKind) r->val[at];
    d.proof = r->idx + at + 1;
    d.proof_side = r->val + at + 1;
    at += 1 + 2 * (int64_t) d.n_proof;
    d.n_sigma = r->idx[at];
    d.sign = r->val[at];
    d.sigma_slot = r->idx + at + 1;
    d.sigma_val = r->val + at + 1;
    at += 1 + d.n_sigma;
    d.face.n_index = r->idx[at];
    d.index = r->idx + at + 1;
    at += 1 + d.face.n_index;
    d.n_rows = r->idx[at];
    d.rows = r->idx + at + 1;
    at += 1 + d.n_rows;
    d.zero = r->idx[at];
    d.columns = at + 1;
    return d;
}

/* The coordinate of slot s of the recorded cone: a column of a direct cone, an input
 * coordinate of G of an affine one (its base's slot through the index map). */
static int32_t recorded_coord(const RestrictRecord *d, int32_t s)
{
    if (!d->affine) return d->map[s];
    if (d->shape.type != PREFOS_PSD) return d->base_coord + d->map[s];
    int32_t i, j;
    pf_geometry_psd_pair(s, &i, &j);
    return d->base_coord + pf_geometry_psd_slot(d->map[i], d->map[j]);
}

/* ẑ_r = y_i for every coordinate moved to row i of A, 0 for one removed. */
static void undo_moves(const RestrictRecord *d, PfRecoverState *s)
{
    if (!s->affine_z) return;
    for (int32_t t = 0; t < d->moved; ++t)
        s->affine_z[d->moved_row[t]] = s->y[d->first_row + t];
    for (int32_t t = 0; t < d->removed; ++t) s->affine_z[d->removed_row[t]] = 0.0;
}

static void undo_primal(const PfRecord *record, PfRecoverState *s)
{
    const RestrictRecord d = decode(record);
    int64_t at = d.columns;
    for (int32_t t = 0; t < d.zero; ++t)
    {
        PfZeroColumn c;
        at = pf_decode_zero_column(record, at, &c);
        s->x[c.j] = 0.0;
    }
}

/* Adds λ to the multiplier of the proof: y_i of each exposing row, its columns
 * absorbing -λ a_il through its snapshot, or ẑ_r of the rows of σ. */
static void add_to_proof(const PfRecord *record, const RestrictRecord *d,
                         PfRecoverState *s, double lambda)
{
    if (d->form == PF_RESTRICT_STRUCTURAL)
    {
        for (int32_t t = 0; t < d->n_rows; ++t) s->affine_z[d->rows[t]] -= lambda;
        return;
    }
    for (int32_t t = 0; t < d->n_proof; ++t)
    {
        const double dy =
            (PfSide) d->proof_side[2 * t] == PF_UPPER ? lambda : -lambda;
        s->y[d->proof[2 * t]] += dy;
        const PfLine row = pf_record_line(record, d->proof[2 * t + 1]);
        for (int64_t p = 0; p < row.len; ++p) s->z[row.idx[p]] -= dy * row.val[p];
    }
}

/* The repair (design §10): the least λ >= 0 with S + λσ in K*, S = -z_K or -ẑ_K
 * at this stage; a collapse always, a proper face unless face normals do. */
static void repair(const PfRecord *record, const RestrictRecord *d,
                   PfRecoverState *s)
{
    if (d->face.kind != PF_FACE_COLLAPSE && s->face_normals) return;
    if (d->affine && !s->affine_z)
    {
        s->failed = true;
        return;
    }
    const PfGeometrySize size = pf_geometry_repair_work(&d->shape);
    double *S = malloc((size_t) (d->dim + size.doubles + 1) * sizeof(double));
    int32_t *ints = malloc((size_t) (size.ints + 1) * sizeof(int32_t));
    if (!S || !ints)
    {
        free(S);
        free(ints);
        s->failed = true;
        return;
    }
    for (int32_t t = 0; t < d->dim; ++t)
        S[t] = d->affine ? -s->affine_z[recorded_coord(d, t)] : -s->z[d->map[t]];
    const PfSlice sigma = {d->n_sigma, d->sigma_slot, d->sigma_val};
    const PfGeometryWork work = {ints, S + d->dim};
    double lambda = 0.0;
    if (!pf_geometry_repair(&d->shape, &d->face, d->index, sigma, d->sign, S,
                            s->tolerance, &lambda, work))
        s->failed = true;
    else if (lambda > 0.0)
        add_to_proof(record, d, s, lambda);
    free(S);
    free(ints);
}

/* DUAL (with the gradient) and FARKAS (without). */
static void multipliers(const PfRecord *record, PfRecoverState *s, bool gradient)
{
    const RestrictRecord d = decode(record);
    undo_moves(&d, s);
    if (d.form == PF_RESTRICT_ORTHANT) return;
    int64_t at = d.columns;
    for (int32_t t = 0; t < d.zero; ++t)
    {
        PfZeroColumn c;
        at = pf_decode_zero_column(record, at, &c);
        pf_zero_column_dual(&c, s, gradient);
    }
    if (d.form == PF_RESTRICT_EXPOSED || d.form == PF_RESTRICT_STRUCTURAL)
        repair(record, &d, s);
}

static void undo_dual(const PfRecord *record, PfRecoverState *s)
{
    multipliers(record, s, true);
}

static void undo_farkas(const PfRecord *record, PfRecoverState *s)
{
    multipliers(record, s, false);
}

unsigned pf_restrict_cone_capabilities(const PfRecord *record)
{
    const unsigned exact = PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY;
    const RestrictRecord d = decode(record);
    switch (d.form)
    {
        case PF_RESTRICT_ORTHANT:
        case PF_RESTRICT_SECTION:
        case PF_RESTRICT_EMPTY:
            return exact;
        case PF_RESTRICT_EXPOSED:
        case PF_RESTRICT_STRUCTURAL:
            /* a collapse always repairs (σ interior); a proper face may not */
            return d.face.kind == PF_FACE_COLLAPSE
                       ? exact
                       : PF_CAN_PRIMAL | PF_CAN_RAY | PF_CAN_FACE_DUAL |
                             PF_CAN_REPAIR;
        default:
            return 0;
    }
}

/* The capabilities of the kind are the union of its forms'; each record declares
 * its own (pf_restrict_cone_capabilities). */
const PfRecordOps pf_restrict_cone_ops = {"restrict_cone",
                                          PF_CAN_PRIMAL | PF_CAN_DUAL |
                                              PF_CAN_FACE_DUAL | PF_CAN_FARKAS |
                                              PF_CAN_RAY | PF_CAN_REPAIR,
                                          undo_primal,
                                          undo_dual,
                                          undo_farkas,
                                          undo_primal};
