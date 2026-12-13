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
 *   STRUCTURAL  rows of G of affine cone k without entries and with h exactly 0:
 *               σ = Σ e_r, in K*, exposes the face.
 *   SECTION     SOC or RSOC tail coordinates, or POW z, are zero: held by a row of
 *               one entry with sides exactly 0 (direct), or rows of G identically
 *               zero (affine). K ∩ {x_s = 0} is the cone without them; POW leaves
 *               x, y >= 0.
 *   EMPTY       coordinates of direct cone k in no row, Q, R or G, of cost exactly
 *               0, forming SOC or RSOC tail coordinates, PSD indices with their
 *               rows and columns, or POW z, project out; or every coordinate is
 *               empty and the cost is certified in K*, and the cone goes at 0.
 *
 * Each form gives every coordinate a role (pf_geometry_role, PfRole): kept, zero,
 * or an orthant coordinate with a sign; what is left of an orthant shape leaves as
 * orthant coordinates too (pf_settle_roles). Forward: a direct coordinate that is
 * zero leaves the problem as a column at value 0 (its entries leave their rows,
 * nothing folds), with the row of one entry that held it for a SECTION; a signed one
 * leaves the cone and takes the bound 0 on its side. A row of G that is zero is
 * removed when identically zero and otherwise moves to A as g_r'x = -h_r; a signed
 * one moves as the inequality. The kept coordinates form the reduced cone, in slot
 * order (a PSD principal submatrix keeps its indices in increasing order).
 *
 * Record, the cone as it was, then what the form adds:
 *
 *   (k, alpha) (form, 0) (type, affine) (order, 0) (dim, 0)
 *   (x, mark)...   the dim coordinates in slot order, columns or rows of G, each
 *                  marked 1 when it is in Z of an EXPOSED or STRUCTURAL face and 0
 *                  otherwise: the face list reads the faces from this part alone
 *                  (recover/faces.h)
 *   (M, 0) (m, 0)  the rows of G that moved to A, which became rows m, m + 1, ...
 *   (r, 0)...      each, in the order of their rows of A
 *   ORTHANT ends here. The other forms go on:
 *   (R, 0) (r, 0)...             rows of G removed, identically zero
 *   (P, face)                    EXPOSED: its P proof rows (0 otherwise); the face
 *   (row, side) (snapshot, 0)... EXPOSED: each proof row of A, with its side and
 *                                its snapshot
 *   (n, sign) (slot, value)...   σ = sign * slice, n entries (EXPOSED, STRUCTURAL):
 *                                the row's slice, or the sum of the signed slices
 *   (n, 0) (i, 0)...             the face's index set I (PSD)
 *   (n, 0) (r, 0)...             STRUCTURAL: the rows of G of σ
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
 * ẑ_r of the rows of G of σ, which no stationarity reads (they are empty). The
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
    uint8_t *role;   /* per slot: PfRole */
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

static PfStatus prepare(const PfWorkspace *ws, int32_t k, Restriction *r)
{
    memset(r, 0, sizeof(*r));
    r->shape = pf_cone_shape(ws, k);
    const size_t dim = (size_t) r->shape.dim, order = (size_t) r->shape.order + 1;
    r->role = calloc(dim, sizeof(uint8_t));
    r->single = malloc(dim * sizeof(int32_t));
    r->sigma_slot = malloc(dim * sizeof(int32_t));
    r->sigma_val = malloc(dim * sizeof(double));
    r->index = malloc(order * sizeof(int32_t));
    if (!r->role || !r->single || !r->sigma_slot || !r->sigma_val || !r->index)
        return PF_NO_MEMORY;
    for (size_t s = 0; s < dim; ++s) r->single[s] = -1;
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
    PfStatus status = prepare(ws, k, &r);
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

/* Rows of G of affine cone k, live, identically zero, at distinct slots: each
 * slot's role becomes ZERO; false otherwise. */
static bool zero_rows(const PfWorkspace *ws, int32_t k, const PfConeProof *proof,
                      Restriction *r)
{
    const int32_t *rows;
    const int32_t count = proof_rows(proof, &rows);
    for (int32_t t = 0; t < count; ++t)
    {
        const int32_t g = rows[t];
        if (g < 0 || g >= ws->G.rows || !pf_ws_affine_live(ws, g) ||
            pf_cone_of_row(&ws->cones, g) != k || !pf_affine_zero(ws, g))
            return false;
        const int32_t s = ws->cones.row_slot[g];
        if (r->role[s] == PF_ROLE_ZERO) return false;
        r->role[s] = PF_ROLE_ZERO;
    }
    return true;
}

/* STRUCTURAL: σ = Σ e_r over the proof's rows of G. */
static PfStatus structural(const PfWorkspace *ws, int32_t k,
                           const PfConeProof *proof, Restriction *r)
{
    if (!ws->cones.cone[k].affine || !zero_rows(ws, k, proof, r)) return PF_REJECTED;
    r->n_sigma = 0;
    for (int32_t s = 0; s < r->shape.dim; ++s)
        if (r->role[s] == PF_ROLE_ZERO)
        {
            r->sigma_slot[r->n_sigma] = s;
            r->sigma_val[r->n_sigma++] = 1.0;
        }
    PfRowSlices scratch = {0};
    const PfGeometryWork work = pf_row_slices_work(&scratch, &r->shape, r->n_sigma);
    const bool found = work.ints && face_roles(r, work);
    pf_row_slices_free(&scratch);
    return !work.ints ? PF_NO_MEMORY : found ? PF_OK : PF_REJECTED;
}

/* SECTION: rows of one entry with sides exactly 0 (direct) or identically zero
 * rows of G (affine), at tail coordinates or POW z. */
static PfStatus section(const PfWorkspace *ws, int32_t k, const PfConeProof *proof,
                        Restriction *r)
{
    if (ws->cones.cone[k].affine)
    {
        if (!zero_rows(ws, k, proof, r)) return PF_REJECTED;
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

/* How a row of G leaves for its role: -1 stays, -2 removed (identically zero),
 * otherwise moved as that PfAffineMove. */
static int32_t affine_fate(const PfWorkspace *ws, int32_t g, PfRole role)
{
    switch (role)
    {
        case PF_ROLE_KEPT:
            return -1;
        case PF_ROLE_ZERO:
            return pf_affine_zero(ws, g) ? -2 : (int32_t) PF_AFFINE_EQUAL;
        case PF_ROLE_NONNEGATIVE:
            return (int32_t) PF_AFFINE_AT_LEAST;
        case PF_ROLE_NONPOSITIVE:
            return (int32_t) PF_AFFINE_AT_MOST;
    }
    return -1;
}

/* The cone before the change, each coordinate with its mark: 1 for a coordinate a
 * face makes zero (`role` given), 0 otherwise. */
static void record_cone(PfTape *tape, const PfConeInfo *cone, const int32_t *coords,
                        int32_t k, PfRestrictForm form, const uint8_t *role)
{
    pf_tape_begin(tape, PF_REC_RESTRICT_CONE);
    pf_tape_push(tape, k, cone->alpha);
    pf_tape_push(tape, (int32_t) form, 0.0);
    pf_tape_push(tape, (int32_t) cone->type, cone->affine ? 1.0 : 0.0);
    pf_tape_push(tape, cone->order, 0.0);
    pf_tape_push(tape, cone->dim, 0.0);
    for (int32_t s = 0; s < cone->dim; ++s)
        pf_tape_push(tape, coords[s], role && role[s] == PF_ROLE_ZERO ? 1.0 : 0.0);
}

/* The rows of G of an affine cone that leave, moved then removed. */
static void record_rows(PfWorkspace *ws, const int32_t *coords, const Restriction *r,
                        bool affine)
{
    int32_t moved = 0, removed = 0;
    for (int32_t s = 0; affine && s < r->shape.dim; ++s)
    {
        const int32_t fate = affine_fate(ws, coords[s], (PfRole) r->role[s]);
        moved += fate >= 0;
        removed += fate == -2;
    }
    pf_tape_push(ws->tape, moved, 0.0);
    pf_tape_push(ws->tape, ws->m, 0.0);
    for (int32_t s = 0; affine && s < r->shape.dim; ++s)
        if (affine_fate(ws, coords[s], (PfRole) r->role[s]) >= 0)
            pf_tape_push(ws->tape, coords[s], 0.0);
    pf_tape_push(ws->tape, removed, 0.0);
    for (int32_t s = 0; affine && s < r->shape.dim; ++s)
        if (affine_fate(ws, coords[s], (PfRole) r->role[s]) == -2)
            pf_tape_push(ws->tape, coords[s], 0.0);
}

static void record(PfWorkspace *ws, int32_t k, const PfConeProof *proof,
                   const Restriction *r, const int32_t *snapshot)
{
    PfTape *tape = ws->tape;
    const PfConeInfo *cone = &ws->cones.cone[k];
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    const bool face =
        proof->form == PF_RESTRICT_EXPOSED || proof->form == PF_RESTRICT_STRUCTURAL;
    record_cone(tape, cone, coords, k, proof->form, face ? r->role : NULL);
    record_rows(ws, coords, r, cone->affine);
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
        pf_tape_push(tape, coords[r->sigma_slot[t]], 0.0);
    int32_t zero = 0;
    for (int32_t s = 0; !cone->affine && s < r->shape.dim; ++s)
        zero += r->role[s] == PF_ROLE_ZERO;
    pf_tape_push(tape, zero, 0.0);
    for (int32_t s = 0; !cone->affine && s < r->shape.dim; ++s)
        if (r->role[s] == PF_ROLE_ZERO)
            pf_record_zero_column(tape, ws, coords[s], r->single[s]);
    pf_tape_end(tape);
}

/* Applies the roles: the rows of G leave first (the membership function requires
 * it), then the cone keeps its kept slots, then the direct coordinates that left
 * it take their bounds or leave the problem. */
static PfStatus apply(PfWorkspace *ws, int32_t k, const Restriction *r)
{
    const bool affine = ws->cones.cone[k].affine;
    const int32_t dim = r->shape.dim;
    int32_t *old = malloc((size_t) dim * sizeof(int32_t));
    int32_t *keep = malloc((size_t) dim * sizeof(int32_t));
    if (!old || !keep)
    {
        free(old);
        free(keep);
        return PF_NO_MEMORY;
    }
    memcpy(old, pf_cone_coords(&ws->cones, k), (size_t) dim * sizeof(int32_t));
    int32_t kept = 0;
    for (int32_t s = 0; s < dim; ++s)
        if (r->role[s] == PF_ROLE_KEPT) keep[kept++] = s;
    for (int32_t s = 0; affine && s < dim && !ws->failed; ++s)
    {
        const int32_t fate = affine_fate(ws, old[s], (PfRole) r->role[s]);
        if (fate == -2)
            pf_ws_remove_affine(ws, old[s]);
        else if (fate >= 0)
            pf_ws_move_affine(ws, old[s], (PfAffineMove) fate);
    }
    if (!ws->failed) pf_ws_cone_restrict(ws, k, r->order, kept, keep);
    for (int32_t s = 0; !affine && s < dim && !ws->failed; ++s)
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

/* ORTHANT: every row of affine cone k moves to A as g_r'x >= -h_r, in slot order;
 * the rows of A are the next ones, ws->m on. */
static PfStatus orthant(PfWorkspace *ws, int32_t k)
{
    const PfConeInfo *cone = &ws->cones.cone[k];
    if (!cone->affine || !pf_cone_is_orthant(&ws->cones, k)) return PF_REJECTED;
    if (ws->tape->failed) return PF_NO_MEMORY;
    const int32_t dim = cone->dim, first = ws->m;
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    record_cone(ws->tape, cone, coords, k, PF_RESTRICT_ORTHANT, NULL);
    pf_tape_push(ws->tape, dim, 0.0);
    pf_tape_push(ws->tape, first, 0.0);
    for (int32_t s = 0; s < dim; ++s) pf_tape_push(ws->tape, coords[s], 0.0);
    pf_tape_end(ws->tape);
    if (ws->tape->failed) return PF_NO_MEMORY;
    for (int32_t s = 0; s < dim; ++s)
        if (pf_ws_move_affine(ws, pf_cone_coords(&ws->cones, k)[s],
                              PF_AFFINE_AT_LEAST) != first + s)
            return PF_NO_MEMORY;
    pf_ws_cone_restrict(ws, k, 0, 0, NULL);
    return ws->failed ? PF_NO_MEMORY : PF_OK;
}

PfStatus pf_restrict_cone(PfWorkspace *ws, int32_t k, const PfConeProof *proof)
{
    if (k < 0 || k >= ws->cones.count || !ws->cones.cone[k].live || !proof)
        return PF_REJECTED;
    if (proof->form == PF_RESTRICT_ORTHANT) return orthant(ws, k);
    if (ws->tape->failed) return PF_NO_MEMORY;
    Restriction r;
    PfStatus status = prepare(ws, k, &r);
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
    if (status == PF_OK)
    {
        record(ws, k, proof, &r, snapshot);
        status = ws->tape->failed ? PF_NO_MEMORY : apply(ws, k, &r);
    }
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
    const int32_t *coord, *moved_row, *removed_row;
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
    d.coord = r->idx + RESTRICT_HEADER;
    int64_t at = RESTRICT_HEADER + d.dim;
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

/* affine_z_r = y_i for every row of G moved to row i of A, 0 for one removed. */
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
        S[t] = d->affine ? -s->affine_z[d->coord[t]] : -s->z[d->coord[t]];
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
