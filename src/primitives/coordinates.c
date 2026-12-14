/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "coordinates.h"

#include <stdlib.h>
#include <string.h>

int32_t pf_zero_singleton(const PfWorkspace *ws, int32_t j)
{
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
        if (pf_zero_singleton_row(ws, rows[p])) return rows[p];
    return -1;
}

bool pf_unit_dual(const PfConeShape *cone, int32_t s)
{
    if (cone->type == PREFOS_PSD)
    {
        /* the geometry's decision, exact: a unit diagonal is PSD, a unit
         * off-diagonal entry lies in a row whose diagonal is zero */
        int32_t i, j;
        pf_geometry_psd_pair(s, &i, &j);
        return i == j;
    }
    const double one = 1.0;
    const PfSlice unit = {1, &s, &one};
    int32_t ints[16];
    double doubles[4];
    const PfGeometryWork work = {ints, doubles};
    return pf_geometry_dual(cone, unit, 1.0, work) != PF_DUAL_UNCERTIFIED;
}

int32_t pf_settle_roles(const PfConeShape *cone, uint8_t *role, int32_t *order)
{
    int32_t kept = 0;
    for (int32_t s = 0; s < cone->dim; ++s) kept += role[s] == PF_ROLE_KEPT;
    *order = 0;
    if (cone->type == PREFOS_PSD)
        for (int32_t i = 0; i < cone->order; ++i)
            *order += role[pf_geometry_psd_slot(i, i)] == PF_ROLE_KEPT;
    const bool orthant =
        (cone->type == PREFOS_SOC && kept == 1) ||
        (cone->type == PREFOS_RSOC && kept == 2) ||
        (cone->type == PREFOS_PSD && *order == 1) ||
        ((cone->type == PREFOS_POW || cone->type == PREFOS_EXP) && kept < 3);
    if (!orthant || kept == 0) return kept;
    for (int32_t s = 0; s < cone->dim; ++s)
        if (role[s] == PF_ROLE_KEPT) role[s] = PF_ROLE_NONNEGATIVE;
    *order = 0;
    return 0;
}

/* The cost of cone k, dense, and whether it is certified in K* (dual) or a
 * direction of K certifies it outside (out). */
static void classify_cost(const PfWorkspace *ws, int32_t k, bool *dual, bool *out)
{
    const PfConeShape shape = pf_cone_shape(ws, k);
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    const PfGeometrySize a = pf_geometry_slice_work(&shape, shape.dim);
    const PfGeometrySize b = pf_geometry_direction_work(&shape);
    const int64_t ints = a.ints > b.ints ? a.ints : b.ints;
    const int64_t doubles =
        (a.doubles > b.doubles ? a.doubles : b.doubles) + 2 * (int64_t) shape.dim;
    int32_t *iw = malloc((size_t) (ints > 0 ? ints : 1) * sizeof(int32_t));
    double *dw = malloc((size_t) doubles * sizeof(double));
    *dual = *out = false;
    if (iw && dw)
    {
        double *c = dw, *x = dw + shape.dim;
        for (int32_t s = 0; s < shape.dim; ++s) c[s] = ws->c[coords[s]];
        const PfGeometryWork work = {iw, dw + 2 * shape.dim};
        const PfSlice dense = {shape.dim, NULL, c};
        *dual = pf_geometry_dual(&shape, dense, 1.0, work) != PF_DUAL_UNCERTIFIED;
        *out = !*dual && pf_geometry_direction(&shape, c, x, work);
    }
    free(iw);
    free(dw);
}

/* Index i of a PSD cone with every coordinate of its row and column empty, of cost
 * exactly 0. */
static bool empty_index(const PfWorkspace *ws, const int32_t *coords, int32_t order,
                        int32_t i)
{
    /* the diagonal first: it is in a row or has a cost far more often */
    const int32_t d = coords[pf_geometry_psd_slot(i, i)];
    if (!pf_column_empty(ws, d) || !pf_exact_zero(ws->c[d])) return false;
    for (int32_t j = 0; j < order; ++j)
    {
        const int32_t x = coords[pf_geometry_psd_slot(i, j)];
        if (!pf_column_empty(ws, x) || !pf_exact_zero(ws->c[x])) return false;
    }
    return true;
}

/* Whether slot s of a cone of this shape projects out: a zero-cost empty SOC or
 * RSOC tail coordinate or POW z, or a coordinate of a removable PSD index. */
static bool projects_out(const PfWorkspace *ws, const PfConeShape *shape,
                         const int32_t *coords, const bool *index, int32_t s)
{
    if (shape->type == PREFOS_PSD)
    {
        int32_t i, j;
        pf_geometry_psd_pair(s, &i, &j);
        return index[i] || index[j];
    }
    return pf_section_slot(shape, s) && pf_column_empty(ws, coords[s]) &&
           pf_exact_zero(ws->c[coords[s]]);
}

PfEmptyKind pf_cone_empty(const PfWorkspace *ws, int32_t k, uint8_t *role)
{
    const PfConeInfo *cone = &ws->cones.cone[k];
    if (!cone->live || cone->affine) return PF_EMPTY_NONE;
    const PfConeShape shape = pf_cone_shape(ws, k);
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    bool all = true;
    for (int32_t s = 0; s < shape.dim && all; ++s)
        all = pf_column_empty(ws, coords[s]);
    if (all)
    {
        bool dual, out;
        classify_cost(ws, k, &dual, &out);
        if (dual || out)
        {
            for (int32_t s = 0; role && s < shape.dim; ++s) role[s] = PF_ROLE_ZERO;
            return dual ? PF_EMPTY_WHOLE : PF_EMPTY_UNBOUNDED;
        }
    }
    bool *index = NULL;
    if (shape.type == PREFOS_PSD)
    {
        index = malloc((size_t) shape.order * sizeof(bool));
        if (!index) return PF_EMPTY_NONE;
        bool some = false;
        for (int32_t i = 0; i < shape.order; ++i)
            some = (index[i] = empty_index(ws, coords, shape.order, i)) || some;
        if (!some)
        {
            free(index);
            return PF_EMPTY_NONE;
        }
    }
    bool any = false;
    for (int32_t s = 0; s < shape.dim; ++s)
    {
        const bool zero = projects_out(ws, &shape, coords, index, s);
        any = any || zero;
        if (role) role[s] = zero ? PF_ROLE_ZERO : PF_ROLE_KEPT;
    }
    free(index);
    if (!any) return PF_EMPTY_NONE;
    int32_t order;
    if (role) pf_settle_roles(&shape, role, &order);
    return PF_EMPTY_PART;
}

/* ---- Blocks of PSD cones ------------------------------------------------- */

static int32_t root(int32_t *parent, int32_t i)
{
    while (parent[i] != i)
    {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

/* The components of a direct cone: row i of the lower triangle, slots i (i + 1) / 2
 * + j in order; the indices after i are alone, so that once i and those before it
 * are one component, order - i components in all, the rest of the row joins
 * nothing. Most columns are not structurally zero, and their roots come first. */
static int32_t direct_blocks(const PfWorkspace *ws, int32_t k, int32_t *block)
{
    const int32_t order = ws->cones.cone[k].order;
    const int32_t *coords = pf_cone_coords(&ws->cones, k);
    int32_t components = order;
    for (int32_t i = 1; i < order && components > 1; ++i)
    {
        const int32_t *row = coords + (int64_t) i * (i + 1) / 2;
        int32_t a = root(block, i);
        for (int32_t j = 0; j < i && components > order - i; ++j)
        {
            const int32_t b = root(block, j);
            if (a == b || pf_zero_singleton(ws, row[j]) >= 0) continue;
            /* the least index is the root */
            if (a < b)
                block[b] = a;
            else
                block[a] = b, a = b;
            --components;
        }
    }
    return components;
}

/* The components of an affine cone, as those of a direct one, from its off-diagonal
 * rows of G not identically zero (a coordinate without a row is zero): row i of the
 * triangle is read from its first row of G, found from the last place read on. */
static int32_t affine_blocks(const PfWorkspace *ws, int32_t k, int32_t *block)
{
    const PfCones *c = &ws->cones;
    const int32_t *rows = pf_cone_rows(c, k), n_rows = c->cone[k].n_rows;
    const int32_t order = c->cone[k].order;
    int32_t components = order;
    for (int32_t i = 1, t = 0; i < order && components > 1; ++i)
    {
        const int32_t from = pf_geometry_psd_slot(i, 0);
        int32_t a = root(block, i);
        for (t = pf_cone_row_bound(c, k, t, from);
             t < n_rows && c->row_slot[rows[t]] < from + i && components > order - i;
             ++t)
        {
            if (pf_affine_zero(ws, rows[t])) continue;
            const int32_t b = root(block, c->row_slot[rows[t]] - from);
            if (a == b) continue;
            if (a < b)
                block[b] = a;
            else
                block[a] = b, a = b;
            --components;
        }
    }
    return components;
}

int32_t pf_psd_blocks(const PfWorkspace *ws, int32_t k, int32_t *block)
{
    const PfConeInfo *cone = &ws->cones.cone[k];
    const int32_t order = cone->order;
    for (int32_t i = 0; i < order; ++i) block[i] = i;
    const int32_t components =
        cone->affine ? affine_blocks(ws, k, block) : direct_blocks(ws, k, block);
    if (components <= 1) return 1;
    for (int32_t i = 0; i < order; ++i) block[i] = root(block, i);
    /* number the roots in increasing order: each is its block's least index, so it
     * is numbered (negative, for now) before the other indices of its block */
    int32_t blocks = 0;
    for (int32_t i = 0; i < order; ++i)
        block[i] = block[i] == i ? -1 - blocks++ : block[block[i]];
    for (int32_t i = 0; i < order; ++i) block[i] = -1 - block[i];
    return blocks;
}

/* ---- Forcing rows (EXPOSED) ---------------------------------------------- */

bool pf_forcing_box(const PfWorkspace *ws, int32_t i, PfSide side)
{
    if (!pf_ws_row_live(ws, i) || !pf_forcing_side(ws, i, side)) return false;
    if (pf_support_entries(ws, false, i) == pf_ws_row_len(ws, i)) return true;
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    for (int64_t p = 0; p < pf_ws_row_len(ws, i); ++p)
    {
        const int32_t j = cols[p];
        if (pf_cone_of_col(&ws->cones, j) >= 0) continue;
        /* an upper side is met at the least activity: lower bounds of positive
         * entries, upper bounds of negative ones */
        const bool lower = (vals[p] > 0.0) == (side == PF_UPPER);
        if (!pf_exact_zero(lower ? ws->col_lo[j] : ws->col_hi[j])) return false;
    }
    return true;
}

static bool grow(void **data, int64_t *capacity, int64_t need, size_t size)
{
    return pf_grow(data, capacity, need, size) == PF_OK;
}

/* The map from cones to slices, -1 everywhere, covering every cone. */
static bool cover_cones(const PfWorkspace *ws, PfRowSlices *s)
{
    const int32_t cones = ws->cones.count;
    if (cones <= s->at_capacity) return true;
    int32_t *at = realloc(s->at, (size_t) cones * sizeof(int32_t));
    if (!at) return false;
    for (int32_t k = s->at_capacity; k < cones; ++k) at[k] = -1;
    s->at = at;
    s->at_capacity = cones;
    return true;
}

PfStatus pf_row_slices(const PfWorkspace *ws, int32_t i, PfRowSlices *s)
{
    const int64_t len = pf_ws_row_len(ws, i);
    s->count = 0;
    if (!cover_cones(ws, s) ||
        !grow((void **) &s->cone, &s->cone_capacity, len + 1, sizeof(int32_t)) ||
        !grow((void **) &s->start, &s->start_capacity, len + 2, sizeof(int64_t)) ||
        !grow((void **) &s->slot, &s->slot_capacity, len + 1, sizeof(int32_t)) ||
        !grow((void **) &s->val, &s->val_capacity, len + 1, sizeof(double)))
        return PF_NO_MEMORY;
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    const PfCones *cones = &ws->cones;
    /* count per cone, then place: the slices in the order of their first entry */
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t k = pf_cone_of_col(cones, cols[p]);
        if (k < 0) continue;
        if (s->at[k] < 0)
        {
            s->at[k] = s->count;
            s->cone[s->count] = k;
            s->start[++s->count] = 0;
        }
        ++s->start[s->at[k] + 1];
    }
    s->start[0] = 0;
    for (int32_t t = 0; t < s->count; ++t) s->start[t + 1] += s->start[t];
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t k = pf_cone_of_col(cones, cols[p]);
        if (k < 0) continue;
        const int64_t q = s->start[s->at[k]]++;
        s->slot[q] = cones->col_slot[cols[p]];
        s->val[q] = vals[p];
    }
    for (int32_t t = s->count; t > 0; --t) s->start[t] = s->start[t - 1];
    s->start[0] = 0;
    for (int32_t t = 0; t < s->count; ++t) s->at[s->cone[t]] = -1;
    return PF_OK;
}

PfGeometryWork pf_row_slices_work(PfRowSlices *s, const PfConeShape *cone, int32_t n)
{
    const PfGeometrySize a = pf_geometry_slice_work(cone, n);
    const PfGeometrySize b = pf_geometry_repair_work(cone);
    const int64_t ints = (a.ints > b.ints ? a.ints : b.ints) + 1;
    const int64_t doubles = (a.doubles > b.doubles ? a.doubles : b.doubles) + 1;
    PfGeometryWork work = {NULL, NULL};
    if (grow((void **) &s->ints, &s->int_capacity, ints, sizeof(int32_t)) &&
        grow((void **) &s->doubles, &s->double_capacity, doubles, sizeof(double)))
    {
        work.ints = s->ints;
        work.doubles = s->doubles;
    }
    return work;
}

void pf_row_slices_free(PfRowSlices *s)
{
    free(s->cone);
    free(s->start);
    free(s->slot);
    free(s->val);
    free(s->at);
    free(s->ints);
    free(s->doubles);
    memset(s, 0, sizeof(*s));
}

/* ---- Sets of cones -------------------------------------------------------- */

bool pf_cone_set_add(PfConeSet *set, int32_t cones, int32_t k)
{
    if (cones > set->mark_capacity)
    {
        uint8_t *mark = realloc(set->mark, (size_t) cones);
        if (!mark) return false;
        memset(mark + set->mark_capacity, 0, (size_t) (cones - set->mark_capacity));
        set->mark = mark;
        set->mark_capacity = cones;
    }
    if (set->mark[k]) return true;
    set->mark[k] = 1;
    return pf_int_push(&set->list, k) == PF_OK;
}

void pf_cone_set_clear(PfConeSet *set)
{
    for (int64_t t = 0; t < set->list.count; ++t) set->mark[set->list.data[t]] = 0;
    set->list.count = 0;
}

void pf_cone_set_free(PfConeSet *set)
{
    pf_int_free(&set->list);
    free(set->mark);
    memset(set, 0, sizeof(*set));
}

/* ---- Direct coordinates that leave at zero ------------------------------- */

void pf_record_zero_column(PfTape *tape, const PfWorkspace *ws, int32_t j,
                           int32_t single)
{
    const int64_t len = pf_ws_col_len(ws, j);
    const bool quadratic = ws->Q.rows > 0;
    const double qjj = quadratic ? pf_ws_quad(ws, j, j) : 0.0;
    const int64_t partners = quadratic ? pf_matrix_len(&ws->Q, j) - (qjj != 0.0) : 0;
    const int64_t factor = ws->RT.rows > 0 ? pf_matrix_len(&ws->RT, j) : 0;
    const int64_t affine = pf_ws_col_affine_len(ws, j);
    pf_tape_push(tape, j, ws->c[j]);
    pf_tape_push(tape, (int32_t) len, qjj);
    pf_tape_push(tape, (int32_t) partners, 0.0);
    pf_tape_push(tape, (int32_t) factor, 0.0);
    pf_tape_push(tape, (int32_t) affine, 0.0);
    pf_tape_push(tape, single, single >= 0 ? pf_ws_coef(ws, single, j) : 0.0);
    for (int64_t k = 0; k < len; ++k)
        pf_tape_push(tape, pf_matrix_cols(&ws->AT, j)[k],
                     pf_matrix_vals(&ws->AT, j)[k]);
    for (int64_t k = 0; quadratic && k < pf_matrix_len(&ws->Q, j); ++k)
        if (pf_matrix_cols(&ws->Q, j)[k] != j)
            pf_tape_push(tape, pf_matrix_cols(&ws->Q, j)[k],
                         pf_matrix_vals(&ws->Q, j)[k]);
    for (int64_t k = 0; k < factor; ++k)
        pf_tape_push(tape, pf_matrix_cols(&ws->RT, j)[k],
                     pf_matrix_vals(&ws->RT, j)[k]);
    for (int64_t k = 0; k < affine; ++k)
        pf_tape_push(tape, ws->g_coord[pf_matrix_cols(&ws->GT, j)[k]],
                     pf_matrix_vals(&ws->GT, j)[k]);
}

int64_t pf_decode_zero_column(const PfRecord *record, int64_t at, PfZeroColumn *c)
{
    const int32_t *idx = record->idx + at;
    const double *val = record->val + at;
    c->j = idx[0];
    c->cost = val[0];
    c->rows = idx[1];
    c->qjj = val[1];
    c->partners = idx[2];
    c->factor_rows = idx[3];
    c->affine_rows = idx[4];
    c->single = idx[5];
    c->a_single = val[5];
    int64_t p = 6;
    c->row = idx + p, c->a = val + p, p += c->rows;
    c->partner = idx + p, c->q = val + p, p += c->partners;
    c->factor_row = idx + p, c->r = val + p, p += c->factor_rows;
    c->affine_row = idx + p, c->g = val + p, p += c->affine_rows;
    return at + p;
}

void pf_zero_column_dual(const PfZeroColumn *c, PfRecoverState *s, bool gradient)
{
    double force = 0.0;
    if (gradient)
    {
        force = c->cost; /* x_j = 0: Q_jj x_j adds nothing */
        for (int64_t k = 0; k < c->partners; ++k)
            force += c->q[k] * s->x[c->partner[k]];
        force += pf_factor_gradient(s, c->factor_rows, c->factor_row, c->r);
    }
    force += pf_affine_gradient(s, c->affine_rows, c->affine_row, c->g);
    for (int64_t k = 0; k < c->rows; ++k)
        if (c->row[k] != c->single) force += c->a[k] * s->y[c->row[k]];
    if (c->single >= 0)
    {
        s->y[c->single] = -force / c->a_single;
        s->z[c->j] = 0.0;
    }
    else
        s->z[c->j] = -force;
}

/* ---- Proofs -------------------------------------------------------------- */

PfStatus pf_prove_unbounded_cone(const PfWorkspace *ws, int32_t k)
{
    if (k < 0 || k >= ws->cones.count) return PF_REJECTED;
    return pf_cone_empty(ws, k, NULL) == PF_EMPTY_UNBOUNDED ? PF_UNBOUNDED
                                                            : PF_REJECTED;
}

PfStatus pf_prove_infeasible_affine(const PfWorkspace *ws, int32_t r)
{
    if (r < 0 || r >= ws->G.rows || !pf_ws_affine_live(ws, r) ||
        pf_ws_affine_len(ws, r) > 0)
        return PF_REJECTED;
    const int32_t k = pf_cone_of_row(&ws->cones, r);
    if (k < 0) return PF_REJECTED;
    const PfConeShape shape = pf_cone_shape(ws, k);
    return pf_unit_dual(&shape, ws->cones.row_slot[r]) &&
                   pf_lt(ws->h[r], 0.0, &ws->nm)
               ? PF_INFEASIBLE
               : PF_REJECTED;
}
