/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "coordinates.h"

#include <stdlib.h>
#include <string.h>

int32_t sp_zero_singleton(const SpWorkspace *ws, int32_t j)
{
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    for (int64_t p = 0; p < sp_ws_col_len(ws, j); ++p)
        if (sp_zero_singleton_row(ws, rows[p])) return rows[p];
    return -1;
}

bool sp_fixing_row(const SpWorkspace *ws, int32_t i, double *value)
{
    if (!sp_ws_row_live(ws, i) || sp_ws_row_len(ws, i) != 1 ||
        ws->row_lo[i] != ws->row_hi[i] || !sp_finite(ws->row_lo[i]))
        return false;
    const double a = sp_matrix_vals(&ws->A, i)[0];
    if (a == 0.0) return false;
    *value = ws->row_lo[i] / a;
    return true;
}

int32_t sp_fixing_singleton(const SpWorkspace *ws, int32_t j, int32_t except)
{
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    double value;
    for (int64_t p = 0; p < sp_ws_col_len(ws, j); ++p)
        if (rows[p] != except && sp_fixing_row(ws, rows[p], &value)) return rows[p];
    return -1;
}

int32_t sp_settle_roles(const SpConeShape *cone, uint8_t *role, int32_t *order)
{
    int32_t kept = 0;
    for (int32_t s = 0; s < cone->dim; ++s) kept += role[s] == SP_ROLE_KEPT;
    *order = 0;
    if (cone->type == SPRUCE_PSD)
        for (int32_t i = 0; i < cone->order; ++i)
            *order += role[sp_geometry_psd_slot(i, i)] == SP_ROLE_KEPT;
    const bool orthant =
        (cone->type == SPRUCE_SOC && kept == 1) ||
        (cone->type == SPRUCE_RSOC && kept == 2) ||
        (cone->type == SPRUCE_PSD && *order == 1) ||
        ((cone->type == SPRUCE_POW || cone->type == SPRUCE_EXP) && kept < 3);
    if (!orthant || kept == 0) return kept;
    for (int32_t s = 0; s < cone->dim; ++s)
        if (role[s] == SP_ROLE_KEPT) role[s] = SP_ROLE_NONNEGATIVE;
    *order = 0;
    return 0;
}

/* The cost of cone k, dense, and whether it is certified in K* (dual) or a
 * direction of K certifies it outside (out). */
static void classify_cost(const SpWorkspace *ws, int32_t k, bool *dual, bool *out)
{
    const SpConeShape shape = sp_cone_shape(ws, k);
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    const SpGeometrySize a = sp_geometry_slice_work(&shape, shape.dim);
    const SpGeometrySize b = sp_geometry_direction_work(&shape);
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
        const SpGeometryWork work = {iw, dw + 2 * shape.dim};
        const SpSlice dense = {shape.dim, NULL, c};
        *dual = sp_geometry_dual(&shape, dense, 1.0, work) != SP_DUAL_UNCERTIFIED;
        *out = !*dual && sp_geometry_direction(&shape, c, x, work);
    }
    free(iw);
    free(dw);
}

/* Index i of a PSD cone with every coordinate of its row and column empty, of cost
 * exactly 0. */
static bool empty_index(const SpWorkspace *ws, const int32_t *coords, int32_t order,
                        int32_t i)
{
    /* the diagonal first: it is in a row or has a cost far more often */
    const int32_t d = coords[sp_geometry_psd_slot(i, i)];
    if (!sp_column_empty(ws, d) || !sp_exact_zero(ws->c[d])) return false;
    for (int32_t j = 0; j < order; ++j)
    {
        const int32_t x = coords[sp_geometry_psd_slot(i, j)];
        if (!sp_column_empty(ws, x) || !sp_exact_zero(ws->c[x])) return false;
    }
    return true;
}

/* Whether slot s of a cone of this shape projects out: a zero-cost empty SOC or
 * RSOC tail coordinate or POW z, or a coordinate of a removable PSD index. */
static bool projects_out(const SpWorkspace *ws, const SpConeShape *shape,
                         const int32_t *coords, const bool *index, int32_t s)
{
    if (shape->type == SPRUCE_PSD)
    {
        int32_t i, j;
        sp_geometry_psd_pair(s, &i, &j);
        return index[i] || index[j];
    }
    return sp_section_slot(shape, s) && sp_column_empty(ws, coords[s]) &&
           sp_exact_zero(ws->c[coords[s]]);
}

SpEmptyKind sp_cone_empty(const SpWorkspace *ws, int32_t k, uint8_t *role)
{
    const SpConeInfo *cone = &ws->cones.cone[k];
    if (!cone->live || cone->affine) return SP_EMPTY_NONE;
    const SpConeShape shape = sp_cone_shape(ws, k);
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    bool all = true;
    for (int32_t s = 0; s < shape.dim && all; ++s)
        all = sp_column_empty(ws, coords[s]);
    if (all)
    {
        bool dual, out;
        classify_cost(ws, k, &dual, &out);
        if (dual || out)
        {
            for (int32_t s = 0; role && s < shape.dim; ++s) role[s] = SP_ROLE_ZERO;
            return dual ? SP_EMPTY_WHOLE : SP_EMPTY_UNBOUNDED;
        }
    }
    bool *index = NULL;
    if (shape.type == SPRUCE_PSD)
    {
        index = malloc((size_t) shape.order * sizeof(bool));
        if (!index) return SP_EMPTY_NONE;
        bool some = false;
        for (int32_t i = 0; i < shape.order; ++i)
            some = (index[i] = empty_index(ws, coords, shape.order, i)) || some;
        if (!some)
        {
            free(index);
            return SP_EMPTY_NONE;
        }
    }
    bool any = false;
    for (int32_t s = 0; s < shape.dim; ++s)
    {
        const bool zero = projects_out(ws, &shape, coords, index, s);
        any = any || zero;
        if (role) role[s] = zero ? SP_ROLE_ZERO : SP_ROLE_KEPT;
    }
    free(index);
    if (!any) return SP_EMPTY_NONE;
    int32_t order;
    if (role) sp_settle_roles(&shape, role, &order);
    return SP_EMPTY_PART;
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
static int32_t direct_blocks(const SpWorkspace *ws, int32_t k, int32_t *block)
{
    const int32_t order = ws->cones.cone[k].order;
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    int32_t components = order;
    for (int32_t i = 1; i < order && components > 1; ++i)
    {
        const int32_t *row = coords + (int64_t) i * (i + 1) / 2;
        int32_t a = root(block, i);
        for (int32_t j = 0; j < i && components > order - i; ++j)
        {
            const int32_t b = root(block, j);
            if (a == b || sp_zero_singleton(ws, row[j]) >= 0) continue;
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
static int32_t affine_blocks(const SpWorkspace *ws, int32_t k, int32_t *block)
{
    const SpCones *c = &ws->cones;
    const int32_t *rows = sp_cone_rows(c, k), n_rows = c->cone[k].n_rows;
    const int32_t order = c->cone[k].order;
    int32_t components = order;
    for (int32_t i = 1, t = 0; i < order && components > 1; ++i)
    {
        const int32_t from = sp_geometry_psd_slot(i, 0);
        int32_t a = root(block, i);
        for (t = sp_cone_row_bound(c, k, t, from);
             t < n_rows && c->row_slot[rows[t]] < from + i && components > order - i;
             ++t)
        {
            if (sp_affine_zero(ws, rows[t])) continue;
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

int32_t sp_psd_blocks(const SpWorkspace *ws, int32_t k, int32_t *block)
{
    const SpConeInfo *cone = &ws->cones.cone[k];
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

bool sp_forcing_box(const SpWorkspace *ws, int32_t i, SpSide side)
{
    if (!sp_ws_row_live(ws, i) || !sp_forcing_side(ws, i, side)) return false;
    if (sp_support_entries(ws, false, i) == sp_ws_row_len(ws, i)) return true;
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    for (int64_t p = 0; p < sp_ws_row_len(ws, i); ++p)
    {
        const int32_t j = cols[p];
        if (sp_cone_of_col(&ws->cones, j) >= 0) continue;
        /* an upper side is met at the least activity: lower bounds of positive
         * entries, upper bounds of negative ones */
        const bool lower = (vals[p] > 0.0) == (side == SP_UPPER);
        if (!sp_exact_zero(lower ? ws->col_lo[j] : ws->col_hi[j])) return false;
    }
    return true;
}

static bool grow(void **data, int64_t *capacity, int64_t need, size_t size)
{
    return sp_grow(data, capacity, need, size) == SP_OK;
}

/* The map from cones to slices, -1 everywhere, covering every cone. */
static bool cover_cones(const SpWorkspace *ws, SpRowSlices *s)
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

SpStatus sp_row_slices(const SpWorkspace *ws, int32_t i, SpRowSlices *s)
{
    const int64_t len = sp_ws_row_len(ws, i);
    s->count = 0;
    if (!cover_cones(ws, s) ||
        !grow((void **) &s->cone, &s->cone_capacity, len + 1, sizeof(int32_t)) ||
        !grow((void **) &s->start, &s->start_capacity, len + 2, sizeof(int64_t)) ||
        !grow((void **) &s->slot, &s->slot_capacity, len + 1, sizeof(int32_t)) ||
        !grow((void **) &s->val, &s->val_capacity, len + 1, sizeof(double)))
        return SP_NO_MEMORY;
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    const SpCones *cones = &ws->cones;
    /* count per cone, then place: the slices in the order of their first entry */
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t k = sp_cone_of_col(cones, cols[p]);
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
        const int32_t k = sp_cone_of_col(cones, cols[p]);
        if (k < 0) continue;
        const int64_t q = s->start[s->at[k]]++;
        s->slot[q] = cones->col_slot[cols[p]];
        s->val[q] = vals[p];
    }
    for (int32_t t = s->count; t > 0; --t) s->start[t] = s->start[t - 1];
    s->start[0] = 0;
    for (int32_t t = 0; t < s->count; ++t) s->at[s->cone[t]] = -1;
    return SP_OK;
}

SpGeometryWork sp_row_slices_work(SpRowSlices *s, const SpConeShape *cone, int32_t n)
{
    const SpGeometrySize a = sp_geometry_slice_work(cone, n);
    const SpGeometrySize b = sp_geometry_repair_work(cone);
    const int64_t ints = (a.ints > b.ints ? a.ints : b.ints) + 1;
    const int64_t doubles = (a.doubles > b.doubles ? a.doubles : b.doubles) + 1;
    SpGeometryWork work = {NULL, NULL};
    if (grow((void **) &s->ints, &s->int_capacity, ints, sizeof(int32_t)) &&
        grow((void **) &s->doubles, &s->double_capacity, doubles, sizeof(double)))
    {
        work.ints = s->ints;
        work.doubles = s->doubles;
    }
    return work;
}

void sp_row_slices_free(SpRowSlices *s)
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

bool sp_cone_set_add(SpConeSet *set, int32_t cones, int32_t k)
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
    return sp_int_push(&set->list, k) == SP_OK;
}

void sp_cone_set_clear(SpConeSet *set)
{
    for (int64_t t = 0; t < set->list.count; ++t) set->mark[set->list.data[t]] = 0;
    set->list.count = 0;
}

void sp_cone_set_free(SpConeSet *set)
{
    sp_int_free(&set->list);
    free(set->mark);
    memset(set, 0, sizeof(*set));
}

/* ---- Direct coordinates that leave at zero ------------------------------- */

void sp_record_zero_column(SpTape *tape, const SpWorkspace *ws, int32_t j,
                           int32_t single)
{
    const int64_t len = sp_ws_col_len(ws, j);
    const bool quadratic = ws->Q.rows > 0;
    const double qjj = quadratic ? sp_ws_quad(ws, j, j) : 0.0;
    const int64_t partners = quadratic ? sp_matrix_len(&ws->Q, j) - (qjj != 0.0) : 0;
    const int64_t factor = ws->RT.rows > 0 ? sp_matrix_len(&ws->RT, j) : 0;
    const int64_t affine = sp_ws_col_affine_len(ws, j);
    sp_tape_push(tape, j, ws->c[j]);
    sp_tape_push(tape, (int32_t) len, qjj);
    sp_tape_push(tape, (int32_t) partners, 0.0);
    sp_tape_push(tape, (int32_t) factor, 0.0);
    sp_tape_push(tape, (int32_t) affine, 0.0);
    sp_tape_push(tape, single, single >= 0 ? sp_ws_coef(ws, single, j) : 0.0);
    for (int64_t k = 0; k < len; ++k)
        sp_tape_push(tape, sp_matrix_cols(&ws->AT, j)[k],
                     sp_matrix_vals(&ws->AT, j)[k]);
    for (int64_t k = 0; quadratic && k < sp_matrix_len(&ws->Q, j); ++k)
        if (sp_matrix_cols(&ws->Q, j)[k] != j)
            sp_tape_push(tape, sp_matrix_cols(&ws->Q, j)[k],
                         sp_matrix_vals(&ws->Q, j)[k]);
    for (int64_t k = 0; k < factor; ++k)
        sp_tape_push(tape, sp_matrix_cols(&ws->RT, j)[k],
                     sp_matrix_vals(&ws->RT, j)[k]);
    for (int64_t k = 0; k < affine; ++k)
        sp_tape_push(tape, ws->g_coord[sp_matrix_cols(&ws->GT, j)[k]],
                     sp_matrix_vals(&ws->GT, j)[k]);
}

int64_t sp_decode_zero_column(const SpRecord *record, int64_t at, SpZeroColumn *c)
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

void sp_zero_column_dual(const SpZeroColumn *c, SpRecoverState *s, bool gradient)
{
    double force = 0.0;
    if (gradient)
    {
        force = c->cost; /* x_j = 0: Q_jj x_j adds nothing */
        for (int64_t k = 0; k < c->partners; ++k)
            force += c->q[k] * s->x[c->partner[k]];
        force += sp_factor_gradient(s, c->factor_rows, c->factor_row, c->r);
    }
    force += sp_affine_gradient(s, c->affine_rows, c->affine_row, c->g);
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

void sp_zero_columns_primal(const SpRecord *record, int64_t at, int32_t count,
                            SpRecoverState *s)
{
    for (int32_t t = 0; t < count; ++t)
    {
        SpZeroColumn c;
        at = sp_decode_zero_column(record, at, &c);
        s->x[c.j] = 0.0;
    }
}

void sp_zero_columns_dual(const SpRecord *record, int64_t at, int32_t count,
                          SpRecoverState *s, bool gradient)
{
    for (int32_t t = 0; t < count; ++t)
    {
        SpZeroColumn c;
        at = sp_decode_zero_column(record, at, &c);
        sp_zero_column_dual(&c, s, gradient);
    }
}

/* ---- Proofs -------------------------------------------------------------- */

SpStatus sp_prove_unbounded_cone(const SpWorkspace *ws, int32_t k)
{
    if (k < 0 || k >= ws->cones.count) return SP_REJECTED;
    return sp_cone_empty(ws, k, NULL) == SP_EMPTY_UNBOUNDED ? SP_UNBOUNDED
                                                            : SP_REJECTED;
}

SpStatus sp_prove_infeasible_affine(const SpWorkspace *ws, int32_t r)
{
    if (r < 0 || r >= ws->G.rows || !sp_ws_affine_live(ws, r) ||
        sp_ws_affine_len(ws, r) > 0)
        return SP_REJECTED;
    const int32_t k = sp_cone_of_row(&ws->cones, r);
    if (k < 0) return SP_REJECTED;
    const SpConeShape shape = sp_cone_shape(ws, k);
    return sp_geometry_unit_dual(&shape, ws->cones.row_slot[r]) &&
                   sp_lt(ws->h[r], 0.0, &ws->nm)
               ? SP_INFEASIBLE
               : SP_REJECTED;
}
