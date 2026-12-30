/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The sums that compare the lines of a refinement (equitable.c), and the passes over
 * all lines that take part, in parts on the workspace's pool. */

#include "equitable_internal.h"

/* ---- Own data ----------------------------------------------------------- */

static uint64_t bits_of(double x)
{
    uint64_t bits;
    x += 0.0; /* -0 becomes +0 */
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

/* A number that stands for up to four values in their order. */
static uint64_t data_name(const uint64_t *values, int32_t count)
{
    static const uint64_t odd[4] = {0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full,
                                    0x165667b19e3779f9ull, 0xd6e8feb86659fd93ull};
    uint64_t h = 0;
    for (int32_t k = 0; k < count; ++k)
        h += (values[k] ^ (values[k] >> 32)) * odd[k];
    return sp_mod_scramble(h);
}

/* The sum of line i of M over lines that each stand alone, the rows of R or of G. */
static uint64_t alone_sum(const SpMatrix *M, int32_t i, uint32_t kind)
{
    const int32_t *cols = sp_matrix_cols(M, i);
    const double *vals = sp_matrix_vals(M, i);
    uint64_t sum = 0;
    for (int64_t k = 0; k < sp_matrix_len(M, i); ++k)
        sum = sp_mod_add(sum, sp_mod_mul(sp_mod_name(kind, (uint32_t) cols[k]),
                                         sp_mod_double(vals[k])));
    return sum;
}

static uint64_t own_row(const SpWorkspace *ws, int32_t i)
{
    const uint64_t sides[2] = {bits_of(ws->row_lo[i]), bits_of(ws->row_hi[i])};
    return data_name(sides, 2);
}

static uint64_t own_col(const SpWorkspace *ws, int32_t j)
{
    const uint64_t data[3] = {bits_of(ws->col_lo[j]), bits_of(ws->col_hi[j]),
                              bits_of(ws->c[j])};
    uint64_t own = data_name(data, 3);
    if (ws->col_tag[j] & SP_COL_IN_R)
        own = sp_mod_add(own, alone_sum(&ws->RT, j, NAME_R));
    if (ws->col_tag[j] & SP_COL_IN_G)
        own = sp_mod_add(own, alone_sum(&ws->GT, j, NAME_G));
    return own;
}

/* Whether coordinate j of a direct cone is in no term: most coordinates of a large
 * cone are, and there is nothing to say of them. */
static bool in_no_term(const SpWorkspace *ws, int32_t j)
{
    return sp_ws_col_len(ws, j) == 0 && sp_exact_zero(ws->c[j]) &&
           !(ws->col_tag[j] & (SP_COL_IN_Q | SP_COL_IN_R | SP_COL_IN_G));
}

/* The own data of cone k and of its coordinates, by their slots, whose names the
 * coordinates get. */
static uint64_t own_cone(const Refinement *r, int32_t k)
{
    const SpWorkspace *ws = r->ws;
    const SpConeInfo *cone = &ws->cones.cone[k];
    const uint64_t shape[4] = {(uint64_t) cone->type, (uint64_t) cone->dim,
                               (uint64_t) cone->order, bits_of(cone->alpha)};
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    uint64_t own = data_name(shape, 4);
    for (int32_t s = 0; s < cone->dim; ++s)
    {
        const int32_t j = coords[s];
        if (in_no_term(ws, j)) continue;
        const uint64_t slot = sp_mod_name(NAME_SLOT, (uint32_t) s);
        r->cols.own[j] = slot;
        own = sp_mod_add(own, sp_mod_mul(slot, own_col(ws, j)));
        /* a coordinate that may not join another keeps its cone from it */
        if (!sp_quad_dominant(ws, j))
            own = sp_mod_add(own, sp_mod_name(NAME_ALONE + NAME_COL, (uint32_t) j));
    }
    return own;
}

static uint64_t own_of(const Refinement *r, uint32_t kind, int32_t v)
{
    return kind == NAME_ROW   ? own_row(r->ws, v)
           : kind == NAME_COL ? own_col(r->ws, v)
                              : own_cone(r, v);
}

/* ---- Sums --------------------------------------------------------------- */

/* `sum` and that of line i of M: its entries by the names of the lines they are
 * in. */
static uint64_t line_sum(const SpMatrix *M, int32_t i, const Side *of, uint64_t sum)
{
    const int32_t *cols = sp_matrix_cols(M, i);
    const double *vals = sp_matrix_vals(M, i);
    const int64_t length = sp_matrix_len(M, i);
    SpModSum total = sp_mod_sum(sum);
    for (int64_t k = 0; k < length; ++k)
        sp_mod_sum_add(&total, name_of(of, cols[k]), sp_mod_double(vals[k]));
    return sp_mod_sum_value(&total);
}

/* `sum` and that of column j's entries in A and Q. */
static uint64_t col_sum(const Refinement *r, int32_t j, uint64_t sum)
{
    if (r->ws->col_tag[j] & SP_COL_IN_Q) sum = line_sum(&r->ws->Q, j, &r->cols, sum);
    return line_sum(&r->ws->AT, j, &r->rows, sum);
}

/* The sum of line v of x, its own data included. */
static uint64_t sum_of(const Refinement *r, const Side *x, int32_t v)
{
    const SpWorkspace *ws = r->ws;
    if (x->kind == NAME_ROW) return line_sum(&ws->A, v, &r->cols, x->own[v]);
    if (x->kind == NAME_COL) return col_sum(r, v, x->own[v]);
    const int32_t *coords = sp_cone_coords(&ws->cones, v);
    SpModSum sum = sp_mod_sum(x->own[v]);
    for (int32_t s = 0; s < ws->cones.cone[v].dim; ++s)
    {
        const uint64_t slot = r->cols.own[coords[s]];
        if (slot) sp_mod_sum_add(&sum, slot, col_sum(r, coords[s], 0));
    }
    return sp_mod_sum_value(&sum);
}

/* The name a sum makes; never 0. */
static uint64_t name_from(uint64_t sum)
{
    const uint64_t name = sp_mod_scramble(sum);
    return name ? name : 1;
}

void sp_equitable_name_coords(const Refinement *r, int32_t k)
{
    const int32_t *coords = sp_cone_coords(&r->ws->cones, k);
    const uint64_t cone = r->cones.name[k], *slot = r->cols.own;
    for (int32_t s = 0; s < r->ws->cones.cone[k].dim; ++s)
        if (slot[coords[s]])
            r->cols.name[coords[s]] = sp_mod_mul(cone, slot[coords[s]]);
}

/* ---- Passes over the lines that take part ------------------------------- */

typedef enum
{
    PASS_OWN,  /* their own data, and names made of them */
    PASS_NAME, /* the names their sums make */
    PASS_MAKE, /* the same, beside the names they have */
    PASS_TAKE, /* those taken */
    PASS_SUM   /* the sums of the open ones */
} PassKind;

typedef struct
{
    const Refinement *r;
    Side *x;
    PassKind kind;
} Pass;

static void pass_part(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    (void) part;
    (void) worker;
    const Pass *p = context;
    Side *x = p->x;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t v = x->part.data[k];
        if (p->kind == PASS_OWN)
        {
            x->own[v] = own_of(p->r, x->kind, v);
            x->name[v] = name_from(x->own[v]);
        }
        else if (p->kind == PASS_NAME)
            x->name[v] = name_from(sum_of(p->r, x, v));
        else if (p->kind == PASS_MAKE)
            x->seat[v].sum = name_from(sum_of(p->r, x, v));
        else if (p->kind == PASS_TAKE)
        {
            x->name[v] = x->seat[v].sum;
            if (x->kind == NAME_CONE) sp_equitable_name_coords(p->r, v);
        }
        else if (x->seat[v].cls)
            x->seat[v].sum = sum_of(p->r, x, v);
    }
}

/* A line weighs as much as about four entries, as the rules' loops take it, and a
 * cone as much as its coordinates, whose slots the cones hold one after the other.
 */
static int64_t pass_weight(const void *data, int64_t i)
{
    const Pass *p = data;
    const SpCones *c = &p->r->ws->cones;
    const SpIntVec *part = &p->x->part;
    if (p->x->kind != NAME_CONE) return 4 * i;
    return 4 * (i < part->count ? c->cone[part->data[i]].first : c->slots);
}

static void pass(const Refinement *r, Side *x, PassKind kind)
{
    SpRanges ranges;
    Pass p = {r, x, kind};
    sp_pool_ranges(r->ws->pool, &ranges, x->part.count, pass_weight, &p, 0);
    sp_pool_for(r->ws->pool, &ranges, pass_part, &p);
}

void sp_equitable_own(const Refinement *r, Side *x)
{
    pass(r, x, PASS_OWN);
}

/* The names are taken at once but where the sums of others read them, those of the
 * columns of Q and, through them and their coordinates, of cones. */
void sp_equitable_round(const Refinement *r, Side *x)
{
    if (x->kind == NAME_ROW || (x->kind == NAME_COL && r->ws->Q.rows == 0))
    {
        pass(r, x, PASS_NAME);
        return;
    }
    pass(r, x, PASS_MAKE);
    pass(r, x, PASS_TAKE);
}

void sp_equitable_sums(const Refinement *r, Side *x)
{
    pass(r, x, PASS_SUM);
}
