/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Cone coordinates that leave the problem (restrict_cone and split_cone).
 *
 * The exact tests that prove a coordinate zero or empty, which the conic rules ask
 * and the primitives ask again when they commit: every zero they read goes through
 * sp_exact_zero, so that the faces they prove hold exactly. And the record of a
 * direct coordinate that leaves at zero: its column as fix records it, from which
 * recovery takes its normal by stationarity, and, when a row of one entry held it at
 * zero, that row, which goes with it and takes the coordinate's gradient instead. */

#ifndef SP_COORDINATES_H
#define SP_COORDINATES_H

#include "core/cone_geometry.h"
#include "primitives.h"

/* The geometry's view of cone k. */
static inline SpConeShape sp_cone_shape(const SpWorkspace *ws, int32_t k)
{
    const SpConeInfo *cone = &ws->cones.cone[k];
    const SpConeShape shape = {cone->type, cone->dim, cone->order, cone->alpha};
    return shape;
}

/* Whether column j has no entry in A, Q, R or G. */
static inline bool sp_column_empty(const SpWorkspace *ws, int32_t j)
{
    return sp_ws_col_len(ws, j) == 0 &&
           (ws->Q.rows == 0 || sp_matrix_len(&ws->Q, j) == 0) &&
           (ws->RT.rows == 0 || sp_matrix_len(&ws->RT, j) == 0) &&
           sp_ws_col_affine_len(ws, j) == 0;
}

/* The face an EXPOSED proof would reduce cone k to, checked as restrict_cone does
 * (restrict_cone.c); SP_FACE_NONE when it proves none. A rule asks before it plans
 * rows together. */
SpFaceKind sp_exposed_face(const SpWorkspace *ws, int32_t k,
                           const SpConeProof *proof);

/* Whether row r of G is identically zero: no entry and h_r exactly 0. */
static inline bool sp_affine_zero(const SpWorkspace *ws, int32_t r)
{
    return sp_ws_affine_len(ws, r) == 0 && sp_exact_zero(ws->h[r]);
}

/* Whether row i of A holds its column at zero: one entry, sides exactly 0. */
static inline bool sp_zero_singleton_row(const SpWorkspace *ws, int32_t i)
{
    return sp_ws_row_live(ws, i) && sp_ws_row_len(ws, i) == 1 &&
           sp_exact_zero(ws->row_lo[i]) && sp_exact_zero(ws->row_hi[i]);
}

/* A row of column j that holds it at zero (sp_zero_singleton_row); -1 when none. */
int32_t sp_zero_singleton(const SpWorkspace *ws, int32_t j);

/* Whether column j may leave through an expression in other columns written into
 * its rows and the cost alone (restrict_kernel): infinite bounds, no entry in Q, R
 * or G. */
static inline bool sp_may_leave(const SpWorkspace *ws, int32_t j)
{
    return !sp_finite(ws->col_lo[j]) && !sp_finite(ws->col_hi[j]) &&
           !(ws->col_tag[j] & (SP_COL_IN_Q | SP_COL_IN_R | SP_COL_IN_G));
}

/* Whether row i is a live equality of one entry with a finite side: it fixes its
 * column at *value, the side over the entry. */
bool sp_fixing_row(const SpWorkspace *ws, int32_t i, double *value);

/* The first such row of column j, in the column's order, other than row `except`: it
 * makes c_j x_j a constant (restrict_kernel); -1 when none. */
int32_t sp_fixing_singleton(const SpWorkspace *ws, int32_t j, int32_t except);

/* Whether the zero section of slot s is a cone of one coordinate less (SECTION): an
 * SOC or RSOC tail coordinate, or POW z, which leaves x, y >= 0. */
static inline bool sp_section_slot(const SpConeShape *cone, int32_t s)
{
    switch (cone->type)
    {
        case SPRUCE_SOC:
            return s >= 1;
        case SPRUCE_RSOC:
            return s >= 2;
        case SPRUCE_POW:
            return s == 2;
        default:
            return false;
    }
}

/* Roles of the coordinates of a cone after those of `role` marked SP_ROLE_ZERO or
 * signed leave it: when what is left is an orthant (an SOC of dimension 1, an RSOC
 * of dimension 2, a PSD cone of order 1, POW without z), its coordinates leave as
 * nonnegative ones too. Returns the number kept; `order` receives the order of the
 * PSD cone left (0 for none). */
int32_t sp_settle_roles(const SpConeShape *cone, uint8_t *role, int32_t *order);

/* EMPTY: the coordinates of direct cone k whose columns are empty
 * (sp_column_empty). */
typedef enum
{
    SP_EMPTY_NONE = 0,
    SP_EMPTY_PART,     /* zero-cost empty coordinates project out (role ZERO) */
    SP_EMPTY_WHOLE,    /* every coordinate empty, the cost certified in K* */
    SP_EMPTY_UNBOUNDED /* every coordinate empty, the cost certified outside K* */
} SpEmptyKind;

/* Classifies cone k; with `role` (dim entries), also the roles of an EMPTY
 * restriction, sp_settle_roles applied. */
SpEmptyKind sp_cone_empty(const SpWorkspace *ws, int32_t k, uint8_t *role);

/* The blocks of PSD cone k (split_cone): the components of the graph on its matrix
 * indices whose edges are its off-diagonal coordinates that are not structurally
 * zero. Returns their number, or 1 as soon as they are known to be one; block[i]
 * (order entries) receives the block of index i, the blocks numbered by their least
 * index. A direct cone tests a column only when it would join two components, and
 * leaves a row of the triangle once its index and those before it are one component;
 * an affine cone walks its rows of G alone. */
int32_t sp_psd_blocks(const SpWorkspace *ws, int32_t k, int32_t *block);

/* ---- Forcing rows (EXPOSED) ---------------------------------------------- */

/* Whether side `side` of live row i can be forcing, in constant time: it is exactly
 * 0, and the activity toward it has no infinite contribution but the cone entries,
 * as a box column at 0 there gives none. */
static inline bool sp_forcing_side(const SpWorkspace *ws, int32_t i, SpSide side)
{
    const bool upper = side == SP_UPPER;
    return sp_exact_zero(upper ? ws->row_hi[i] : ws->row_lo[i]) &&
           (upper ? ws->act[i].inf_min : ws->act[i].inf_max) ==
               sp_support_entries(ws, false, i);
}

/* Whether side `side` of row i is exactly 0 and every column of the row outside the
 * direct cones takes, at the row's extreme toward that side, a bound exactly 0: the
 * lower bound of a positive entry for an upper side, and so on (EXPOSED). Meeting
 * the side then puts each such column at that bound. */
bool sp_forcing_box(const SpWorkspace *ws, int32_t i, SpSide side);

/* The entries of a row of A on direct cones, grouped by cone: slice t lies on cone
 * cone[t], entries start[t] .. start[t + 1] of slot and val, slots of that cone.
 * The arrays and the geometry's scratch are kept from call to call. */
typedef struct
{
    int32_t count;
    int32_t *cone;
    int64_t *start;
    int32_t *slot;
    double *val;
    int64_t cone_capacity, start_capacity, slot_capacity, val_capacity;
    int32_t *at; /* per cone: its slice while filling, -1 otherwise */
    int32_t at_capacity;
    int32_t *ints;
    double *doubles;
    int64_t int_capacity, double_capacity;
} SpRowSlices;

/* Groups the entries of row i; SP_NO_MEMORY when the arrays cannot grow. */
SpStatus sp_row_slices(const SpWorkspace *ws, int32_t i, SpRowSlices *s);

/* Slice t as the geometry takes it. */
static inline SpSlice sp_row_slice(const SpRowSlices *s, int32_t t)
{
    const SpSlice slice = {(int32_t) (s->start[t + 1] - s->start[t]),
                           s->slot + s->start[t], s->val + s->start[t]};
    return slice;
}

/* Scratch for the geometry of a slice of n entries on a cone of this shape, and for
 * its repair; ints NULL when memory runs out. */
SpGeometryWork sp_row_slices_work(SpRowSlices *s, const SpConeShape *cone,
                                  int32_t n);

void sp_row_slices_free(SpRowSlices *s);

/* ---- Sets of cones -------------------------------------------------------- */

/* Distinct cones, gathered in the order they are added: a mark per cone, which the
 * rules keep from run to run, so that gathering costs a constant per candidate
 * and nothing is sorted. */
typedef struct
{
    SpIntVec list;
    uint8_t *mark;
    int32_t mark_capacity;
} SpConeSet;

/* Adds cone k unless it is in; false when memory runs out. */
bool sp_cone_set_add(SpConeSet *set, int32_t cones, int32_t k);

/* Whether cone k is in the set: one read, so that a loop over candidates skips the
 * coordinates of the cones it has met (a split or restriction reports them all). */
static inline bool sp_cone_set_has(const SpConeSet *set, int32_t k)
{
    return k < set->mark_capacity && set->mark[k];
}

/* Empties the set (its marks), keeping its storage. */
void sp_cone_set_clear(SpConeSet *set);

void sp_cone_set_free(SpConeSet *set);

/* ---- Direct coordinates that leave at zero ------------------------------- */

/* Appends to the open record the column of x_j, as fix records it, and the row of
 * one entry, `single`, that goes with it (-1: none):
 *
 *   (j, c_j) (rows, Q_jj) (partners, 0) (factor rows, 0) (rows of G, 0)
 *   (single, its coefficient) (i, a_ij)... (k, Q_jk)... (t, R_tj)... (r, G_tj)...
 *
 * r an input coordinate of G. */
void sp_record_zero_column(SpTape *tape, const SpWorkspace *ws, int32_t j,
                           int32_t single);

typedef struct
{
    int32_t j, single;
    double cost, qjj, a_single;
    int64_t rows, partners, factor_rows, affine_rows;
    const int32_t *row, *partner, *factor_row, *affine_row;
    const double *a, *q, *r, *g;
} SpZeroColumn;

/* Decodes the column that starts at entry `at` of the record; returns the entry
 * after it. */
int64_t sp_decode_zero_column(const SpRecord *record, int64_t at, SpZeroColumn *c);

/* Its normal at the record's stage, x_j = 0: z_j from stationarity, the gradient
 * included when `gradient` (DUAL) and left out for a certificate (FARKAS). With a
 * row of one entry, that row takes the force instead and z_j = 0, so that the
 * coordinate leaves no multiplier in its cone (SECTION and split_cone). */
void sp_zero_column_dual(const SpZeroColumn *c, SpRecoverState *s, bool gradient);

/* The `count` columns that start at entry `at` of the record: x_j = 0 for each
 * (PRIMAL and RAY), or each one's normal (sp_zero_column_dual), in record order. */
void sp_zero_columns_primal(const SpRecord *record, int64_t at, int32_t count,
                            SpRecoverState *s);
void sp_zero_columns_dual(const SpRecord *record, int64_t at, int32_t count,
                          SpRecoverState *s, bool gradient);

#endif
