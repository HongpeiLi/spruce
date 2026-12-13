/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Cone coordinates that leave the problem (design §7, restrict_cone and split_cone).
 *
 * The exact tests that prove a coordinate zero or empty, which the conic rules ask
 * and the primitives ask again when they commit: every zero they read goes through
 * pf_exact_zero (design §11). And the record of a direct coordinate that leaves at
 * zero: its column as fix records it, from which recovery takes its normal by
 * stationarity, and, when a row of one entry held it at zero, that row, which goes
 * with it and takes the coordinate's gradient instead. */

#ifndef PF_COORDINATES_H
#define PF_COORDINATES_H

#include "core/cone_geometry.h"
#include "primitives.h"

/* The geometry's view of cone k. */
static inline PfConeShape pf_cone_shape(const PfWorkspace *ws, int32_t k)
{
    const PfConeInfo *cone = &ws->cones.cone[k];
    const PfConeShape shape = {cone->type, cone->dim, cone->order, cone->alpha};
    return shape;
}

/* Whether column j has no entry in A, Q, R or G. */
static inline bool pf_column_empty(const PfWorkspace *ws, int32_t j)
{
    return pf_ws_col_len(ws, j) == 0 &&
           (ws->Q.rows == 0 || pf_matrix_len(&ws->Q, j) == 0) &&
           (ws->RT.rows == 0 || pf_matrix_len(&ws->RT, j) == 0) &&
           pf_ws_col_affine_len(ws, j) == 0;
}

/* The face an EXPOSED proof would reduce cone k to, checked as restrict_cone does
 * (restrict_cone.c); PF_FACE_NONE when it proves none. A rule asks before it plans
 * rows together. */
PfFaceKind pf_exposed_face(const PfWorkspace *ws, int32_t k,
                           const PfConeProof *proof);

/* Whether row r of G is identically zero: no entry and h_r exactly 0. */
static inline bool pf_affine_zero(const PfWorkspace *ws, int32_t r)
{
    return pf_ws_affine_len(ws, r) == 0 && pf_exact_zero(ws->h[r]);
}

/* Whether row i of A holds its column at zero: one entry, sides exactly 0. */
static inline bool pf_zero_singleton_row(const PfWorkspace *ws, int32_t i)
{
    return pf_ws_row_live(ws, i) && pf_ws_row_len(ws, i) == 1 &&
           pf_exact_zero(ws->row_lo[i]) && pf_exact_zero(ws->row_hi[i]);
}

/* A row of column j that holds it at zero (pf_zero_singleton_row); -1 when none. */
int32_t pf_zero_singleton(const PfWorkspace *ws, int32_t j);

/* Whether the zero section of slot s is a cone of one coordinate less (design §7,
 * SECTION): an SOC or RSOC tail coordinate, or POW z, which leaves x, y >= 0. */
static inline bool pf_section_slot(const PfConeShape *cone, int32_t s)
{
    switch (cone->type)
    {
        case PREFOS_SOC:
            return s >= 1;
        case PREFOS_RSOC:
            return s >= 2;
        case PREFOS_POW:
            return s == 2;
        default:
            return false;
    }
}

/* Whether e_s lies in K*, certified (SOC t, RSOC u and v, a PSD diagonal, EXP y and
 * z, POW x and y). */
bool pf_unit_dual(const PfConeShape *cone, int32_t s);

/* Roles of the coordinates of a cone after those of `role` marked PF_ROLE_ZERO or
 * signed leave it: when what is left is an orthant (an SOC of dimension 1, an RSOC
 * of dimension 2, a PSD cone of order 1, POW without z), its coordinates leave as
 * nonnegative ones too. Returns the number kept; `order` receives the order of the
 * PSD cone left (0 for none). */
int32_t pf_settle_roles(const PfConeShape *cone, uint8_t *role, int32_t *order);

/* EMPTY (design §7, §8): the coordinates of direct cone k whose columns are empty
 * (pf_column_empty). */
typedef enum
{
    PF_EMPTY_NONE = 0,
    PF_EMPTY_PART,     /* zero-cost empty coordinates project out (role ZERO) */
    PF_EMPTY_WHOLE,    /* every coordinate empty, the cost certified in K* */
    PF_EMPTY_UNBOUNDED /* every coordinate empty, the cost certified outside K* */
} PfEmptyKind;

/* Classifies cone k; with `role` (dim entries), also the roles of an EMPTY
 * restriction, pf_settle_roles applied. */
PfEmptyKind pf_cone_empty(const PfWorkspace *ws, int32_t k, uint8_t *role);

/* Whether coordinate x of a cone, a column (direct) or a row of G (affine), is
 * structurally zero (design §7, split_cone): a row of G identically zero, or a
 * column with a row of one entry and sides exactly 0. */
static inline bool pf_structural_zero(const PfWorkspace *ws, bool affine, int32_t x)
{
    return affine ? pf_affine_zero(ws, x) : pf_zero_singleton(ws, x) >= 0;
}

/* The blocks of PSD cone k (design §7, split_cone): the components of the graph on
 * its matrix indices whose edges are its off-diagonal coordinates that are not
 * structurally zero. Returns their number, or 1 as soon as they are known to be
 * one; block[i] (order entries) receives the block of index i, the blocks numbered
 * by their least index. A coordinate is tested only when it would join two
 * components, and a row of the triangle is left once its index and those before it
 * are one component. */
int32_t pf_psd_blocks(const PfWorkspace *ws, int32_t k, int32_t *block);

/* ---- Forcing rows (EXPOSED) ---------------------------------------------- */

/* Whether side `side` of live row i can be forcing, in constant time: it is exactly
 * 0, and the activity toward it has no infinite contribution but the cone entries,
 * as a box column at 0 there gives none. */
static inline bool pf_forcing_side(const PfWorkspace *ws, int32_t i, PfSide side)
{
    const bool upper = side == PF_UPPER;
    return pf_exact_zero(upper ? ws->row_hi[i] : ws->row_lo[i]) &&
           (upper ? ws->act[i].inf_min : ws->act[i].inf_max) ==
               pf_support_entries(ws, false, i);
}

/* Whether side `side` of row i is exactly 0 and every column of the row outside the
 * direct cones takes, at the row's extreme toward that side, a bound exactly 0: the
 * lower bound of a positive entry for an upper side, and so on (design §7,
 * EXPOSED). Meeting the side then puts each such column at that bound. */
bool pf_forcing_box(const PfWorkspace *ws, int32_t i, PfSide side);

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
} PfRowSlices;

/* Groups the entries of row i; PF_NO_MEMORY when the arrays cannot grow. */
PfStatus pf_row_slices(const PfWorkspace *ws, int32_t i, PfRowSlices *s);

/* Slice t as the geometry takes it. */
static inline PfSlice pf_row_slice(const PfRowSlices *s, int32_t t)
{
    const PfSlice slice = {(int32_t) (s->start[t + 1] - s->start[t]),
                           s->slot + s->start[t], s->val + s->start[t]};
    return slice;
}

/* Scratch for the geometry of a slice of n entries on a cone of this shape (and
 * for its repair when `repair`); ints NULL when memory runs out. */
PfGeometryWork pf_row_slices_work(PfRowSlices *s, const PfConeShape *cone,
                                  int32_t n);

void pf_row_slices_free(PfRowSlices *s);

/* ---- Sets of cones -------------------------------------------------------- */

/* Distinct cones, gathered in the order they are added: a mark per cone, which the
 * rules keep from run to run, so that gathering costs a constant per candidate
 * and nothing is sorted. */
typedef struct
{
    PfIntVec list;
    uint8_t *mark;
    int32_t mark_capacity;
} PfConeSet;

/* Adds cone k unless it is in; false when memory runs out. */
bool pf_cone_set_add(PfConeSet *set, int32_t cones, int32_t k);

/* Whether cone k is in the set: one read, so that a loop over candidates skips the
 * coordinates of the cones it has met (a split or restriction reports them all). */
static inline bool pf_cone_set_has(const PfConeSet *set, int32_t k)
{
    return k < set->mark_capacity && set->mark[k];
}

/* Empties the set (its marks), keeping its storage. */
void pf_cone_set_clear(PfConeSet *set);

void pf_cone_set_free(PfConeSet *set);

/* ---- Direct coordinates that leave at zero ------------------------------- */

/* Appends to the open record the column of x_j (design §7, the record of fix) and
 * the row of one entry, `single`, that goes with it (-1: none):
 *
 *   (j, c_j) (rows, Q_jj) (partners, 0) (factor rows, 0) (rows of G, 0)
 *   (single, its coefficient) (i, a_ij)... (k, Q_jk)... (t, R_tj)... (t, G_tj)... */
void pf_record_zero_column(PfTape *tape, const PfWorkspace *ws, int32_t j,
                           int32_t single);

typedef struct
{
    int32_t j, single;
    double cost, qjj, a_single;
    int64_t rows, partners, factor_rows, affine_rows;
    const int32_t *row, *partner, *factor_row, *affine_row;
    const double *a, *q, *r, *g;
} PfZeroColumn;

/* Decodes the column that starts at entry `at` of the record; returns the entry
 * after it. */
int64_t pf_decode_zero_column(const PfRecord *record, int64_t at, PfZeroColumn *c);

/* Its normal at the record's stage, x_j = 0: z_j from stationarity, the gradient
 * included when `gradient` (DUAL) and left out for a certificate (FARKAS). With a
 * row of one entry, that row takes the force instead and z_j = 0 (design §7,
 * SECTION and split_cone). */
void pf_zero_column_dual(const PfZeroColumn *c, PfRecoverState *s, bool gradient);

#endif
