/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Support and extent (design §6.8).
 *
 * A slice of a row on a direct cone k, the row's entries in the coordinates of k, is
 * supported below when it lies in K_k*, so that its activity is at least zero on
 * K_k, and above when its negative does. The extent of a row is its activity with
 * the contribution of each cone entry, infinite both ways in the maintained
 * activity, replaced by its slice's: zero on each side where the slice is
 * supported, infinite otherwise. A row without cone entries has its activity as
 * extent, so that decisions without cones are those of the activities, to the bit.
 *
 * The support cache holds, per row of A and of G, the sides refuted so far and its
 * slices, each with its cone and supports, tested in order as far as the questions
 * asked of the row needed, all valid at the coefficient epoch of the row at which
 * they were filled (design §6.3): every change of a row's coefficients, and of the
 * cone membership of one of its columns, advances it, so that a stale row is
 * refilled when it is next read and invalidation costs nothing. Filling is the one
 * write a reader makes; it is idempotent, and the cache answers rules and
 * primitives alike. Every support test goes through cone_geometry.h, on the
 * slice's own coordinates (a PSD slice on the matrix indices it touches); a row
 * whose cone entries all weigh zero in the interior vectors of their cones
 * (sp_geometry_probe, SpConeEntries) is refuted both ways without one, when a side
 * is first asked.
 *
 * Readers ask for slices only when they can decide (design §6.8): the extent
 * readers below test a row's slices only when its box part is finite on the side
 * they read, and the rules check what the box part alone settles before that. */

#ifndef SP_SUPPORT_H
#define SP_SUPPORT_H

#include "cone_geometry.h"
#include "workspace.h"

/* The supports of a slice: SP_SUPPORT_BELOW, SP_SUPPORT_ABOVE and
 * SP_SUPPORT_INTERIOR (cone_geometry.h), and, once sp_support_slices was asked for
 * faces, SP_SUPPORT_FACE when the side it is supported on exposes a coordinate face
 * of its cone (design §7, restrict_cone). */
enum
{
    SP_SUPPORT_FACE = 8
};

typedef struct
{
    int32_t cone;   /* the slice's cone */
    int32_t len;    /* its entries in the row */
    uint32_t flags; /* SP_SUPPORT_* */
} SpSliceInfo;

/* The cache of a workspace with direct cones (ws->support; NULL without). */
struct SpSupport;

struct SpSupport *sp_support_create(void);
void sp_support_free(struct SpSupport *support);

/* What the cache did: the rows whose slices it grouped (once per epoch) and the
 * slices it tested. It keeps no time: a clock read costs about as much as a small
 * test. */
typedef struct
{
    int64_t fills, tests;
} SpSupportStats;

SpSupportStats sp_support_stats(const SpWorkspace *ws);

/* ---- The cache ---------------------------------------------------------- */

/* The cone entries of row i of A, or of row i of G when `affine`, as the
 * workspace maintains them (SpConeEntries). Zero without direct cones. */
static inline int32_t sp_support_entries(const SpWorkspace *ws, bool affine,
                                         int32_t i)
{
    if (!ws->cone_entries) return 0;
    return (affine ? ws->g_cone_entries : ws->cone_entries)[i].entries;
}

/* What the questions asked about row i of A, or of G, at its epoch settled, without
 * a test: bit SP_LOWER set when a slice is not supported below, bit SP_UPPER when
 * one is not supported above. A side so refuted cannot decide anything about the
 * row until its epoch moves. */
unsigned sp_support_refuted(const SpWorkspace *ws, bool affine, int32_t i);

/* The slices of row i of A, or of G, at its epoch, tested when stale: their number,
 * and *slices pointing to them, in the order of their first entry in the row, valid
 * until the next call that fills a row. With `faces`, each supported slice also
 * carries SP_SUPPORT_FACE when it exposes a coordinate face (classified once per
 * epoch, with sp_geometry_face). Zero, and *slices NULL, without cone entries. */
int32_t sp_support_slices(const SpWorkspace *ws, bool affine, int32_t i, bool faces,
                          const SpSliceInfo **slices);

/* Whether every slice of row i of A, or of G, is supported below (`toward`
 * SP_LOWER: its least activity on the cone is zero) or above (SP_UPPER), testing
 * them when stale; true without cone entries. The caller asks only when the answer
 * can decide (design §6.8). */
bool sp_support_supported(const SpWorkspace *ws, bool affine, int32_t i,
                          SpSide toward);

/* Whether `infinite` infinite contributions to the least (`toward` SP_LOWER) or
 * the greatest (SP_UPPER) activity of row i of A, or of G, are exactly its cone
 * entries and each of its slices is supported that way: then the extent on that
 * side is the finite part of the activity. The slices are tested only when the
 * count settles the rest, that is when the box part is finite. */
bool sp_support_covers(const SpWorkspace *ws, bool affine, int32_t i,
                       int32_t infinite, SpSide toward);

/* Whether coordinate r of G has e_r in K_k*, k its affine cone (certified by
 * cone_geometry, in closed form: sp_geometry_unit_dual): the row g_r'x >= -h_r is
 * then valid on its own, the proof (k, e_r) of design §7 (SOC t, RSOC u and v, a
 * PSD diagonal, EXP y and z, POW x and y). False for a row of G that left its cone.
 * Computed each time from its slot: a change of the cone reports the cone, not its
 * rows (design §6.5). */
bool sp_support_unit(const SpWorkspace *ws, int32_t r);

/* ---- Extents ------------------------------------------------------------ */

/* The extreme activity of a row of A, or of G, on the side `toward` with `infinite`
 * infinite contributions and the finite part `finite`: the finite part when there
 * are none, or when they are the row's cone entries, each slice supported that
 * way; infinite otherwise. Without direct cones it is the activity's. */
static inline double sp_extent_side(const SpWorkspace *ws, bool affine, int32_t i,
                                    int32_t infinite, double finite, SpSide toward)
{
    if (infinite == 0 ||
        (ws->support && sp_support_covers(ws, affine, i, infinite, toward)))
        return finite;
    return toward == SP_LOWER ? -SP_INF : SP_INF;
}

/* The least and greatest extent of row i of A (sp_ws_min_activity, with the
 * slices). */
static inline double sp_extent_min(const SpWorkspace *ws, int32_t i)
{
    const SpActivity *act = &ws->act[i];
    return sp_extent_side(ws, false, i, act->inf_min, act->min, SP_LOWER);
}

static inline double sp_extent_max(const SpWorkspace *ws, int32_t i)
{
    const SpActivity *act = &ws->act[i];
    return sp_extent_side(ws, false, i, act->inf_max, act->max, SP_UPPER);
}

/* The extent of row i of A, or of G, over every column but j, whose coefficient is
 * a (sp_ws_min_activity_without, with the slices). Column j is not a coordinate of
 * a direct cone. */
static inline double sp_line_extent_min_without(const SpWorkspace *ws, bool affine,
                                                int32_t i, int32_t j, double a)
{
    const SpContribution part =
        sp_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const SpActivity *act = affine ? &ws->g_act[i] : &ws->act[i];
    return sp_extent_side(ws, affine, i, act->inf_min - part.min_inf,
                          part.min_inf ? act->min : act->min - part.min, SP_LOWER);
}

static inline double sp_line_extent_max_without(const SpWorkspace *ws, bool affine,
                                                int32_t i, int32_t j, double a)
{
    const SpContribution part =
        sp_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const SpActivity *act = affine ? &ws->g_act[i] : &ws->act[i];
    return sp_extent_side(ws, affine, i, act->inf_max - part.max_inf,
                          part.max_inf ? act->max : act->max - part.max, SP_UPPER);
}

static inline double sp_extent_min_without(const SpWorkspace *ws, int32_t i,
                                           int32_t j, double a)
{
    return sp_line_extent_min_without(ws, false, i, j, a);
}

static inline double sp_extent_max_without(const SpWorkspace *ws, int32_t i,
                                           int32_t j, double a)
{
    return sp_line_extent_max_without(ws, false, i, j, a);
}

/* -h_r, the side of row r of G as the row g_r'x >= -h_r (0 - h_r: a zero offset
 * gives the side +0). */
static inline double sp_affine_side(const SpWorkspace *ws, int32_t r)
{
    return 0.0 - ws->h[r];
}

/* The greatest extent of g_r'x, row r of G (its offset h_r apart). */
static inline double sp_affine_extent_max(const SpWorkspace *ws, int32_t r)
{
    const SpActivity *act = &ws->g_act[r];
    return sp_extent_side(ws, true, r, act->inf_max, act->max, SP_UPPER);
}

#endif
