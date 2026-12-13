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
 * The support cache holds, per row of A and of G, the number of its cone entries
 * and its slices, each with its cone and supports, tested in order as far as the
 * questions asked of the row needed, and all valid at the coefficient epoch
 * of the row at which they were filled (design §6.3): every change of a row's
 * coefficients, and of the cone membership of one of its columns, advances it, so
 * that a stale row is refilled when it is next read and invalidation costs
 * nothing. Filling is the one write a reader makes; it is idempotent, and the
 * cache answers rules and primitives alike. Every support test goes through
 * cone_geometry.h, on the slice's own coordinates (a PSD slice on the matrix
 * indices it touches).
 *
 * Readers ask for slices only when they can decide (design §6.8): the extent
 * readers below test a row's slices only when its box part is finite on the side
 * they read, and the rules check what the box part alone settles before that. */

#ifndef PF_SUPPORT_H
#define PF_SUPPORT_H

#include "cone_geometry.h"
#include "workspace.h"

/* The supports of a slice: PF_SUPPORT_BELOW, PF_SUPPORT_ABOVE and
 * PF_SUPPORT_INTERIOR (cone_geometry.h), and, once pf_support_slices was asked for
 * faces, PF_SUPPORT_FACE when the side it is supported on exposes a coordinate face
 * of its cone (design §7, restrict_cone). */
enum
{
    PF_SUPPORT_FACE = 8
};

typedef struct
{
    int32_t cone;   /* the slice's cone */
    int32_t len;    /* its entries in the row */
    uint32_t flags; /* PF_SUPPORT_* */
} PfSliceInfo;

/* The cache of a workspace with direct cones (ws->support; NULL without). */
struct PfSupport;

struct PfSupport *pf_support_create(void);
void pf_support_free(struct PfSupport *support);

/* What the cache did: the rows whose slices it grouped (once per epoch) and the
 * slices it tested. It keeps no time: a clock read costs about as much as a small
 * test. */
typedef struct
{
    int64_t fills, tests;
} PfSupportStats;

PfSupportStats pf_support_stats(const PfWorkspace *ws);

/* ---- The cache ---------------------------------------------------------- */

/* The cone entries of row i of A, or of row i of G when `affine`, when it has at
 * least `least` of them (any number when least <= 0): counted at the row's epoch,
 * without a test. Fewer otherwise, and then perhaps not their number: the count
 * stops once fewer is certain, and is kept only when it completes. Zero without
 * direct cones. */
int32_t pf_support_entries(const PfWorkspace *ws, bool affine, int32_t i,
                           int32_t least);

/* The cone entries of row i of A, or of G (pf_support_entries with `least`), and
 * through `refuted` what the cache already settles at the row's epoch without a
 * test: bit PF_LOWER set when a tested slice is not supported below, bit PF_UPPER
 * when one is not supported above. A side so refuted cannot decide anything about
 * the row until its epoch moves. */
int32_t pf_support_known(const PfWorkspace *ws, bool affine, int32_t i,
                         int32_t least, unsigned *refuted);

/* The slices of row i of A, or of G, at its epoch, tested when stale: their number,
 * and *slices pointing to them, in the order of their first entry in the row, valid
 * until the next call that fills a row. With `faces`, each supported slice also
 * carries PF_SUPPORT_FACE when it exposes a coordinate face (classified once per
 * epoch, with pf_geometry_face). Zero, and *slices NULL, without cone entries. */
int32_t pf_support_slices(const PfWorkspace *ws, bool affine, int32_t i, bool faces,
                          const PfSliceInfo **slices);

/* Whether every slice of row i of A, or of G, is supported below (`toward`
 * PF_LOWER: its least activity on the cone is zero) or above (PF_UPPER), testing
 * them when stale; true without cone entries. The caller asks only when the answer
 * can decide (design §6.8). */
bool pf_support_supported(const PfWorkspace *ws, bool affine, int32_t i,
                          PfSide toward);

/* Whether `infinite` infinite contributions to the least (`toward` PF_LOWER) or
 * the greatest (PF_UPPER) activity of row i of A, or of G, are exactly its cone
 * entries and each of its slices is supported that way: then the extent on that
 * side is the finite part of the activity. The slices are tested only when the
 * count settles the rest, that is when the box part is finite. */
bool pf_support_covers(const PfWorkspace *ws, bool affine, int32_t i,
                       int32_t infinite, PfSide toward);

/* Whether coordinate r of G has e_r in K_k*, k its affine cone (certified by
 * cone_geometry): the row g_r'x >= -h_r is then valid on its own, the proof (k,
 * e_r) of design §7 (SOC t, RSOC u and v, a PSD diagonal, EXP y and z, POW x and
 * y). False for a row of G that left its cone. Kept in the cache at the row's
 * epoch, which a change of its cone advances; computed each time, a test of one
 * entry, without direct cones. */
bool pf_support_unit(const PfWorkspace *ws, int32_t r);

/* ---- Extents ------------------------------------------------------------ */

/* The extreme activity of a row of A, or of G, on the side `toward` with `infinite`
 * infinite contributions and the finite part `finite`: the finite part when there
 * are none, or when they are the row's cone entries, each slice supported that
 * way; infinite otherwise. Without direct cones it is the activity's. */
static inline double pf_extent_side(const PfWorkspace *ws, bool affine, int32_t i,
                                    int32_t infinite, double finite, PfSide toward)
{
    if (infinite == 0 ||
        (ws->support && pf_support_covers(ws, affine, i, infinite, toward)))
        return finite;
    return toward == PF_LOWER ? -PF_INF : PF_INF;
}

/* The least and greatest extent of row i of A (pf_ws_min_activity, with the
 * slices). */
static inline double pf_extent_min(const PfWorkspace *ws, int32_t i)
{
    const PfActivity *act = &ws->act[i];
    return pf_extent_side(ws, false, i, act->inf_min, act->min, PF_LOWER);
}

static inline double pf_extent_max(const PfWorkspace *ws, int32_t i)
{
    const PfActivity *act = &ws->act[i];
    return pf_extent_side(ws, false, i, act->inf_max, act->max, PF_UPPER);
}

/* The extent of row i of A, or of G, over every column but j, whose coefficient is
 * a (pf_ws_min_activity_without, with the slices). Column j is not a coordinate of
 * a direct cone. */
static inline double pf_line_extent_min_without(const PfWorkspace *ws, bool affine,
                                                int32_t i, int32_t j, double a)
{
    const PfContribution part =
        pf_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const PfActivity *act = affine ? &ws->g_act[i] : &ws->act[i];
    return pf_extent_side(ws, affine, i, act->inf_min - part.min_inf,
                          part.min_inf ? act->min : act->min - part.min, PF_LOWER);
}

static inline double pf_line_extent_max_without(const PfWorkspace *ws, bool affine,
                                                int32_t i, int32_t j, double a)
{
    const PfContribution part =
        pf_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const PfActivity *act = affine ? &ws->g_act[i] : &ws->act[i];
    return pf_extent_side(ws, affine, i, act->inf_max - part.max_inf,
                          part.max_inf ? act->max : act->max - part.max, PF_UPPER);
}

static inline double pf_extent_min_without(const PfWorkspace *ws, int32_t i,
                                           int32_t j, double a)
{
    return pf_line_extent_min_without(ws, false, i, j, a);
}

static inline double pf_extent_max_without(const PfWorkspace *ws, int32_t i,
                                           int32_t j, double a)
{
    return pf_line_extent_max_without(ws, false, i, j, a);
}

/* -h_r, the side of row r of G as the row g_r'x >= -h_r (0 - h_r: a zero offset
 * gives the side +0). */
static inline double pf_affine_side(const PfWorkspace *ws, int32_t r)
{
    return 0.0 - ws->h[r];
}

/* The greatest extent of g_r'x, row r of G (its offset h_r apart). */
static inline double pf_affine_extent_max(const PfWorkspace *ws, int32_t r)
{
    const PfActivity *act = &ws->g_act[r];
    return pf_extent_side(ws, true, r, act->inf_max, act->max, PF_UPPER);
}

#endif
