/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The support cache (design §6.8): per row of A and of G, its slices with their
 * supports, valid at the row's coefficient epoch. The cone entries of a row, and
 * those that weigh nonzero in the probe, the workspace maintains (PfConeEntries).
 *
 * A row's record holds the epoch it describes and what is known at that epoch: the
 * sides that the questions asked so far found refuted, and its slices, grouped by
 * cone, with the supports of those tested so far, and the faces of its supported
 * slices, classified. A reader that finds the epoch moved starts the row afresh. The
 * slices of a row are tested in order, and only as far as the question asked needs
 * (design §6.8, asked only when it can decide): whether every slice is supported
 * below, or above, is settled by the first that is not, and the slices after it wait
 * for a question that needs them. Slices live in one pool: a regrouped row reuses
 * its room when its slices fit and takes new room at the end otherwise; the pool is
 * copied without its dead room when that exceeds the live room.
 *
 * The first question about a row that has not been grouped screens it, in constant
 * time: when it has cone entries and none weighs nonzero in the interior vector of
 * its cone (pf_geometry_probe), each slice is nonzero, the matrices holding no
 * zeros, and pf_geometry_support finds it in neither K* nor -K* from the same
 * weights. The first slice a test would reach refutes both sides, which the
 * question records without grouping or testing. Other rows are grouped: one pass
 * over the row, through a map over the cones that is all -1 between groupings, and
 * one over its cone entries when they lie on several cones; each slice is tested on
 * its own slots with pf_geometry_support. Memory that cannot be had leaves a row
 * unsupported on both sides, which only costs reductions. */

#include "support.h"

#include <stdlib.h>
#include <string.h>

enum
{
    GROUPED = 1, /* the slices, their cones and lengths, are in the pool; `tested`
                    of them, in order, with their supports */
    FACED = 2 /* the supported slices carry PF_SUPPORT_FACE when they expose one */
};

/* What a test of slices answers: PF_LOWER or PF_UPPER (is a slice not supported
 * that way?), or ALL, every slice. */
enum
{
    ALL = 2
};

/* Both sides, as bits 1 << PF_LOWER and 1 << PF_UPPER. */
static const uint8_t BOTH = (1u << PF_LOWER) | (1u << PF_UPPER);

/* What the cache knows of a row at its epoch; all zero, nothing. */
typedef struct
{
    uint32_t epoch;  /* the row's coefficient epoch, which the rest describes */
    uint8_t state;   /* GROUPED, FACED */
    uint8_t refuted; /* bits 1 << PF_LOWER, 1 << PF_UPPER: a side that the questions
                        asked at the epoch found a slice not supported on */
} Row;

/* The rows of A, or of G: their records, and the slices of the grouped ones. */
typedef struct
{
    Row *row;
    int64_t *first;                 /* the row's room in the pool */
    int32_t *count, *tested, *room; /* its slices, those tested, its room */
    int64_t rows;                   /* rows covered */
} Lines;

struct PfSupport
{
    Lines a, g;
    PfSliceInfo *pool;
    int64_t used, live, capacity; /* live: the room that rows hold */
    /* Scratch of a fill: per cone, the row's slice on it (-1 otherwise); per
     * slice its cone, the start of its entries among the grouped ones and the
     * next place to fill; per cone entry, in the row's order, its slice; the
     * grouped slots and values, and room to group them in (swapped); a PSD face's
     * indices. */
    int32_t *of_cone;
    int64_t cones;
    int32_t *cone_of, *start, *next, *slice_of, *slot, *slot_room, *index;
    double *val, *val_room;
    int64_t room; /* of the arrays of entries */
    /* The row whose grouping the scratch holds, at its epoch: a row asked twice in
     * a row (both sides of propagation) is grouped once. */
    struct
    {
        bool valid, affine;
        int32_t row, slices;
        uint32_t epoch;
    } held;
    PfGeometryWork work;
    PfGeometrySize work_size;
    PfSupportStats stats;
};

struct PfSupport *pf_support_create(void)
{
    return calloc(1, sizeof(struct PfSupport));
}

static void free_lines(Lines *l)
{
    free(l->row);
    free(l->first);
    free(l->count);
    free(l->tested);
    free(l->room);
}

void pf_support_free(struct PfSupport *s)
{
    if (!s) return;
    free_lines(&s->a);
    free_lines(&s->g);
    free(s->pool);
    free(s->of_cone);
    free(s->cone_of);
    free(s->start);
    free(s->next);
    free(s->slice_of);
    free(s->slot);
    free(s->slot_room);
    free(s->index);
    free(s->val);
    free(s->val_room);
    free(s->work.ints);
    free(s->work.doubles);
    free(s);
}

PfSupportStats pf_support_stats(const PfWorkspace *ws)
{
    const PfSupportStats none = {0, 0};
    return ws->support ? ws->support->stats : none;
}

/* ---- Room --------------------------------------------------------------- */

static bool grow(void **p, int64_t count, size_t size)
{
    void *q = realloc(*p, (size_t) (count > 0 ? count : 1) * size);
    if (q) *p = q;
    return q != NULL;
}

/* Covers the first `rows` lines, the new ones unknown; at least doubles, so that
 * rows generated one at a time cost amortized constant time. */
static bool cover(Lines *l, int64_t rows)
{
    if (rows <= l->rows) return true;
    if (rows < 2 * l->rows) rows = 2 * l->rows;
    if (!grow((void **) &l->row, rows, sizeof(Row)) ||
        !grow((void **) &l->first, rows, sizeof(int64_t)) ||
        !grow((void **) &l->count, rows, sizeof(int32_t)) ||
        !grow((void **) &l->tested, rows, sizeof(int32_t)) ||
        !grow((void **) &l->room, rows, sizeof(int32_t)))
        return false;
    const size_t added = (size_t) (rows - l->rows);
    memset(l->row + l->rows, 0, added * sizeof(Row));
    memset(l->count + l->rows, 0, added * sizeof(int32_t));
    memset(l->room + l->rows, 0, added * sizeof(int32_t));
    l->rows = rows;
    return true;
}

/* Copies the live room of every row into a pool of its own size. */
static void compact(struct PfSupport *s)
{
    const int64_t size = s->live > 0 ? s->live : 1;
    PfSliceInfo *pool = malloc((size_t) size * sizeof(PfSliceInfo));
    if (!pool) return; /* the pool stays as it is, larger */
    int64_t to = 0;
    Lines *sorts[2] = {&s->a, &s->g};
    for (int t = 0; t < 2; ++t)
    {
        Lines *l = sorts[t];
        for (int64_t i = 0; i < l->rows; ++i)
        {
            if (l->room[i] == 0) continue;
            memcpy(pool + to, s->pool + l->first[i],
                   (size_t) l->room[i] * sizeof(PfSliceInfo));
            l->first[i] = to;
            to += l->room[i];
        }
    }
    free(s->pool);
    s->pool = pool;
    s->capacity = size;
    s->used = s->live = to;
}

/* Room for `count` slices of line i: its own when they fit. */
static bool room_for(struct PfSupport *s, Lines *l, int64_t i, int32_t count)
{
    if (count <= l->room[i]) return true;
    if (s->used + count > s->capacity && s->used - s->live > s->live) compact(s);
    if (pf_grow((void **) &s->pool, &s->capacity, s->used + count,
                sizeof(PfSliceInfo)) != PF_OK)
        return false;
    s->live += count - l->room[i];
    l->first[i] = s->used;
    l->room[i] = count;
    s->used += count;
    return true;
}

/* Scratch for a row of `entries` cone entries over `cones` cones. */
static bool scratch_for(struct PfSupport *s, int64_t entries, int64_t cones)
{
    if (cones > s->cones)
    {
        const int64_t want = cones < 2 * s->cones ? 2 * s->cones : cones;
        if (!grow((void **) &s->of_cone, want, sizeof(int32_t))) return false;
        for (int64_t k = s->cones; k < want; ++k) s->of_cone[k] = -1;
        s->cones = want;
    }
    if (entries > s->room)
    {
        const int64_t want = entries < 2 * s->room ? 2 * s->room : entries;
        if (!grow((void **) &s->cone_of, want, sizeof(int32_t)) ||
            !grow((void **) &s->start, want + 1, sizeof(int32_t)) ||
            !grow((void **) &s->next, want, sizeof(int32_t)) ||
            !grow((void **) &s->slice_of, want, sizeof(int32_t)) ||
            !grow((void **) &s->slot, want, sizeof(int32_t)) ||
            !grow((void **) &s->slot_room, want, sizeof(int32_t)) ||
            !grow((void **) &s->index, want, sizeof(int32_t)) ||
            !grow((void **) &s->val, want, sizeof(double)) ||
            !grow((void **) &s->val_room, want, sizeof(double)))
            return false;
        s->room = want;
    }
    return true;
}

static bool work_for(struct PfSupport *s, PfGeometrySize need)
{
    if (need.ints > s->work_size.ints)
    {
        if (!grow((void **) &s->work.ints, need.ints, sizeof(int32_t))) return false;
        s->work_size.ints = need.ints;
    }
    if (need.doubles > s->work_size.doubles)
    {
        if (!grow((void **) &s->work.doubles, need.doubles, sizeof(double)))
            return false;
        s->work_size.doubles = need.doubles;
    }
    return true;
}

/* ---- Rows --------------------------------------------------------------- */

static const PfMatrix *matrix_of(const PfWorkspace *ws, bool affine)
{
    return affine ? &ws->G : &ws->A;
}

static PfConeShape shape_of(const PfConeInfo *cone)
{
    const PfConeShape shape = {cone->type, cone->dim, cone->order, cone->alpha};
    return shape;
}

/* The record of row i of its sort at the row's epoch, with its lines; NULL when
 * memory runs out. */
static inline Row *row_of(const PfWorkspace *ws, bool affine, int32_t i,
                          Lines **lines)
{
    struct PfSupport *s = ws->support;
    Lines *l = affine ? &s->g : &s->a;
    if (i >= l->rows && !cover(l, affine ? ws->G.rows : ws->row_capacity))
        return NULL;
    Row *r = &l->row[i];
    const uint32_t epoch = affine ? ws->g_epoch[i] : ws->epoch[i];
    if (r->epoch != epoch)
    {
        r->epoch = epoch;
        r->state = r->refuted = 0;
    }
    *lines = l;
    return r;
}

unsigned pf_support_refuted(const PfWorkspace *ws, bool affine, int32_t i)
{
    if (!ws->support) return 0;
    Lines *l;
    const Row *r = row_of(ws, affine, i, &l);
    return r ? r->refuted : 0;
}

/* Whether the probe refutes every slice of row i both ways (the screen above): it
 * has cone entries, and none weighs. */
static bool mute(const PfWorkspace *ws, bool affine, int32_t i)
{
    const PfConeEntries count = (affine ? ws->g_cone_entries : ws->cone_entries)[i];
    return count.entries > 0 && count.weighed == 0;
}

/* Groups the cone entries of row i by cone, slices in the order of their first
 * entry: slice t lies on cone cone_of[t] and holds the grouped entries [start[t],
 * start[t + 1]). Leaves the map over the cones as it found it. Returns the number
 * of slices, or -1 without memory. */
static int32_t group(const PfWorkspace *ws, bool affine, int32_t i, int32_t entries)
{
    struct PfSupport *s = ws->support;
    const uint32_t epoch = affine ? ws->g_epoch[i] : ws->epoch[i];
    if (s->held.valid && s->held.affine == affine && s->held.row == i &&
        s->held.epoch == epoch)
        return s->held.slices;
    s->held.valid = false;
    const PfCones *cones = &ws->cones;
    const PfMatrix *M = matrix_of(ws, affine);
    const int64_t len = pf_matrix_len(M, i);
    const int32_t *cols = pf_matrix_cols(M, i);
    const double *vals = pf_matrix_vals(M, i);
    if (!scratch_for(s, entries, cones->count)) return -1;
    /* The cone entries in the row's order, each with its slice. */
    int32_t slices = 0, e = 0;
    for (int64_t k = 0; k < len; ++k)
    {
        const int32_t j = cols[k];
        if (!(ws->col_tag[j] & PF_COL_IN_CONE)) continue;
        const int32_t cone = cones->col_cone[j];
        int32_t t = s->of_cone[cone];
        if (t < 0)
        {
            t = slices++;
            s->of_cone[cone] = t;
            s->cone_of[t] = cone;
            s->start[t + 1] = 0;
        }
        ++s->start[t + 1];
        s->slice_of[e] = t;
        s->slot[e] = cones->col_slot[j];
        s->val[e++] = vals[k];
    }
    s->start[0] = 0;
    for (int32_t t = 0; t < slices; ++t)
    {
        s->start[t + 1] += s->start[t];
        s->next[t] = s->start[t];
    }
    if (slices > 1)
    {
        /* By slice, into the room, which then holds them. */
        for (int32_t f = 0; f < e; ++f)
        {
            const int32_t p = s->next[s->slice_of[f]]++;
            s->slot_room[p] = s->slot[f];
            s->val_room[p] = s->val[f];
        }
        int32_t *slot = s->slot;
        double *val = s->val;
        s->slot = s->slot_room, s->val = s->val_room;
        s->slot_room = slot, s->val_room = val;
    }
    for (int32_t t = 0; t < slices; ++t) s->of_cone[s->cone_of[t]] = -1;
    s->held.valid = true;
    s->held.affine = affine;
    s->held.row = i;
    s->held.slices = slices;
    s->held.epoch = epoch;
    return slices;
}

static PfSlice slice_at(const struct PfSupport *s, int32_t t)
{
    const PfSlice slice = {s->start[t + 1] - s->start[t], s->slot + s->start[t],
                           s->val + s->start[t]};
    return slice;
}

/* Whether what is known of row i answers `want`: a slice is not supported toward
 * PF_LOWER or PF_UPPER, or every slice is tested. */
static inline bool answered(const Lines *l, int32_t i, const Row *r, int want)
{
    if (want != ALL && (r->refuted & (1u << want))) return true;
    return (r->state & GROUPED) && l->tested[i] == l->count[i];
}

/* Answers `want` about row i, of record r, which has cone entries, by testing its
 * slices in order after those tested at its epoch. False without memory. */
static bool test_slices(const PfWorkspace *ws, bool affine, int32_t i, Lines *l,
                        Row *r, int want)
{
    if (answered(l, i, r, want)) return true;
    struct PfSupport *s = ws->support;
    const int32_t slices = group(ws, affine, i, pf_support_entries(ws, affine, i));
    if (slices < 0) return false;
    if (!(r->state & GROUPED))
    {
        if (!room_for(s, l, i, slices)) return false;
        PfSliceInfo *info = s->pool + l->first[i];
        for (int32_t t = 0; t < slices; ++t)
            info[t] = (PfSliceInfo){s->cone_of[t], slice_at(s, t).n, 0};
        l->count[i] = slices;
        l->tested[i] = 0;
        r->state |= GROUPED;
        ++s->stats.fills;
    }
    PfSliceInfo *info = s->pool + l->first[i];
    while (!answered(l, i, r, want))
    {
        const int32_t t = l->tested[i];
        const PfConeShape shape = shape_of(&ws->cones.cone[info[t].cone]);
        const PfSlice slice = slice_at(s, t);
        if (!work_for(s, pf_geometry_slice_work(&shape, slice.n))) return false;
        info[t].flags = pf_geometry_support(&shape, slice, s->work);
        if (!(info[t].flags & PF_SUPPORT_BELOW)) r->refuted |= 1u << PF_LOWER;
        if (!(info[t].flags & PF_SUPPORT_ABOVE)) r->refuted |= 1u << PF_UPPER;
        ++l->tested[i];
        ++s->stats.tests;
    }
    return true;
}

/* Marks the supported slices of row i, every one tested, that expose a coordinate
 * face. */
static bool classify(const PfWorkspace *ws, bool affine, int32_t i, Lines *l, Row *r)
{
    struct PfSupport *s = ws->support;
    if (group(ws, affine, i, pf_support_entries(ws, affine, i)) != l->count[i])
        return false;
    PfSliceInfo *info = s->pool + l->first[i];
    for (int32_t t = 0; t < l->count[i]; ++t)
    {
        if (!(info[t].flags & (PF_SUPPORT_BELOW | PF_SUPPORT_ABOVE))) continue;
        const PfConeShape shape = shape_of(&ws->cones.cone[info[t].cone]);
        const PfSlice slice = slice_at(s, t);
        if (!work_for(s, pf_geometry_slice_work(&shape, slice.n))) return false;
        const double sign = info[t].flags & PF_SUPPORT_BELOW ? 1.0 : -1.0;
        const PfFace face = pf_geometry_face(&shape, slice, sign, s->index, s->work);
        if (face.kind != PF_FACE_NONE) info[t].flags |= PF_SUPPORT_FACE;
    }
    r->state |= FACED;
    return true;
}

int32_t pf_support_slices(const PfWorkspace *ws, bool affine, int32_t i, bool faces,
                          const PfSliceInfo **slices)
{
    *slices = NULL;
    if (!ws->support) return 0;
    Lines *l;
    Row *r = row_of(ws, affine, i, &l);
    if (!r || pf_support_entries(ws, affine, i) == 0 ||
        !test_slices(ws, affine, i, l, r, ALL))
        return 0;
    if (faces && !(r->state & FACED) && !classify(ws, affine, i, l, r)) return 0;
    *slices = ws->support->pool + l->first[i];
    return l->count[i];
}

/* Whether every slice of row i, of record r, which has cone entries, is supported
 * toward `toward`: refuted by what the questions settled, or by the screen, or
 * tested. */
static inline bool supported(const PfWorkspace *ws, bool affine, int32_t i, Lines *l,
                             Row *r, PfSide toward)
{
    const unsigned side = 1u << toward;
    if (r->refuted & side) return false;
    if (!(r->state & GROUPED) && mute(ws, affine, i))
    {
        r->refuted = BOTH;
        return false;
    }
    return test_slices(ws, affine, i, l, r, (int) toward) && !(r->refuted & side);
}

bool pf_support_supported(const PfWorkspace *ws, bool affine, int32_t i,
                          PfSide toward)
{
    if (pf_support_entries(ws, affine, i) == 0) return true;
    Lines *l;
    Row *r = row_of(ws, affine, i, &l);
    return r && supported(ws, affine, i, l, r, toward);
}

bool pf_support_covers(const PfWorkspace *ws, bool affine, int32_t i,
                       int32_t infinite, PfSide toward)
{
    /* Each cone entry is an infinite contribution: they are all of them only when
     * they number `infinite`. */
    if (infinite <= 0 || pf_support_entries(ws, affine, i) != infinite) return false;
    Lines *l;
    Row *r = row_of(ws, affine, i, &l);
    return r && supported(ws, affine, i, l, r, toward);
}

/* e_r in K_k*, by cone_geometry on the slice of one entry. */
static bool unit_dual(const PfWorkspace *ws, int32_t r)
{
    const int32_t k = pf_cone_of_row(&ws->cones, r);
    if (k < 0 || !ws->cones.cone[k].live) return false;
    const PfConeShape shape = shape_of(&ws->cones.cone[k]);
    const int32_t slot = ws->cones.row_slot[r];
    const double one = 1.0;
    const PfSlice unit = {1, &slot, &one};
    /* A slice of one entry needs a few ints and doubles, even for PSD. */
    int32_t ints[16];
    double doubles[4];
    const PfGeometrySize need = pf_geometry_slice_work(&shape, 1);
    if (need.ints > 16 || need.doubles > 4) return false;
    const PfGeometryWork work = {ints, doubles};
    return pf_geometry_dual(&shape, unit, 1.0, work) != PF_DUAL_UNCERTIFIED;
}

bool pf_support_unit(const PfWorkspace *ws, int32_t r)
{
    return unit_dual(ws, r);
}
