/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* PSD merges (FAST). Live equality rows of one entry that fix X_ii = a > 0, X_jj =
 * b > 0 and X_ij = c on a direct PSD cone with c^2 = ab, up to the rounding of the
 * sqrt 2 that the row of X_ij carries (sp_geometry_singular_minor), hold that 2 x 2
 * principal minor at zero: X(b e_i - c e_j) = 0, and row j of X is a multiple of
 * row i. On each cone such pairs form a graph; each component merges into one
 * index (merge_indices), through a breadth-first spanning tree from a root, so that
 * every leaving index is as few ratios from its root as the pairs allow. The root
 * is the component's least index, unless an index there may not leave (a column of
 * its row and column has a finite bound or an entry in Q, R or G): then the least
 * of those, and the others stay out of the tree, to root their own.
 *
 * The merge makes the rows of the pairs off the tree parallel rows of the root's,
 * which parallel_rows removes, or which prove infeasibility when the signs around a
 * cycle disagree. Those that agree with the tree's ratios also go to the plan, as
 * proof terms of the recovery's repair (restrict_kernel.c says what they gain), one
 * per slot (i, j).
 *
 * A pair with c^2 > ab beyond the test's rounding is infeasible (the minor is
 * negative); it is left alone, as is one with a or b zero, which the coordinate
 * faces take. With psd_merge_input_rows only pairs whose three rows are rows of the
 * input, unchanged, take part: a row that another reduction wrote may rest on a face
 * whose multipliers a repair of its own recovers, and a merge on top of it asks a
 * repair of a repair, whose multiplier grows like a power of 1 / eps.
 *
 * Candidates: the rows whose sides or coefficients changed; a pair is found from
 * its row of X_ij, its diagonals through the rows that fix them alone. One plan per
 * cone: its trees' pairs in breadth-first order, then the terms. */

#include "primitives/coordinates.h"
#include "schedule/rule.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* A merge's multipliers come from a repair that may fail: none with proper_faces
 * 0, as kernel_faces. */
static bool enabled(const SpOptions *o)
{
    return o->rule_psd_merges != 0.0 && o->proper_faces != 0.0;
}

/* A pair of cone `cone`: indices i < j, and the rows that fix X_ij, X_ii and X_jj.
 */
typedef struct
{
    int32_t cone, i, j, row, row_i, row_j;
} Pair;

static int compare_pairs(const void *x, const void *y)
{
    const Pair *a = (const Pair *) x, *b = (const Pair *) y;
    if (a->cone != b->cone) return (a->cone > b->cone) - (a->cone < b->cone);
    if (a->i != b->i) return (a->i > b->i) - (a->i < b->i);
    if (a->j != b->j) return (a->j > b->j) - (a->j < b->j);
    return (a->row > b->row) - (a->row < b->row);
}

/* The pair of candidate row r: a row of one entry X_ij = c, i != j, on a direct PSD
 * cone, whose diagonals rows fix at a, b > 0 with c^2 = ab (c = 0, the rows of a
 * theta problem, needs no diagonal looked up); with `input_rows`, the three rows
 * the input's, unchanged. */
static bool pair_of(const SpWorkspace *ws, int32_t r, bool input_rows, Pair *pair)
{
    double s = 0.0, a = 0.0, b = 0.0;
    if (!sp_fixing_row(ws, r, &s) || s == 0.0 ||
        (input_rows && !sp_ws_input_row(ws, r)))
        return false;
    const int32_t col = sp_matrix_cols(&ws->A, r)[0];
    const int32_t k = sp_cone_of_col(&ws->cones, col);
    if (k < 0) return false;
    const SpConeInfo *cone = &ws->cones.cone[k];
    if (!cone->live || cone->affine || cone->type != SPRUCE_PSD) return false;
    int32_t i, j;
    sp_geometry_psd_pair(ws->cones.col_slot[col], &j, &i);
    if (i == j) return false;
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    const int32_t ri =
        sp_fixing_singleton(ws, coords[sp_geometry_psd_slot(i, i)], -1);
    const int32_t rj =
        sp_fixing_singleton(ws, coords[sp_geometry_psd_slot(j, j)], -1);
    if (ri < 0 || rj < 0 || !sp_fixing_row(ws, ri, &a) ||
        !sp_fixing_row(ws, rj, &b) || !sp_geometry_singular_minor(a, b, s) ||
        (input_rows && (!sp_ws_input_row(ws, ri) || !sp_ws_input_row(ws, rj))))
        return false;
    /* a ratio sqrt(b / a) that overflows or underflows (merge_indices refuses it) */
    const double ratio = sqrt(b / a);
    if (!sp_finite(ratio) || ratio == 0.0 || !sp_finite(1.0 / (1.0 + ratio * ratio)))
        return false;
    *pair = (Pair) {k, i, j, r, ri, rj};
    return true;
}

/* Whether matrix index i of cone k may leave: every column of its row and column. */
static bool index_may_leave(const SpWorkspace *ws, int32_t k, int32_t i)
{
    const int32_t *coords = sp_cone_coords(&ws->cones, k);
    const int32_t n = ws->cones.cone[k].order;
    for (int32_t x = 0; x < n; ++x)
        if (!sp_may_leave(ws, coords[sp_geometry_psd_slot(i, x)])) return false;
    return true;
}

/* The graph of one cone: its indices in pairs are the nodes, increasing, and its
 * pairs, sorted by slot, the edges; the trees found in it; and the plan's rows. */
typedef struct
{
    const SpWorkspace *ws;
    const Pair *pairs;
    int32_t count; /* pairs */
    int32_t nodes;
    int32_t *node;   /* per matrix index: its node, or -1 */
    int32_t *index;  /* per node: its matrix index */
    int32_t *first;  /* per node + 1: its arcs */
    int32_t *arc;    /* per arc: the pair, 2 per pair */
    uint8_t *leaves; /* per node: may leave */
    /* the search */
    int32_t *queue; /* per node */
    uint8_t *state; /* per node: 1 seen by the search for a root, 2 in a tree */
    /* per node in a tree: the root, the pairs on the path from it, and the node's
     * row of X over the root's */
    int32_t *root, *depth;
    double *ratio;
    uint8_t *edge; /* per pair: an edge of a tree */
    /* the rows of X_ij, X_ii and X_jj of the trees' pairs, i the parent, and of the
     * terms off the trees */
    int32_t *rows, *terms;
    int32_t tree, extra; /* pairs in each */
} Graph;

static void graph_free(Graph *g)
{
    free(g->node);
    free(g->index);
    free(g->first);
    free(g->arc);
    free(g->leaves);
    free(g->queue);
    free(g->state);
    free(g->root);
    free(g->depth);
    free(g->ratio);
    free(g->edge);
    free(g->rows);
    free(g->terms);
}

/* The graph of the `count` pairs of cone k, no tree in it yet; false when memory
 * runs out. */
static bool graph_open(Graph *g, const SpWorkspace *ws, int32_t k, const Pair *pairs,
                       int32_t count)
{
    const int32_t order = ws->cones.cone[k].order;
    const size_t n = (size_t) order, e = (size_t) count, idx = sizeof(int32_t);
    memset(g, 0, sizeof(*g));
    g->ws = ws;
    g->pairs = pairs;
    g->count = count;
    g->node = malloc(n * idx);
    g->index = malloc(n * idx);
    g->first = calloc(n + 1, idx);
    g->arc = malloc(2 * e * idx);
    g->leaves = malloc(n);
    g->queue = malloc(n * idx);
    g->state = calloc(n, 1);
    g->root = malloc(n * idx);
    g->depth = malloc(n * idx);
    g->ratio = malloc(n * sizeof(double));
    g->edge = calloc(e, 1);
    g->rows = malloc(3 * e * idx);
    g->terms = malloc(3 * e * idx);
    if (!g->node || !g->index || !g->first || !g->arc || !g->leaves || !g->queue ||
        !g->state || !g->root || !g->depth || !g->ratio || !g->edge || !g->rows ||
        !g->terms)
        return false;
    for (int32_t i = 0; i < order; ++i) g->node[i] = -1;
    for (int32_t x = 0; x < count; ++x)
        g->node[pairs[x].i] = g->node[pairs[x].j] = 0;
    for (int32_t i = 0; i < order; ++i)
        if (g->node[i] == 0)
        {
            g->index[g->nodes] = i;
            g->leaves[g->nodes] = (uint8_t) index_may_leave(ws, k, i);
            g->node[i] = g->nodes++;
        }
    for (int32_t x = 0; x < count; ++x)
    {
        ++g->first[g->node[pairs[x].i] + 1];
        ++g->first[g->node[pairs[x].j] + 1];
    }
    for (int32_t v = 0; v < g->nodes; ++v) g->first[v + 1] += g->first[v];
    for (int32_t x = 0; x < count; ++x)
    {
        g->arc[g->first[g->node[pairs[x].i]]++] = x;
        g->arc[g->first[g->node[pairs[x].j]]++] = x;
    }
    for (int32_t v = g->nodes; v > 0; --v) g->first[v] = g->first[v - 1];
    g->first[0] = 0;
    return true;
}

/* The other end of arc x of node v. */
static int32_t far_end(const Graph *g, int32_t x, int32_t v)
{
    const Pair *p = &g->pairs[g->arc[x]];
    return g->node[p->i] == v ? g->node[p->j] : g->node[p->i];
}

/* The value row r of a pair fixes. */
static double value_of(const Graph *g, int32_t r)
{
    double v = 0.0;
    sp_fixing_row(g->ws, r, &v);
    return v;
}

/* The root of the component of s among the nodes in no tree, s its least node: the
 * least node that may not leave, or else s. */
static int32_t component_root(Graph *g, int32_t s)
{
    int32_t head = 0, tail = 0, root = -1;
    g->queue[tail++] = s;
    g->state[s] = 1;
    while (head < tail)
    {
        const int32_t v = g->queue[head++];
        if (!g->leaves[v] && (root < 0 || v < root)) root = v;
        for (int32_t x = g->first[v]; x < g->first[v + 1]; ++x)
        {
            const int32_t u = far_end(g, x, v);
            if (g->state[u] != 0) continue;
            g->state[u] = 1;
            g->queue[tail++] = u;
        }
    }
    for (int32_t x = 0; x < tail; ++x) g->state[g->queue[x]] = 0;
    return root < 0 ? s : root;
}

/* The tree from `root` through the nodes that may leave, each child's ratio to the
 * root as merge_indices finds it, its pairs into `rows`; returns its nodes, which
 * the queue holds. */
static int32_t grow_tree(Graph *g, int32_t root)
{
    int32_t head = 0, tail = 0;
    g->queue[tail++] = root;
    g->state[root] = 2;
    g->root[root] = root;
    g->depth[root] = 0;
    g->ratio[root] = 1.0;
    while (head < tail)
    {
        const int32_t v = g->queue[head++];
        for (int32_t x = g->first[v]; x < g->first[v + 1]; ++x)
        {
            const int32_t u = far_end(g, x, v);
            if (g->state[u] != 0 || !g->leaves[u]) continue;
            const Pair *p = &g->pairs[g->arc[x]];
            int32_t *r = g->rows + 3 * (int64_t) g->tree++;
            r[0] = p->row;
            r[1] = g->node[p->i] == v ? p->row_i : p->row_j;
            r[2] = g->node[p->i] == v ? p->row_j : p->row_i;
            g->queue[tail++] = u;
            g->state[u] = 2;
            g->edge[g->arc[x]] = 1;
            g->root[u] = root;
            g->depth[u] = g->depth[v] + 1;
            g->ratio[u] = g->ratio[v] * sp_geometry_merge_ratio(value_of(g, r[1]),
                                                                value_of(g, r[2]),
                                                                value_of(g, r[0]));
        }
    }
    return tail;
}

/* The proof terms of the tree whose `tail` nodes the queue holds, into `terms`: the
 * pairs off it with both ends in it that agree with its ratios, each slot once (the
 * first pair of a slot is the one a tree takes). */
static void find_terms(Graph *g, int32_t tail)
{
    for (int32_t h = 0; h < tail; ++h)
    {
        const int32_t v = g->queue[h];
        for (int32_t x = g->first[v]; x < g->first[v + 1]; ++x)
        {
            const int32_t e = g->arc[x], u = far_end(g, x, v);
            const Pair *p = &g->pairs[e];
            if (g->node[p->i] != v || g->edge[e] || g->state[u] != 2 ||
                g->root[u] != g->root[v] ||
                (e > 0 && p[-1].i == p->i && p[-1].j == p->j) ||
                !sp_geometry_merge_consistent(
                    g->ratio[v], g->ratio[u], value_of(g, p->row_i),
                    value_of(g, p->row_j), value_of(g, p->row),
                    g->depth[v] + g->depth[u]))
                continue;
            int32_t *r = g->terms + 3 * (int64_t) g->extra++;
            r[0] = p->row;
            r[1] = p->row_i;
            r[2] = p->row_j;
        }
    }
}

/* The plan of one cone from its `count` pairs, sorted; false when memory runs out.
 */
static bool plan_cone(const SpContext *ctx, const Pair *pairs, int32_t count)
{
    const int32_t k = pairs[0].cone;
    Graph g;
    const bool open = graph_open(&g, ctx->ws, k, pairs, count);
    /* a tree may leave s out, when an index that may not leave roots it */
    for (int32_t s = 0; open && s < g.nodes; ++s)
        while (g.state[s] != 2) find_terms(&g, grow_tree(&g, component_root(&g, s)));
    if (open && g.tree > 0)
    {
        memcpy(g.rows + 3 * (int64_t) g.tree, g.terms,
               3 * (size_t) g.extra * sizeof(int32_t));
        sp_plan_merge_indices(ctx->plans, k, g.tree, g.extra, g.rows,
                              ctx->options->psd_merge_input_rows != 0.0);
    }
    graph_free(&g);
    return open;
}

static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    const bool input_rows = ctx->options->psd_merge_input_rows != 0.0;
    Pair *pairs = NULL;
    int64_t count = 0, capacity = 0;
    for (int64_t q = 0; q < ctx->n_rows && !ctx->plans->failed; ++q)
    {
        Pair pair;
        if (!pair_of(ws, ctx->rows[q], input_rows, &pair)) continue;
        if (sp_grow((void **) &pairs, &capacity, count + 1, sizeof(Pair)) != SP_OK)
        {
            ctx->plans->failed = true;
            break;
        }
        pairs[count++] = pair;
    }
    if (count > 0 && !ctx->plans->failed)
    {
        qsort(pairs, (size_t) count, sizeof(Pair), compare_pairs);
        for (int64_t lo = 0, hi; lo < count && !ctx->plans->failed; lo = hi)
        {
            for (hi = lo + 1; hi < count && pairs[hi].cone == pairs[lo].cone;) ++hi;
            if (hi - lo > INT32_MAX / 3 ||
                !plan_cone(ctx, pairs + lo, (int32_t) (hi - lo)))
                ctx->plans->failed = true;
        }
    }
    free(pairs);
}

const SpRule sp_rule_psd_merges = {"psd_merges", SP_FAST,
                                   SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_COEFS),
                                   enabled, find};
