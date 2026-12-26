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
 * of those, and the others stay out of the tree, to root their own. The merge makes
 * the rows of the pairs off the tree parallel rows of the root's, which
 * parallel_rows removes, or which prove infeasibility when the signs around a cycle
 * disagree. Those that agree with the tree's ratios (sp_geometry_merge_consistent),
 * both indices in one tree, also go to the plan as proof terms: the recovery's
 * repair spreads its multiplier over every pair a group has, not over its tree's
 * edges alone, which for a group of m indices fixed pairwise asks a multiplier up
 * to m times smaller than a star's. At most psd_merge_terms of them per plan,
 * whole groups in the order of their trees, one entry per slot (i, j) (the first
 * row of a slot fixed twice). A pair with c^2 > ab beyond the test's rounding is
 * infeasible (the minor is negative); it is left alone, as is one with a or b zero,
 * which the coordinate faces take. With psd_merge_input_rows only pairs whose three
 * rows are rows of the input, unchanged, take part: a row that another reduction
 * wrote may rest on a face whose multipliers a repair of its own recovers, and a
 * merge on top of it asks a repair of a repair, whose multiplier grows like a power
 * of 1 / eps. One plan per cone, its trees' pairs in breadth-first order, then its
 * terms.
 *
 * Candidates: the rows whose sides or coefficients changed; a pair is found from
 * its row of X_ij, its diagonals through the rows that fix them alone. */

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

/* The value row r fixes when it is a live equality of one entry with a finite side:
 * side / a; false otherwise. */
static bool fixed_value(const SpWorkspace *ws, int32_t r, double *value)
{
    if (r < 0 || !sp_ws_row_live(ws, r) || sp_ws_row_len(ws, r) != 1 ||
        ws->row_lo[r] != ws->row_hi[r] || !sp_finite(ws->row_lo[r]))
        return false;
    const double a = sp_matrix_vals(&ws->A, r)[0];
    if (a == 0.0) return false;
    *value = ws->row_lo[r] / a;
    return true;
}

/* The pair of candidate row r: a row of one entry X_ij = c, i != j, on a direct PSD
 * cone, whose diagonals rows fix at a, b > 0 with c^2 = ab (c = 0, the rows of a
 * theta problem, needs no diagonal looked up); with `input_rows`, the three rows
 * the input's, unchanged. */
static bool pair_of(const SpWorkspace *ws, int32_t r, bool input_rows, Pair *pair)
{
    double s = 0.0, a = 0.0, b = 0.0;
    if (!fixed_value(ws, r, &s) || s == 0.0 ||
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
    if (ri < 0 || rj < 0 || !fixed_value(ws, ri, &a) || !fixed_value(ws, rj, &b) ||
        !sp_geometry_singular_minor(a, b, s) ||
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

/* The scratch of one cone's graph: nodes (its indices in pairs, increasing), arcs
 * both ways by node, the breadth-first search, and the trees' ratios. */
typedef struct
{
    int32_t *node;   /* per matrix index: its node, or -1 */
    int32_t *index;  /* per node: its matrix index */
    int32_t *first;  /* per node + 1: its arcs */
    int32_t *arc;    /* per arc: the pair, 2 per pair */
    int32_t *queue;  /* per node */
    uint8_t *state;  /* per node: 1 in the component, 2 in a tree */
    uint8_t *leaves; /* per node: may leave */
    int32_t *tree;   /* per node in a tree: its root's node */
    int32_t *depth;  /* per node in a tree: the pairs on its path from the root */
    double *ratio;   /* per node in a tree: its row of X over its root's */
    uint8_t *edge;   /* per pair: an edge of a tree */
    int32_t *rows;   /* 3 per pair: the plan's, the trees' pairs first */
    int32_t *terms;  /* 3 per pair: the terms off the trees */
} Graph;

static void graph_free(Graph *g)
{
    free(g->node);
    free(g->index);
    free(g->first);
    free(g->arc);
    free(g->queue);
    free(g->state);
    free(g->leaves);
    free(g->tree);
    free(g->depth);
    free(g->ratio);
    free(g->edge);
    free(g->rows);
    free(g->terms);
}

/* The other end of arc x of node v. */
static int32_t far_end(const Graph *g, const Pair *pairs, int32_t x, int32_t v)
{
    const Pair *p = &pairs[g->arc[x]];
    return g->node[p->i] == v ? g->node[p->j] : g->node[p->i];
}

/* The value row r fixes, which the pair's screen has found finite. */
static double value_of(const SpWorkspace *ws, int32_t r)
{
    double v = 0.0;
    fixed_value(ws, r, &v);
    return v;
}

/* The proof terms of the tree of root `root`, its nodes queue[0 .. tail): the pairs
 * off the tree within it that agree with its ratios, each slot once (pairs are
 * sorted by slot, and the first pair of a slot is the one a tree takes), into
 * g->terms from `at`; returns their number. */
static int32_t tree_terms(const SpWorkspace *ws, Graph *g, const Pair *pairs,
                          int32_t root, int32_t tail, int32_t at)
{
    int32_t found = 0;
    for (int32_t h = 0; h < tail; ++h)
    {
        const int32_t v = g->queue[h];
        for (int32_t x = g->first[v]; x < g->first[v + 1]; ++x)
        {
            const int32_t e = g->arc[x];
            const Pair *p = &pairs[e];
            const int32_t u = far_end(g, pairs, x, v);
            if (g->node[p->i] != v || g->edge[e] || g->state[u] != 2 ||
                g->tree[u] != root ||
                (e > 0 && pairs[e - 1].i == p->i && pairs[e - 1].j == p->j))
                continue;
            if (!sp_geometry_merge_consistent(
                    g->ratio[v], g->ratio[u], value_of(ws, p->row_i),
                    value_of(ws, p->row_j), value_of(ws, p->row),
                    g->depth[v] + g->depth[u]))
                continue;
            int32_t *t = g->terms + 3 * ((int64_t) at + found++);
            t[0] = p->row;
            t[1] = p->row_i;
            t[2] = p->row_j;
        }
    }
    return found;
}

/* The plan of cone k from its pairs (count of them, sorted): false when memory runs
 * out. */
static bool plan_cone(const SpContext *ctx, const Pair *pairs, int32_t count)
{
    const SpWorkspace *ws = ctx->ws;
    const int32_t k = pairs[0].cone, n = ws->cones.cone[k].order;
    const bool input_rows = ctx->options->psd_merge_input_rows != 0.0;
    const double cap = floor(ctx->options->psd_merge_terms);
    Graph g = {0};
    g.node = malloc((size_t) n * sizeof(int32_t));
    g.index = malloc((size_t) n * sizeof(int32_t));
    g.first = malloc(((size_t) n + 1) * sizeof(int32_t));
    g.arc = malloc(2 * (size_t) count * sizeof(int32_t));
    g.queue = malloc((size_t) n * sizeof(int32_t));
    g.state = calloc((size_t) n, 1);
    g.leaves = malloc((size_t) n);
    g.tree = malloc((size_t) n * sizeof(int32_t));
    g.depth = malloc((size_t) n * sizeof(int32_t));
    g.ratio = malloc((size_t) n * sizeof(double));
    g.edge = calloc((size_t) count, 1);
    g.rows = malloc(3 * (size_t) count * sizeof(int32_t));
    g.terms = malloc(3 * (size_t) count * sizeof(int32_t));
    if (!g.node || !g.index || !g.first || !g.arc || !g.queue || !g.state ||
        !g.leaves || !g.tree || !g.depth || !g.ratio || !g.edge || !g.rows ||
        !g.terms)
    {
        graph_free(&g);
        return false;
    }
    for (int32_t i = 0; i < n; ++i) g.node[i] = -1;
    for (int32_t e = 0; e < count; ++e) g.node[pairs[e].i] = g.node[pairs[e].j] = 0;
    int32_t nodes = 0;
    for (int32_t i = 0; i < n; ++i)
        if (g.node[i] == 0)
        {
            g.index[nodes] = i;
            g.node[i] = nodes++;
        }
    for (int32_t v = 0; v <= nodes; ++v) g.first[v] = 0;
    for (int32_t e = 0; e < count; ++e)
    {
        ++g.first[g.node[pairs[e].i] + 1];
        ++g.first[g.node[pairs[e].j] + 1];
    }
    for (int32_t v = 0; v < nodes; ++v) g.first[v + 1] += g.first[v];
    for (int32_t e = 0; e < count; ++e)
    {
        g.arc[g.first[g.node[pairs[e].i]]++] = e;
        g.arc[g.first[g.node[pairs[e].j]]++] = e;
    }
    for (int32_t v = nodes; v > 0; --v) g.first[v] = g.first[v - 1];
    g.first[0] = 0;
    for (int32_t v = 0; v < nodes; ++v)
        g.leaves[v] = (uint8_t) index_may_leave(ws, k, g.index[v]);
    int32_t emitted = 0, extra = 0;
    for (int32_t s = 0; s < nodes; ++s)
    {
        if (g.state[s] == 2) continue;
        /* the component of s among the nodes in no tree, and its root */
        int32_t head = 0, tail = 0, root = -1;
        g.queue[tail++] = s;
        g.state[s] = 1;
        while (head < tail)
        {
            const int32_t v = g.queue[head++];
            if (!g.leaves[v] && (root < 0 || v < root)) root = v;
            for (int32_t x = g.first[v]; x < g.first[v + 1]; ++x)
            {
                const int32_t u = far_end(&g, pairs, x, v);
                if (g.state[u] != 0) continue;
                g.state[u] = 1;
                g.queue[tail++] = u;
            }
        }
        for (int32_t x = 0; x < tail; ++x) g.state[g.queue[x]] = 0;
        if (root < 0) root = s;
        /* the tree from the root, through the nodes that may leave, with each
         * child's ratio to the root as merge_indices finds it */
        head = tail = 0;
        g.queue[tail++] = root;
        g.state[root] = 2;
        g.tree[root] = root;
        g.depth[root] = 0;
        g.ratio[root] = 1.0;
        while (head < tail)
        {
            const int32_t v = g.queue[head++];
            for (int32_t x = g.first[v]; x < g.first[v + 1]; ++x)
            {
                const int32_t u = far_end(&g, pairs, x, v);
                if (g.state[u] != 0 || !g.leaves[u]) continue;
                const Pair *p = &pairs[g.arc[x]];
                const bool from_i = g.index[v] == p->i;
                g.state[u] = 2;
                g.queue[tail++] = u;
                g.edge[g.arc[x]] = 1;
                g.tree[u] = root;
                g.depth[u] = g.depth[v] + 1;
                g.ratio[u] =
                    g.ratio[v] * sp_geometry_merge_ratio(
                                     value_of(ws, from_i ? p->row_i : p->row_j),
                                     value_of(ws, from_i ? p->row_j : p->row_i),
                                     value_of(ws, p->row));
                g.rows[3 * emitted] = p->row;
                g.rows[3 * emitted + 1] = from_i ? p->row_i : p->row_j;
                g.rows[3 * emitted + 2] = from_i ? p->row_j : p->row_i;
                ++emitted;
            }
        }
        /* its proof terms off the tree, the whole tree's or none */
        if (tail > 2)
        {
            const int32_t found = tree_terms(ws, &g, pairs, root, tail, extra);
            if ((double) extra + found <= cap) extra += found;
        }
        /* a node out of the tree that the root's search reached roots its own */
        if (root != s && g.state[s] != 2) --s;
    }
    if (emitted > 0)
    {
        memcpy(g.rows + 3 * (int64_t) emitted, g.terms,
               3 * (size_t) extra * sizeof(int32_t));
        sp_plan_merge_indices(ctx->plans, k, emitted, extra, g.rows, input_rows);
    }
    graph_free(&g);
    return true;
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
