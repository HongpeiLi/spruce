/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Folding: rows and columns that nothing in the problem tells apart become one, the
 * classes of its coarsest equitable partition (core/equitable.h), all in one step
 * (fold). Linear programs with much symmetry shrink by orders of magnitude, and so
 * do quadratic and conic ones where the symmetry reaches their terms and cones.
 *
 * It runs at OPENING, before any rule that chooses between lines that are alike:
 * elimination pivots on one of them, and what it writes tells the others apart for
 * good. And it runs at CLOSING, once nothing else reduces the problem, whose rows
 * and columns may be alike only now that what told them apart is gone; what it
 * commits starts the loop again. The late run looks at the whole problem, since a
 * line can come to resemble another through changes far from both, but only when a
 * fair share of the lines changed since the last look: the others were told apart
 * then, and one look at a problem that is a long chain or a mesh costs as much as
 * other rules together. */

#include "core/equitable.h"
#include "schedule/rule.h"

static bool enabled(const SpOptions *o)
{
    return o->rule_folding != 0.0;
}

/* The lines that go with the classes, and the entries they hold. */
typedef struct
{
    int64_t lines, entries;
} Gain;

static void add_col(const SpWorkspace *ws, int32_t j, Gain *gain)
{
    ++gain->lines;
    gain->entries += sp_ws_col_len(ws, j) + sp_ws_col_affine_len(ws, j) +
                     (ws->Q.rows > 0 ? sp_matrix_len(&ws->Q, j) : 0);
}

static double live_lines(const SpWorkspace *ws)
{
    return (double) ws->live_rows + (double) ws->live_cols;
}

/* Whether the fold takes folding_gain of the lines, or of the entries: one that
 * takes less costs the presolve more, which starts again after it, than it saves. An
 * entry whose row and column both go counts twice, and one whose column joins
 * another in the same row counts though its sum stays: a fold that this lets pass is
 * small. */
static bool worthwhile(const SpContext *ctx, const SpPartition *p)
{
    const SpWorkspace *ws = ctx->ws;
    const double share = ctx->options->folding_gain;
    Gain gain = {0, 0};
    for (int32_t k = 0; k < p->rows.count; ++k)
        for (int32_t t = p->rows.start[k] + 1; t < p->rows.start[k + 1]; ++t)
        {
            ++gain.lines;
            gain.entries += sp_ws_row_len(ws, p->rows.member[t]);
        }
    for (int32_t k = 0; k < p->cols.count; ++k)
        for (int32_t t = p->cols.start[k] + 1; t < p->cols.start[k + 1]; ++t)
            add_col(ws, p->cols.member[t], &gain);
    for (int32_t k = 0; k < p->cones.count; ++k)
        for (int32_t t = p->cones.start[k] + 1; t < p->cones.start[k + 1]; ++t)
        {
            const int32_t cone = p->cones.member[t];
            for (int32_t s = 0; s < ws->cones.cone[cone].dim; ++s)
                add_col(ws, sp_cone_coords(&ws->cones, cone)[s], &gain);
        }
    const double entries = (double) (ws->A.nnz + ws->Q.nnz + ws->G.nnz);
    return gain.lines > 0 && ((double) gain.lines >= share * live_lines(ws) ||
                              (double) gain.entries >= share * entries);
}

static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    const double changed = (double) ctx->n_rows + (double) ctx->n_cols;
    if (!ctx->first && changed < ctx->options->folding_change * live_lines(ws))
        return;
    SpPartition p;
    if (sp_equitable_partition(ws, ctx->first ? ctx->cols : NULL, ctx->n_cols, false,
                               &p) != SP_OK)
        ctx->plans->failed = true;
    else if (worthwhile(ctx, &p))
        sp_plan_fold(ctx->plans, &p.rows, &p.cols, &p.cones);
    sp_partition_free(&p);
}

/* What can make two lines alike: any change of a line's own data or entries. */
#define SP_FOLDING_WATCHES                                                          \
    (SP_CHANGE(SP_ROW_COEFS) | SP_CHANGE(SP_ROW_SIDES) |                            \
     SP_CHANGE(SP_ROW_REMOVED) | SP_CHANGE(SP_COL_BOUNDS) |                         \
     SP_CHANGE(SP_COL_COST) | SP_CHANGE(SP_COL_LOCKS) | SP_CHANGE(SP_COL_REMOVED) | \
     SP_CHANGE(SP_CONE_COORDS) | SP_CHANGE(SP_CONE_REMOVED) |                       \
     SP_CHANGE(SP_AFFINE_COEFS) | SP_CHANGE(SP_AFFINE_REMOVED))

const SpRule sp_rule_folding = {"folding", SP_OPENING, SP_FOLDING_WATCHES, enabled,
                                find};

const SpRule sp_rule_folding_late = {"folding_late", SP_CLOSING, SP_FOLDING_WATCHES,
                                     enabled, find};
