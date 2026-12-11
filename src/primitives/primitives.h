/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The primitives (design §7): the only transformations of the workspace.
 *
 * Each primitive checks its own precondition with the workspace's current data. If
 * it does not hold, the primitive returns PF_REJECTED and changes nothing; otherwise
 * it records its inverse on the tape and applies itself. Every primitive is an
 * equivalence on its own (or keeps an optimal solution, for fixings justified by the
 * objective), so any sequence of accepted primitives leaves a problem from which the
 * original can be recovered. */

#ifndef PF_PRIMITIVES_H
#define PF_PRIMITIVES_H

#include "core/workspace.h"
#include "snapshot.h"
#include "tape.h"
#include <PreFOS/PreFOS.h>

/* ---- The primitives ----------------------------------------------------- */

typedef enum
{
    PF_FIX_BOUNDS, /* the bounds of the column coincide */
    PF_FIX_DUAL,   /* nothing stops the column from moving to the bound its cost
                      prefers */
    PF_FIX_EMPTY   /* the column appears in no row: its best bound, or zero */
} PfFixReason;

/* x_j := value. */
PfStatus pf_fix(PfWorkspace *ws, int32_t j, double value, PfFixReason why);

/* Sets a bound of column j. A tighter bound must be implied by row `proof` and the
 * current bounds of its other columns; a looser one requires that row `proof`
 * implies the current bound. */
PfStatus pf_bound(PfWorkspace *ws, int32_t j, PfSide side, double value,
                  int32_t proof);

/* Sets a side of row i. With proof = -1 the side is relaxed to infinity, which
 * requires that the activity of row i implies it. Otherwise row i is `ratio` times
 * row `proof` and the new side is implied by the matching side of row `proof`. */
PfStatus pf_side(PfWorkspace *ws, int32_t i, PfSide side, double value,
                 int32_t proof, double ratio);

typedef enum
{
    PF_DROP_EMPTY,     /* the row has no entries and its sides contain zero */
    PF_DROP_REDUNDANT, /* the activity of the row lies within its sides */
    PF_DROP_PARALLEL,  /* the row is a multiple of one row, whose sides imply its
                          own */
    PF_DROP_DEPENDENT  /* the row is a combination of equality rows, whose
                          right-hand sides, combined, lie within its sides */
} PfDropReason;

/* A combination of rows, sum_k weight[k] * row row[k] for k < count: the proof of
 * a dropped row, which it equals. EMPTY and REDUNDANT take none (NULL), PARALLEL
 * one row, whose weight is the ratio, and DEPENDENT any number of rows. */
typedef struct
{
    int32_t count;
    const int32_t *row;
    const double *weight;
} PfCombination;

/* Removes row i, which the remaining problem implies for the reason `why`, with
 * `proof` where the reason needs one. A DEPENDENT combination holds to the
 * tolerance nm.dependency, with weights no larger than nm.weight (drop_row.c). */
PfStatus pf_drop_row(PfWorkspace *ws, int32_t i, PfDropReason why,
                     const PfCombination *proof);

/* Eliminates column j through the row `row`: x_j = (b - sum_k a_k x_k) / a_j, with b
 * the side of an equality row, or the side of an inequality row that the cost of
 * x_j, a singleton column, settles. The finite bounds of x_j that the row does not
 * imply become sides of the row, or bounds of the other column when the row has two
 * entries. */
PfStatus pf_substitute(PfWorkspace *ws, int32_t j, int32_t row);

/* Whether the cost of column j, a linear singleton of the inequality row `row`,
 * settles a side of the row for pf_substitute (the pivot test aside). */
bool pf_substitute_settles_side(const PfWorkspace *ws, int32_t j, int32_t row);

/* A singleton column without finite bounds, whose pivot pf_substitute does not test:
 * nothing of its row is left, no other row receives it, and x_j, computed from the
 * row in recovery, has no bound that a small pivot could make it miss. */
static inline bool pf_free_singleton(const PfWorkspace *ws, int32_t j)
{
    return pf_ws_col_len(ws, j) == 1 && !pf_finite(ws->col_lo[j]) &&
           !pf_finite(ws->col_hi[j]);
}

/* Merges parallel columns: column `drop` is `scale` times column `keep` in A and in
 * the cost; x_keep takes the role of x_keep + scale * x_drop. */
PfStatus pf_merge(PfWorkspace *ws, int32_t keep, int32_t drop, double scale);

/* Moves column j to infinity in direction `side`: possible when its cost is zero and
 * nothing blocks that direction. Its rows can always be satisfied and are removed
 * with it. */
PfStatus pf_fix_at_infinity(PfWorkspace *ws, int32_t j, PfSide side);

/* Projects column j out of the problem (Fourier–Motzkin): x_j is linear, its cost
 * zero within nm.zero, and its rows are inequalities. Its rows go, and each pair of
 * them (or of a row and the bounds of x_j) that bounds x_j on opposite sides
 * becomes one generated row, unless the bounds of its columns imply it. Rejected
 * when the change of nnz(A) would exceed max_fill, the rows generated would exceed
 * the rows removed by more than max_rows, or more than max_pairs pairs would be
 * combined (project.c). */
PfStatus pf_project(PfWorkspace *ws, int32_t j, int64_t max_fill, int32_t max_rows,
                    int32_t max_pairs);

/* ---- Proofs ------------------------------------------------------------- */

/* Returns PF_INFEASIBLE when the activity of row i cannot meet its sides,
 * PF_REJECTED otherwise. A proof changes nothing; it ends the presolve. */
PfStatus pf_prove_infeasible_row(const PfWorkspace *ws, int32_t i);

/* Returns PF_UNBOUNDED when column j is linear and its cost improves in a direction
 * in which its bound is infinite and no row blocks it: the problem is then unbounded
 * if it is feasible. PF_REJECTED otherwise. */
PfStatus pf_prove_unbounded_column(const PfWorkspace *ws, int32_t j);

/* ---- Recovery ----------------------------------------------------------- */

/* The point being recovered, in the workspace's index space: x and z over the
 * columns, y over the rows including generated ones. */
typedef struct
{
    PreFOSRecovery kind;
    double tolerance;
    double *x, *y, *z;
} PfRecoverState;

typedef void (*PfUndo)(const PfRecord *record, PfRecoverState *state);

enum
{
    PF_CAN_PRIMAL = 1u << 0,
    PF_CAN_DUAL = 1u << 1,      /* standard multipliers */
    PF_CAN_FACE_DUAL = 1u << 2, /* normals valid only on an exposed face */
    PF_CAN_FARKAS = 1u << 3,
    PF_CAN_RAY = 1u << 4
};

/* How each kind of record is inverted. An undo function may be NULL when it has
 * nothing to do; capabilities say which recoveries the record supports at all. */
typedef struct
{
    const char *name;
    unsigned capabilities;
    PfUndo primal, dual, farkas, ray;
} PfRecordOps;

const PfRecordOps *pf_record_ops(PfRecordKind kind);

#endif
