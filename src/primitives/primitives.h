/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The primitives: the only transformations of the workspace.
 *
 * Each primitive checks its own precondition with the workspace's current data. If
 * it does not hold, the primitive returns SP_REJECTED and changes nothing; otherwise
 * it records its inverse on the tape and applies itself. Every primitive is an
 * equivalence on its own (or keeps an optimal solution, for fixings justified by the
 * objective), so any sequence of accepted primitives leaves a problem from which the
 * original can be recovered. */

#ifndef SP_PRIMITIVES_H
#define SP_PRIMITIVES_H

#include "core/equitable.h"
#include "core/support.h"
#include "core/workspace.h"
#include "snapshot.h"
#include "tape.h"
#include <spruce/spruce.h>

/* ---- The primitives ----------------------------------------------------- */

typedef enum
{
    SP_FIX_BOUNDS, /* the bounds of the column coincide (sp_closed) */
    SP_FIX_DUAL,   /* nothing stops the column from moving to the bound its cost
                      prefers */
    SP_FIX_EMPTY   /* an empty column (sp_empty_column): the minimizer of its
                      objective term over its bounds */
} SpFixReason;

/* A column in no row whose objective is its own: linear, or with its diagonal as its
 * one entry of Q and in no other term. Its value minimizes q_jj x^2 / 2 + c_j x over
 * its bounds: the best bound, or zero, for a linear column. */
static inline bool sp_empty_column(const SpWorkspace *ws, int32_t j)
{
    const SpColTag tag = ws->col_tag[j];
    if (sp_ws_col_len(ws, j) > 0) return false;
    if (sp_col_linear(tag)) return true;
    return !(tag & (SP_COL_IN_CONE | SP_COL_IN_R | SP_COL_IN_G)) &&
           sp_matrix_len(&ws->Q, j) == 1 && sp_matrix_cols(&ws->Q, j)[0] == j;
}

/* x_j := value; refused for a coordinate of a direct cone. A column of G leaves
 * value times its column in h. */
SpStatus sp_fix(SpWorkspace *ws, int32_t j, double value, SpFixReason why);

/* The proof of a bound may be a row of A, named by its index, or a row r of G whose
 * coordinate has e_r in K_k*, k its affine cone (sp_support_unit): the valid
 * inequality g_r'x >= -h_r, named by sp_affine_proof(r), below -1. */
static inline int32_t sp_affine_proof(int32_t r)
{
    return -2 - r;
}

/* Sets a bound of column j, not a coordinate of a direct cone. A tighter bound must
 * be implied by the proof, a row of A or of G (sp_affine_proof), over the current
 * bounds of its other columns and the supports of its slices (its extent,
 * support.h); a looser one requires that the proof so implies the current bound. */
SpStatus sp_bound(SpWorkspace *ws, int32_t j, SpSide side, double value,
                  int32_t proof);

/* Relaxes, column by column in the order of cols[k], k < count, each finite bound
 * of x_j that a row of A implies over the current bounds of its other columns and
 * the supports of its slices, as sp_bound relaxes one: the upper bound, then the
 * lower, each proved by the shortest such row of two entries or more (the lowest on
 * ties) and checked against the workspace as the relaxations before it left it.
 * The bounds a relaxation of the batch read stay: a later column's bound that one
 * of its proofs read is not relaxed. Columns that are not live, coordinates of
 * direct cones, or closed (sp_closed) keep their bounds. One bound record per
 * relaxation. SP_REJECTED when none is relaxed, with nothing changed. */
SpStatus sp_relax_bounds(SpWorkspace *ws, int64_t count, const int32_t *cols);

/* Sets a side of row i. With proof = -1 the side is relaxed to infinity, which
 * requires that the extent of row i implies it. Otherwise row i is `ratio` times
 * row `proof` and the new side is implied by the matching side of row `proof`. */
SpStatus sp_side(SpWorkspace *ws, int32_t i, SpSide side, double value,
                 int32_t proof, double ratio);

/* Inequality row i becomes an equation at the side to which its linear column x_j
 * brings it (sp_settled_side); the bound of x_j that way, if any, which the row
 * implies, goes (side.c). */
SpStatus sp_settle(SpWorkspace *ws, int32_t i, int32_t j);

/* Whether some optimum has inequality row i at a side, *side, because of x_j, with
 * coefficient a in it: nothing but the row stops x_j from moving there, its bound
 * that way being infinite or implied by the row, up to rounding, and its cost does
 * not oppose the move; and a is a sizable part of the row (nm.pivot). */
bool sp_settled_side(const SpWorkspace *ws, int32_t i, int32_t j, double a,
                     SpSide *side);

typedef enum
{
    SP_DROP_EMPTY,     /* the row has no entries and its sides contain zero */
    SP_DROP_REDUNDANT, /* the extent of the row lies within its sides */
    SP_DROP_PARALLEL,  /* the row is a multiple of one row, whose sides imply its
                          own */
    SP_DROP_DEPENDENT  /* the row is a combination of equality rows, whose
                          right-hand sides, combined, lie within its sides */
} SpDropReason;

/* A combination of rows, sum_k weight[k] * row row[k] for k < count: the proof of
 * a dropped row, which it equals. EMPTY and REDUNDANT take none (NULL), PARALLEL
 * one row, whose weight is the ratio, and DEPENDENT any number of rows. */
typedef struct
{
    int32_t count;
    const int32_t *row;
    const double *weight;
} SpCombination;

/* Removes row i, which the remaining problem implies for the reason `why`, with
 * `proof` where the reason needs one. A DEPENDENT combination holds to the
 * tolerance nm.dependency, with weights no larger than nm.weight (drop_row.c). */
SpStatus sp_drop_row(SpWorkspace *ws, int32_t i, SpDropReason why,
                     const SpCombination *proof);

/* Eliminates column j through the row `row`: x_j = (b - sum_k a_k x_k) / a_j, with b
 * the side of an equality row, or the side of an inequality row that the cost of
 * x_j, a linear singleton column, settles. The finite bounds of x_j that the row
 * does not imply become sides of the row, or bounds of the other column when the row
 * has two entries; the objective and the rows of G that hold x_j are rewritten along
 * x_j (substitute.c). Rejected when nnz(A) + nnz(upper triangle of Q) + nnz(G) would
 * grow by more than `fill_limit`. */
SpStatus sp_substitute(SpWorkspace *ws, int32_t j, int32_t row, int32_t fill_limit);

/* Whether the cost of column j, a linear singleton of the inequality row `row`,
 * settles a side of the row for sp_substitute (the pivot test aside). */
bool sp_substitute_settles_side(const SpWorkspace *ws, int32_t j, int32_t row);

/* sp_substitute for the elimination rule: `row` is an equality and the pivot reaches
 * nm.pivot of the largest entry of column j as well as of the row. The bounds of x_j
 * that its rows imply (sp_implied_sides) are left out: with none left the row goes,
 * otherwise it stays as a bound row. No combination, into a row of A or of G, may
 * write an entry below nm.tiny times the largest entry of its row, and the rows of G
 * may not gain entries in all. Rejected otherwise, or beyond the fill limit (the
 * kept row counted), with nothing changed. */
SpStatus sp_eliminate(SpWorkspace *ws, int32_t j, int32_t row, int32_t fill_limit);

/* Eliminates `count` columns as one decision: cols[k] through the equality row
 * rows[k], as sp_eliminate would take each with x_j implied free, so that nothing of
 * the rows is left, for members that do not read what another writes: no row of a
 * pivot column, in A or in G, holds another pivot column, and no two pivot columns
 * share an entry of Q. Commits only when the change of nnz(A) + nnz(upper triangle
 * of Q) + nnz(G) of the whole block, counted exactly before anything is written, is
 * at most `fill_limit`, and the composition keeps the Hessian within
 * nm.hessian_growth (eliminate_block.c); then applies the members in order, one
 * substitution record each. Rejected otherwise, with nothing changed. */
SpStatus sp_eliminate_block(SpWorkspace *ws, int32_t count, const int32_t *cols,
                            const int32_t *rows, int64_t fill_limit);

/* The bound on x_j, with coefficient a in row i of A, or in row i of G (`affine`,
 * the row g_i'x >= -h_i), that the row implies on `side` from the current bounds of
 * its other columns and the supports of its slices: the side of the row that bounds
 * a x_j that way, less the extreme extent of the others (support.h), divided by a;
 * infinite when either is. The slices are read only for a finite side. */
static inline double sp_line_implied_bound(const SpWorkspace *ws, bool affine,
                                           int32_t i, int32_t j, double a,
                                           SpSide side)
{
    const bool upper_from_hi = (side == SP_UPPER) == (a > 0.0);
    const double none = side == SP_UPPER ? SP_INF : -SP_INF;
    const double row_side = affine ? (upper_from_hi ? SP_INF : sp_affine_side(ws, i))
                            : upper_from_hi ? ws->row_hi[i]
                                            : ws->row_lo[i];
    if (!sp_finite(row_side)) return none;
    const double rest = upper_from_hi
                            ? sp_line_extent_min_without(ws, affine, i, j, a)
                            : sp_line_extent_max_without(ws, affine, i, j, a);
    if (!sp_finite(rest)) return none;
    return (row_side - rest) / a;
}

static inline double sp_implied_bound(const SpWorkspace *ws, int32_t i, int32_t j,
                                      double a, SpSide side)
{
    return sp_line_implied_bound(ws, false, i, j, a, side);
}

/* Which bounds of x_j are implied by one of its rows (sp_implied_bound), within
 * tolerance at the scale of x_j; an infinite bound counts as implied. The rows
 * hold x_j within such a bound, so a substitution may leave it out. The
 * comparison is made on x_j, not on the rows: a row in which x_j has a small
 * coefficient implies its bounds only as far as the row's tolerance, divided by
 * that coefficient, allows. */
void sp_implied_sides(const SpWorkspace *ws, int32_t j, bool *lower, bool *upper);

/* Whether both bounds of x_j are implied (sp_implied_sides): x_j is implied free.
 * The rows are read for the lower bound, and for the upper one only when the lower
 * one is implied: a column whose lower bound no row implies, as most bounded columns
 * of a screen, costs one test per row rather than two. */
bool sp_implied_free(const SpWorkspace *ws, int32_t j);

/* A singleton column outside the quadratic terms and G: no other row, nor Q, R or
 * G, receives its row. The substitution writes nothing but the bounds of x_j into
 * the row's sides (or into the bounds of the other column of a row of two entries,
 * which is the same constraint), or removes the row with a free x_j; and the
 * objective takes -c_j / a_j times the row, exactly, as the row's multiplier takes
 * -c_j / a_j. The objective is the one receiver whose scale the pivot must keep
 * (sp_unreceived_pivot). What a small pivot puts at risk besides is x_j itself,
 * which recovery computes from the row: a reduced point that misses a side of the
 * row by d misses the bound of x_j by d / |a_j|. The record of a pivot below
 * nm.pivot of its row clips x_j into its bounds (sp_clipped_singleton), so that the
 * miss stays in the row, as large as the reduced point left it. */
static inline bool sp_unreceived_singleton(const SpWorkspace *ws, int32_t j)
{
    return sp_ws_col_len(ws, j) == 1 && !sp_col_quadratic(ws->col_tag[j]) &&
           !(ws->col_tag[j] & SP_COL_IN_G);
}

/* Whether x_j, a singleton column whose row only the objective receives
 * (sp_unreceived_singleton), may pivot with coefficient a below nm.pivot of a row
 * whose entries reach `largest` in magnitude. The objective takes -c_j / a times the
 * row, entries up to |c_j| largest / |a|, and the row's multiplier -c_j / a, which a
 * pivot of nm.pivot of the row would keep within |c_j| / nm.pivot. Of a free x_j the
 * problem holds them already: every dual solution has y_i = -c_j / a and z_j = 0. A
 * bound lets z_j take a part of c_j, so that y_i may be small where the substitution
 * puts -c_j / a: the entries must then stay within growth times the objective's
 * scale, the largest |c_k| of the input (cost_scale), as a receiving row keeps what
 * it takes within growth times its own entry. The scale is the objective's, not
 * |c_j|: what a tiny cost writes is measured against the objective it joins. A cost
 * of zero writes nothing and passes. */
static inline bool sp_unreceived_pivot(const SpWorkspace *ws, int32_t j, double a,
                                       double largest)
{
    return (!sp_finite(ws->col_lo[j]) && !sp_finite(ws->col_hi[j])) ||
           fabs(ws->c[j]) * largest <= ws->nm.growth * ws->cost_scale * fabs(a);
}

/* Whether x_j, with coefficient a in a row whose entries reach `largest` in
 * magnitude, is a singleton that only sp_unreceived_pivot admits, by the
 * objective's scale, and that has a bound to keep: a finite bound, and a pivot
 * below nm.pivot of the row. Its substitution leaves the row as a bound row of which
 * x_j was a small part, and its record clips x_j into its bounds (substitute.c,
 * SUB_CLIPPED). Of an equality row, elimination takes it, as a bound row that waits
 * for the free pivots, rather than the singleton columns: the row's other columns
 * hold its weight, and one of them may pivot on the equality (elimination.c). */
static inline bool sp_clipped_singleton(const SpWorkspace *ws, int32_t j, double a,
                                        double largest)
{
    return fabs(a) < ws->nm.pivot * largest && sp_unreceived_singleton(ws, j) &&
           (sp_finite(ws->col_lo[j]) || sp_finite(ws->col_hi[j])) &&
           sp_unreceived_pivot(ws, j, a, largest);
}

/* Whether x_j, with coefficient a, is an acceptable pivot of a row that other lines
 * receive, whose entries reach `largest` in magnitude (x_j included) and whose other
 * entries sum to `others` in magnitude. The pivot must be a sizable part of the row,
 * which keeps what the objective takes within |c_j| / nm.pivot; the other rows, of A
 * or of G, receive the row, so the substitution coefficients a_k / a_j, which scale
 * their entries, must sum to at most `growth`; and when Q or R receives it, the
 * reduced Hessian T'HT, T = [I; e'], whose entries grow by up to (1 + max |a_k /
 * a_j|)^2 times the largest they combine, must stay within `hessian_growth`. */
static inline bool sp_received_pivot(const SpWorkspace *ws, int32_t j, double a,
                                     double largest, double others)
{
    const double pivot = fabs(a);
    if (pivot < ws->nm.pivot * largest || others > ws->nm.growth * pivot)
        return false;
    const bool quadratic = sp_col_quadratic(ws->col_tag[j]);
    const double spread = 1.0 + largest / pivot;
    return !quadratic || spread * spread <= ws->nm.hessian_growth;
}

/* Whether x_j, with coefficient a, is an acceptable pivot of a row whose entries
 * reach `largest` in magnitude and whose other entries sum to `others`:
 * sp_received_pivot, unless only the objective receives the row
 * (sp_unreceived_singleton), whose pivot needs to be a sizable part of the row or to
 * keep the objective's scale (sp_unreceived_pivot), and nothing else. */
static inline bool sp_substitution_pivot(const SpWorkspace *ws, int32_t j, double a,
                                         double largest, double others)
{
    if (!sp_unreceived_singleton(ws, j))
        return sp_received_pivot(ws, j, a, largest, others);
    return fabs(a) >= ws->nm.pivot * largest ||
           sp_unreceived_pivot(ws, j, a, largest);
}

/* Merges parallel columns: column `drop` is `scale` times column `keep` in A and in
 * the cost; x_keep takes the role of x_keep + scale * x_drop. */
SpStatus sp_merge(SpWorkspace *ws, int32_t keep, int32_t drop, double scale);

/* Moves column j to infinity in direction `side`: possible when its cost is zero and
 * nothing blocks that direction. Its rows can always be satisfied and are removed
 * with it. */
SpStatus sp_fix_at_infinity(SpWorkspace *ws, int32_t j, SpSide side);

/* Projects column j out of the problem (Fourier–Motzkin): x_j is linear, its cost
 * zero within nm.zero, and its rows are inequalities. Its rows go, and each pair of
 * them (or of a row and the bounds of x_j) that bounds x_j on opposite sides
 * becomes one generated row, unless the bounds of its columns imply it. Rejected
 * when the change of nnz(A) would exceed max_fill, the rows generated would exceed
 * the rows removed by more than max_rows, or more than max_pairs pairs would be
 * combined (project.c). */
SpStatus sp_project(SpWorkspace *ws, int32_t j, int64_t max_fill, int32_t max_rows,
                    int32_t max_pairs);

/* How restrict_cone proves the face or section to which it reduces a cone
 * (restrict_cone.c). */
typedef enum
{
    SP_RESTRICT_ORTHANT = 0, /* affine cone k is an orthant: its rows go to A */
    SP_RESTRICT_EXPOSED,     /* side `side` of row `row` of A exposes a face */
    SP_RESTRICT_STRUCTURAL,  /* rows of G, empty with h exactly 0, expose a face */
    SP_RESTRICT_SECTION,     /* tail coordinates, or POW z, are zero */
    SP_RESTRICT_EMPTY        /* coordinates in no term project out */
} SpRestrictForm;

/* The proof of a restriction. EXPOSED: row `row` of A and its side `side`, or
 * several rows that each expose a face of cone k, their list naming each with its
 * side (sp_exposed_entry), which expose the intersection.
 * STRUCTURAL: rows of G of cone k, each without an entry and with h exactly 0, whose
 * unit vectors sum to a σ in K* that exposes the face. SECTION: per coordinate, a
 * row of A of one entry with sides exactly 0 (a direct cone) or an identically zero
 * row of G (an affine cone). Either list is `rows[count]`, or `row` alone when count
 * is 0. ORTHANT and EMPTY take none. */
typedef struct
{
    SpRestrictForm form;
    int32_t row;
    SpSide side;
    int32_t count;
    const int32_t *rows;
} SpConeProof;

/* Reduces cone k to the face or section its proof establishes, exactly, on the
 * stored data (restrict_cone.c). Coordinates that the face makes zero leave the
 * problem at 0 (direct) or leave G (affine: removed when identically zero, else
 * moved to A as equalities); orthant ones leave the cone (bounds 0, or rows of A);
 * the rest is the reduced cone, which keeps the index k. */
SpStatus sp_restrict_cone(SpWorkspace *ws, int32_t k, const SpConeProof *proof);

/* An entry of an EXPOSED list: i for the upper side of row i, -1 - i for its lower
 * side. */
static inline int32_t sp_exposed_entry(int32_t i, SpSide side)
{
    return side == SP_UPPER ? i : -1 - i;
}

/* restrict_cone ORTHANT of every live affine orthant cone: the last step of the
 * build, before any rule runs, so that the rules see such cones as rows of A. */
SpStatus sp_restrict_orthants(SpWorkspace *ws);

/* Replaces PSD cone k by the blocks of the graph on its matrix indices whose edges
 * are its off-diagonal coordinates that are not structurally zero (split_cone.c);
 * rejected unless there are two blocks or more. */
SpStatus sp_split_cone(SpWorkspace *ws, int32_t k);

/* Reduces PSD cone k, direct, of order n, to the face {X : Xu = 0} that side `side`
 * of row `row` forces, a cone of order n - 1 (restrict_kernel.c): the row's slice on
 * k is w uu' up to the rounding of sqrt 2 (sp_geometry_kernel), its other slices are
 * supported toward the side or are such slices of their cones, and its box columns
 * sit at bounds exactly 0 toward it. `pivot`, the column of a diagonal X_pp with p
 * in supp u, names the matrix index whose row and column of X are substituted out
 * through Xu = 0. Rejected, with nothing changed, unless those n columns have
 * infinite bounds and no entry in Q, R or G, or when nnz(A) + nnz(c) would grow by
 * more than `fill_limit`. */
SpStatus sp_restrict_kernel(SpWorkspace *ws, int32_t k, int32_t row, SpSide side,
                            int32_t pivot, int64_t fill_limit);

/* Merges indices of PSD cone k, direct, whose 2 x 2 principal minors rows hold at
 * zero (restrict_kernel.c, the same record): pair e has rows[3e], rows[3e + 1] and
 * rows[3e + 2], live equalities of one entry with finite sides that fix X_ij, X_ii
 * = a > 0 and X_jj = b > 0 with X_ij^2 = ab up to the rounding of sqrt 2
 * (sp_geometry_singular_minor). The first `tree` pairs form a forest: the parent i
 * of each is a root or the child of an earlier pair, its child j is new. Each child
 * leaves, its row and column of X a multiple of its root's, sign(X_ij) sqrt(b / a)
 * along each pair. The `extra` pairs after them change nothing; they only add their
 * proof terms to the record's repair: i and j of each lie in one tree, and the pair
 * agrees with the tree's ratios (sp_geometry_merge_consistent). With `input_rows`,
 * every row is a row of the input, unchanged (sp_ws_input_row). Rejected, with
 * nothing changed, when a pair fails its test, or unless every column of the rows
 * and columns of the children has infinite bounds and no entry in Q, R or G. */
SpStatus sp_merge_indices(SpWorkspace *ws, int32_t k, int32_t tree, int32_t extra,
                          const int32_t *rows, bool input_rows);

/* Folds the problem along an equitable partition of its live lines (fold.c): the
 * first line of each class stands for the others, which go, and every line in none
 * for itself. `cols` are classes of columns outside direct cones; those of a class
 * of `cones`, direct and alike, join slot by slot. The partition is checked on the
 * stored data: the own data of the lines of a class are equal, their sums in every
 * class of the lines they cross equal up to rounding (sp_coincide), and every column
 * of Q that joins another is dominated by its diagonal entry (sp_quad_dominant).
 * Rejected otherwise, with nothing changed. */
SpStatus sp_fold(SpWorkspace *ws, const SpClasses *rows, const SpClasses *cols,
                 const SpClasses *cones);

/* ---- Proofs ------------------------------------------------------------- */

/* Returns SP_INFEASIBLE when the extent of row i cannot meet its sides, or, for
 * sp_affine_proof(r), when that of row r of G, with e_r in K_k*, cannot reach -h_r;
 * SP_REJECTED otherwise. A proof changes nothing; it ends the presolve. */
SpStatus sp_prove_infeasible_row(const SpWorkspace *ws, int32_t i);

/* Returns SP_UNBOUNDED when column j is linear and its cost improves in a direction
 * in which its bound is infinite and no row blocks it: the problem is then unbounded
 * if it is feasible. SP_REJECTED otherwise. */
SpStatus sp_prove_unbounded_column(const SpWorkspace *ws, int32_t j);

/* Returns SP_UNBOUNDED when every coordinate of direct cone k is empty (in no row,
 * Q, R or G) and a direction of K, certified, has c'x < 0, certified: the problem is
 * then unbounded if it is feasible. Else SP_REJECTED. */
SpStatus sp_prove_unbounded_cone(const SpWorkspace *ws, int32_t k);

/* Returns SP_INFEASIBLE when row r of G has no entry, e_r lies in K* of its cone,
 * and h_r < 0 beyond the feasibility tolerance: the coordinate is the constant h_r,
 * outside the cone. SP_REJECTED otherwise. */
SpStatus sp_prove_infeasible_affine(const SpWorkspace *ws, int32_t r);

/* ---- Recovery ----------------------------------------------------------- */

/* The point being recovered, in the workspace's index space: x and z over the
 * columns, y over the rows including generated ones, affine_z (the multipliers ẑ)
 * over every input coordinate of G, a row of G or not. w = D(Rx + h_R) over the rows
 * of R, which fixing and substitution keep the same at every stage: the part of the
 * gradient that the factor term gives a column r of R is r'w. w is NULL without R,
 * and affine_z without G or for a request that does not use it. An inverse that
 * cannot meet the request at the caller's tolerance, such as a repair that finds no
 * multiplier (restrict_cone.c), sets `failed`. */
typedef struct
{
    SpruceRecovery kind;
    double tolerance;
    double *x, *y, *z;
    const double *w;
    double *affine_z;
    bool face_normals; /* normals valid only on a face are accepted */
    /* With face_normals, per column, when not NULL: 1 for a coordinate that is zero
     * on a face whose normal the replay returned so far, which a kernel face's
     * repair leaves out with its matrix index (restrict_kernel.c), as
     * spruce_evaluate_faces leaves it out. */
    uint8_t *zero_on_face;
    bool failed;
} SpRecoverState;

/* r'w for a column of R with the `count` entries (row, r); zero without R. */
static inline double sp_factor_gradient(const SpRecoverState *s, int64_t count,
                                        const int32_t *row, const double *r)
{
    double sum = 0.0;
    for (int64_t k = 0; s->w && k < count; ++k) sum += r[k] * s->w[row[k]];
    return sum;
}

/* g'ẑ for a column of G with the `count` entries (row of G, g); zero without ẑ. */
static inline double sp_affine_gradient(const SpRecoverState *s, int64_t count,
                                        const int32_t *row, const double *g)
{
    double sum = 0.0;
    for (int64_t k = 0; s->affine_z && k < count; ++k)
        sum += g[k] * s->affine_z[row[k]];
    return sum;
}

typedef void (*SpUndo)(const SpRecord *record, SpRecoverState *state);

enum
{
    SP_CAN_PRIMAL = 1u << 0,
    SP_CAN_DUAL = 1u << 1,      /* standard multipliers */
    SP_CAN_FACE_DUAL = 1u << 2, /* normals valid only on an exposed face */
    SP_CAN_FARKAS = 1u << 3,
    SP_CAN_RAY = 1u << 4,
    /* standard multipliers (DUAL, FARKAS) through a repair that may fail, setting
     * SpRecoverState.failed */
    SP_CAN_REPAIR = 1u << 5
};

/* How each kind of record is inverted. An undo function may be NULL when it has
 * nothing to do; capabilities say which recoveries the records of the kind support
 * at all. */
typedef struct
{
    const char *name;
    unsigned capabilities;
    SpUndo primal, dual, farkas, ray;
} SpRecordOps;

const SpRecordOps *sp_record_ops(SpRecordKind kind);

/* The recoveries one record supports: its kind's, or, for a kind whose records
 * differ (the forms of restrict_cone), the record's own. */
unsigned sp_record_capabilities(const SpRecord *record);

/* Those of a record of restrict_cone, by its form and face. */
unsigned sp_restrict_cone_capabilities(const SpRecord *record);

/* The classes of columns of a record of fold, one per call, *at = 0 at the first:
 * the number of columns of the next, listed from *cols on with the one that stands
 * for them first; 0 after the last. */
int32_t sp_fold_class(const SpRecord *record, int64_t *at, const int32_t **cols);

#endif
