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

#include "core/support.h"
#include "core/workspace.h"
#include "snapshot.h"
#include "tape.h"
#include <PreFOS/PreFOS.h>

/* ---- The primitives ----------------------------------------------------- */

typedef enum
{
    PF_FIX_BOUNDS, /* the bounds of the column coincide (pf_closed) */
    PF_FIX_DUAL,   /* nothing stops the column from moving to the bound its cost
                      prefers */
    PF_FIX_EMPTY   /* an empty column (pf_empty_column): the minimizer of its
                      objective term over its bounds */
} PfFixReason;

/* A column in no row whose objective is its own (design §7): linear, or with its
 * diagonal as its one entry of Q and in no other term. Its value minimizes q_jj x^2
 * / 2 + c_j x over its bounds: the best bound, or zero, for a linear column. */
static inline bool pf_empty_column(const PfWorkspace *ws, int32_t j)
{
    const PfColTag tag = ws->col_tag[j];
    if (pf_ws_col_len(ws, j) > 0) return false;
    if (pf_col_linear(tag)) return true;
    return !(tag & (PF_COL_IN_CONE | PF_COL_IN_R | PF_COL_IN_G)) &&
           pf_matrix_len(&ws->Q, j) == 1 && pf_matrix_cols(&ws->Q, j)[0] == j;
}

/* x_j := value; refused for a coordinate of a direct cone. A column of G leaves
 * value times its column in h. */
PfStatus pf_fix(PfWorkspace *ws, int32_t j, double value, PfFixReason why);

/* The proof of a bound may be a row of A, named by its index, or a row r of G whose
 * coordinate has e_r in K_k*, k its affine cone (pf_support_unit): the row g_r'x >=
 * -h_r, the proof (k, e_r) of design §7, named by pf_affine_proof(r), below -1. */
static inline int32_t pf_affine_proof(int32_t r)
{
    return -2 - r;
}

/* Sets a bound of column j, not a coordinate of a direct cone. A tighter bound must
 * be implied by the proof, a row of A or of G (pf_affine_proof), over the current
 * bounds of its other columns and the supports of its slices (its extent, design
 * §6.8); a looser one requires that the proof so implies the current bound. */
PfStatus pf_bound(PfWorkspace *ws, int32_t j, PfSide side, double value,
                  int32_t proof);

/* Relaxes, column by column in the order of cols[k], k < count, each finite bound
 * of x_j that a row of A implies over the current bounds of its other columns and
 * the supports of its slices, as pf_bound relaxes one: the upper bound, then the
 * lower, each proved by the shortest such row of two entries or more (the lowest on
 * ties) and checked against the workspace as the relaxations before it left it.
 * The bounds a relaxation of the batch read stay: a later column's bound that one
 * of its proofs read is not relaxed. Columns that are not live, coordinates of
 * direct cones, or closed (pf_closed) keep their bounds. One bound record per
 * relaxation. PF_REJECTED when none is relaxed, with nothing changed. */
PfStatus pf_relax_bounds(PfWorkspace *ws, int64_t count, const int32_t *cols);

/* Sets a side of row i. With proof = -1 the side is relaxed to infinity, which
 * requires that the extent of row i implies it. Otherwise row i is `ratio` times
 * row `proof` and the new side is implied by the matching side of row `proof`. */
PfStatus pf_side(PfWorkspace *ws, int32_t i, PfSide side, double value,
                 int32_t proof, double ratio);

typedef enum
{
    PF_DROP_EMPTY,     /* the row has no entries and its sides contain zero */
    PF_DROP_REDUNDANT, /* the extent of the row lies within its sides */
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
 * x_j, a linear singleton column, settles. The finite bounds of x_j that the row
 * does not imply become sides of the row, or bounds of the other column when the
 * row has two entries; the objective and the rows of G that hold x_j are rewritten
 * along x_j (design §7). Rejected when nnz(A) + nnz(upper triangle of Q) + nnz(G)
 * would grow by more than `fill_limit`. */
PfStatus pf_substitute(PfWorkspace *ws, int32_t j, int32_t row, int32_t fill_limit);

/* Whether the cost of column j, a linear singleton of the inequality row `row`,
 * settles a side of the row for pf_substitute (the pivot test aside). */
bool pf_substitute_settles_side(const PfWorkspace *ws, int32_t j, int32_t row);

/* pf_substitute for EXHAUSTIVE elimination (design §8): `row` is an equality and
 * the pivot reaches nm.pivot of the largest entry of column j as well as of the
 * row. The bounds of x_j that its rows imply (pf_implied_sides) are left out: with
 * none left the row goes, otherwise it stays as a bound row. No combination, into a
 * row of A or of G, may write an entry below nm.tiny times the largest entry of its
 * row. Rejected otherwise, or beyond the fill limit (the kept row counted), with
 * nothing changed. */
PfStatus pf_eliminate(PfWorkspace *ws, int32_t j, int32_t row, int32_t fill_limit);

/* Eliminates `count` columns as one decision (design §8): cols[k] through the
 * equality row rows[k], as pf_eliminate would take each with x_j implied free, so
 * that nothing of the rows is left, for members that do not read what another
 * writes: no row of a pivot column, in A or in G, holds another pivot column, and
 * no two pivot columns share an entry of Q. Commits only when the change of nnz(A)
 * + nnz(upper triangle of Q) + nnz(G) of the whole block, counted exactly before
 * anything is written, is at most `fill_limit`, and the composition keeps the
 * Hessian within nm.hessian_growth (eliminate_block.c); then applies the members in
 * order, one substitution record each. Rejected otherwise, with nothing changed. */
PfStatus pf_eliminate_block(PfWorkspace *ws, int32_t count, const int32_t *cols,
                            const int32_t *rows, int64_t fill_limit);

/* The bound on x_j, with coefficient a in row i of A, or in row i of G (`affine`,
 * the row g_i'x >= -h_i), that the row implies on `side` from the current bounds of
 * its other columns and the supports of its slices: the side of the row that
 * bounds a x_j that way, less the extreme extent of the others (design §6.8),
 * divided by a; infinite when either is. The slices are read only for a finite
 * side. */
static inline double pf_line_implied_bound(const PfWorkspace *ws, bool affine,
                                           int32_t i, int32_t j, double a,
                                           PfSide side)
{
    const bool upper_from_hi = (side == PF_UPPER) == (a > 0.0);
    const double none = side == PF_UPPER ? PF_INF : -PF_INF;
    const double row_side = affine ? (upper_from_hi ? PF_INF : pf_affine_side(ws, i))
                            : upper_from_hi ? ws->row_hi[i]
                                            : ws->row_lo[i];
    if (!pf_finite(row_side)) return none;
    const double rest = upper_from_hi
                            ? pf_line_extent_min_without(ws, affine, i, j, a)
                            : pf_line_extent_max_without(ws, affine, i, j, a);
    if (!pf_finite(rest)) return none;
    return (row_side - rest) / a;
}

static inline double pf_implied_bound(const PfWorkspace *ws, int32_t i, int32_t j,
                                      double a, PfSide side)
{
    return pf_line_implied_bound(ws, false, i, j, a, side);
}

/* Which bounds of x_j are implied by one of its rows (pf_implied_bound), within
 * tolerance at the scale of x_j; an infinite bound counts as implied. The rows
 * hold x_j within such a bound, so a substitution may leave it out. The
 * comparison is made on x_j, not on the rows: a row in which x_j has a small
 * coefficient implies its bounds only as far as the row's tolerance, divided by
 * that coefficient, allows. */
void pf_implied_sides(const PfWorkspace *ws, int32_t j, bool *lower, bool *upper);

/* Whether both bounds of x_j are implied (pf_implied_sides): x_j is implied free.
 * The rows are read for the lower bound, and for the upper one only when the lower
 * one is implied: a column whose lower bound no row implies, as most bounded columns
 * of a screen, costs one test per row rather than two. */
bool pf_implied_free(const PfWorkspace *ws, int32_t j);

/* A singleton column outside the quadratic terms and G: no other row, nor Q, R or
 * G, receives its row. The substitution writes nothing but the bounds of x_j into
 * the row's sides (or into the bounds of the other column of a row of two entries,
 * which is the same constraint), or removes the row with a free x_j; and the
 * objective takes -c_j / a_j times the row, exactly, as the row's multiplier takes
 * -c_j / a_j. The objective is the one receiver whose scale the pivot must keep
 * (pf_unreceived_pivot). What a small pivot puts at risk besides is x_j itself,
 * which recovery computes from the row: a reduced point that misses a side of the
 * row by d misses the bound of x_j by d / |a_j|. The record of a pivot below
 * nm.pivot of its row clips x_j into its bounds (pf_clipped_singleton), so that the
 * miss stays in the row, as large as the reduced point left it. */
static inline bool pf_unreceived_singleton(const PfWorkspace *ws, int32_t j)
{
    return pf_ws_col_len(ws, j) == 1 && !pf_col_quadratic(ws->col_tag[j]) &&
           !(ws->col_tag[j] & PF_COL_IN_G);
}

/* Whether x_j, a singleton column whose row only the objective receives
 * (pf_unreceived_singleton), may pivot with coefficient a below nm.pivot of a row
 * whose entries reach `largest` in magnitude. The objective takes -c_j / a times the
 * row, entries up to |c_j| largest / |a|, and the row's multiplier -c_j / a; a pivot
 * of nm.pivot of the row would keep them within |c_j| / nm.pivot, as for any column.
 * Of a free x_j, the problem holds them already: every dual solution has y_i = -c_j
 * / a and z_j = 0, and the objective takes the reduced costs that y_i leaves (the
 * objective rows of leo1 or germanrr, of entries up to 9e7). A bound lets z_j take
 * a part of c_j, so that y_i may be small where the substitution puts -c_j / a: the
 * entries must then stay within growth times the objective's scale, the largest
 * |c_k| of the input (cost_scale), as a receiving row keeps what it takes within
 * growth times its own entry. The scale is the objective's, not |c_j|: a slack of
 * cost -1e-6 that puts 0.014 into an objective of 1 (SDPLIB arch) leaves it as it
 * was. A cost of zero writes nothing and passes. */
static inline bool pf_unreceived_pivot(const PfWorkspace *ws, int32_t j, double a,
                                       double largest)
{
    return (!pf_finite(ws->col_lo[j]) && !pf_finite(ws->col_hi[j])) ||
           fabs(ws->c[j]) * largest <= ws->nm.growth * ws->cost_scale * fabs(a);
}

/* Whether x_j, with coefficient a in a row whose entries reach `largest` in
 * magnitude, is a singleton that only pf_unreceived_pivot admits, by the
 * objective's scale, and that has a bound to keep: a finite bound, and a pivot
 * below nm.pivot of the row. Its substitution leaves the row as a bound row of which
 * x_j was a small part, and its record clips x_j into its bounds (substitute.c,
 * SUB_CLIPPED). Of an equality row, elimination takes it, as a bound row that waits
 * for the free pivots, rather than the singleton columns: the row's other columns
 * hold its weight, and one of them may pivot on the equality (elimination.c). */
static inline bool pf_clipped_singleton(const PfWorkspace *ws, int32_t j, double a,
                                        double largest)
{
    return fabs(a) < ws->nm.pivot * largest && pf_unreceived_singleton(ws, j) &&
           (pf_finite(ws->col_lo[j]) || pf_finite(ws->col_hi[j])) &&
           pf_unreceived_pivot(ws, j, a, largest);
}

/* Whether x_j, with coefficient a, is an acceptable pivot of a row that other lines
 * receive, whose entries reach `largest` in magnitude (x_j included) and whose other
 * entries sum to `others` in magnitude. The pivot must be a sizable part of the row,
 * which keeps what the objective takes within |c_j| / nm.pivot; the other rows, of A
 * or of G, receive the row, so the substitution coefficients a_k / a_j, which scale
 * their entries, must sum to at most `growth`; and when Q or R receives it, the
 * reduced Hessian T'HT, T = [I; e'], whose entries grow by up to (1 + max |a_k /
 * a_j|)^2 times the largest they combine, must stay within `hessian_growth`. */
static inline bool pf_received_pivot(const PfWorkspace *ws, int32_t j, double a,
                                     double largest, double others)
{
    const double pivot = fabs(a);
    if (pivot < ws->nm.pivot * largest || others > ws->nm.growth * pivot)
        return false;
    const bool quadratic = pf_col_quadratic(ws->col_tag[j]);
    const double spread = 1.0 + largest / pivot;
    return !quadratic || spread * spread <= ws->nm.hessian_growth;
}

/* Whether x_j, with coefficient a, is an acceptable pivot of a row whose entries
 * reach `largest` in magnitude and whose other entries sum to `others`:
 * pf_received_pivot, unless only the objective receives the row
 * (pf_unreceived_singleton), whose pivot needs to be a sizable part of the row or to
 * keep the objective's scale (pf_unreceived_pivot), and nothing else. */
static inline bool pf_substitution_pivot(const PfWorkspace *ws, int32_t j, double a,
                                         double largest, double others)
{
    if (!pf_unreceived_singleton(ws, j))
        return pf_received_pivot(ws, j, a, largest, others);
    return fabs(a) >= ws->nm.pivot * largest ||
           pf_unreceived_pivot(ws, j, a, largest);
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

/* How restrict_cone proves the face or section to which it reduces a cone (design
 * §7, restrict_cone). */
typedef enum
{
    PF_RESTRICT_ORTHANT = 0, /* affine cone k is an orthant: its rows go to A */
    PF_RESTRICT_EXPOSED,     /* side `side` of row `row` of A exposes a face */
    PF_RESTRICT_STRUCTURAL,  /* rows of G, empty with h exactly 0, expose a face */
    PF_RESTRICT_SECTION,     /* tail coordinates, or POW z, are zero */
    PF_RESTRICT_EMPTY,       /* coordinates in no term project out */
    PF_RESTRICT_REDUNDANT    /* the extents of the rows of G lie inside the cone */
} PfRestrictForm;

/* The proof of a restriction. EXPOSED: row `row` of A and its side `side`, or
 * several rows that each expose a face of cone k, their list naming each with its
 * side (pf_exposed_entry), which expose the intersection.
 * STRUCTURAL: rows of G of cone k, each without an entry and with h exactly 0, whose
 * unit vectors sum to a σ in K* that exposes the face. SECTION: per coordinate, a
 * row of A of one entry with sides exactly 0 (a direct cone) or an identically zero
 * row of G (an affine cone). Either list is `rows[count]`, or `row` alone when count
 * is 0. ORTHANT and EMPTY take none. */
typedef struct
{
    PfRestrictForm form;
    int32_t row;
    PfSide side;
    int32_t count;
    const int32_t *rows;
} PfConeProof;

/* Reduces cone k to the face or section its proof establishes, exactly, on the
 * stored data (design §7, restrict_cone.c): ORTHANT, EXPOSED, STRUCTURAL, SECTION
 * and EMPTY; REDUNDANT is rejected: the envelope rule that would prove it was
 * measured and not built (design §8). Coordinates that the face makes zero
 * leave the problem at 0 (direct) or leave G (affine: removed when identically
 * zero, else moved to A as equalities); orthant ones leave the cone (bounds 0, or
 * rows of A); the rest is the reduced cone, which keeps the index k. */
PfStatus pf_restrict_cone(PfWorkspace *ws, int32_t k, const PfConeProof *proof);

/* An entry of an EXPOSED list: i for the upper side of row i, -1 - i for its lower
 * side. */
static inline int32_t pf_exposed_entry(int32_t i, PfSide side)
{
    return side == PF_UPPER ? i : -1 - i;
}

/* restrict_cone ORTHANT of every live affine orthant cone: the last step of the
 * build, before any rule runs (design §6.6, §6.7). */
PfStatus pf_restrict_orthants(PfWorkspace *ws);

/* Replaces PSD cone k by the blocks of the graph on its matrix indices whose edges
 * are its off-diagonal coordinates that are not structurally zero (design §7,
 * split_cone.c); rejected unless there are two blocks or more. */
PfStatus pf_split_cone(PfWorkspace *ws, int32_t k);

/* ---- Proofs ------------------------------------------------------------- */

/* Returns PF_INFEASIBLE when the extent of row i cannot meet its sides, or, for
 * pf_affine_proof(r), when that of row r of G, with e_r in K_k*, cannot reach -h_r;
 * PF_REJECTED otherwise. A proof changes nothing; it ends the presolve. */
PfStatus pf_prove_infeasible_row(const PfWorkspace *ws, int32_t i);

/* Returns PF_UNBOUNDED when column j is linear and its cost improves in a direction
 * in which its bound is infinite and no row blocks it: the problem is then unbounded
 * if it is feasible. PF_REJECTED otherwise. */
PfStatus pf_prove_unbounded_column(const PfWorkspace *ws, int32_t j);

/* Returns PF_UNBOUNDED when every coordinate of direct cone k is empty (in no row,
 * Q, R or G) and a direction of K, certified, has c'x < 0, certified: the problem is
 * then unbounded if it is feasible (design §8, empty cones). Else PF_REJECTED. */
PfStatus pf_prove_unbounded_cone(const PfWorkspace *ws, int32_t k);

/* Returns PF_INFEASIBLE when row r of G has no entry, e_r lies in K* of its cone,
 * and h_r < 0 beyond the feasibility tolerance: the coordinate is the constant h_r,
 * outside the cone (design §8, zero affine coordinates). PF_REJECTED otherwise. */
PfStatus pf_prove_infeasible_affine(const PfWorkspace *ws, int32_t r);

/* ---- Recovery ----------------------------------------------------------- */

/* The point being recovered, in the workspace's index space: x and z over the
 * columns, y over the rows including generated ones, affine_z (the multipliers ẑ)
 * over every input coordinate of G, a row of G or not (design §6.1, §10). w = D(Rx +
 * h_R) over the rows of R, which fixing and substitution keep the same at every
 * stage (design §7): the part of the gradient that the factor term gives a column r
 * of R is r'w. w is NULL without R, and affine_z without G or for a request that
 * does not use it. An inverse that cannot meet the request at the caller's
 * tolerance, a repair that finds no multiplier (design §10), sets `failed`. */
typedef struct
{
    PreFOSRecovery kind;
    double tolerance;
    double *x, *y, *z;
    const double *w;
    double *affine_z;
    bool face_normals; /* normals valid only on a face are accepted (design §10) */
    bool failed;
} PfRecoverState;

/* r'w for a column of R with the `count` entries (row, r); zero without R. */
static inline double pf_factor_gradient(const PfRecoverState *s, int64_t count,
                                        const int32_t *row, const double *r)
{
    double sum = 0.0;
    for (int64_t k = 0; s->w && k < count; ++k) sum += r[k] * s->w[row[k]];
    return sum;
}

/* g'ẑ for a column of G with the `count` entries (row of G, g); zero without ẑ. */
static inline double pf_affine_gradient(const PfRecoverState *s, int64_t count,
                                        const int32_t *row, const double *g)
{
    double sum = 0.0;
    for (int64_t k = 0; s->affine_z && k < count; ++k)
        sum += g[k] * s->affine_z[row[k]];
    return sum;
}

typedef void (*PfUndo)(const PfRecord *record, PfRecoverState *state);

enum
{
    PF_CAN_PRIMAL = 1u << 0,
    PF_CAN_DUAL = 1u << 1,      /* standard multipliers */
    PF_CAN_FACE_DUAL = 1u << 2, /* normals valid only on an exposed face */
    PF_CAN_FARKAS = 1u << 3,
    PF_CAN_RAY = 1u << 4,
    /* standard multipliers (DUAL, FARKAS) through a repair that may fail, setting
     * PfRecoverState.failed (design §10) */
    PF_CAN_REPAIR = 1u << 5
};

/* How each kind of record is inverted. An undo function may be NULL when it has
 * nothing to do; capabilities say which recoveries the records of the kind support
 * at all. */
typedef struct
{
    const char *name;
    unsigned capabilities;
    PfUndo primal, dual, farkas, ray;
} PfRecordOps;

const PfRecordOps *pf_record_ops(PfRecordKind kind);

/* The recoveries one record supports: its kind's, or, for a kind whose records
 * differ (the forms of restrict_cone, design §7), the record's own. */
unsigned pf_record_capabilities(const PfRecord *record);

/* Those of a record of restrict_cone, by its form and face. */
unsigned pf_restrict_cone_capabilities(const PfRecord *record);

#endif
