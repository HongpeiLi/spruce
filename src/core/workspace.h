/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The workspace: the mutable problem during presolve.
 *
 * Rules read it; only primitives write it, and only through the maintenance
 * functions at the end of this header, which keep A and A' (and Q, R and R', G and
 * G') consistent, the activities, locks, coefficient epochs and cone tables current,
 * and report every change to the subscribers. Row and column indices are those of
 * the input problem throughout; rows a primitive generates are appended after the
 * input rows, and rows of G keep their input index to the end. */

#ifndef SP_WORKSPACE_H
#define SP_WORKSPACE_H

#include "changes.h"
#include "cones.h"
#include "matrix.h"
#include "model.h"
#include "numerics.h"
#include "tags.h"

typedef enum
{
    SP_LOWER = 0,
    SP_UPPER = 1
} SpSide;

/* Extreme activities of a row over the current bounds. `min` and `max` hold the
 * finite parts; contributions from infinite or huge bounds are counted instead. */
typedef struct
{
    double min, max;
    int32_t inf_min, inf_max;
    int32_t updates; /* incremental updates since the last exact computation */
    float top;       /* no less than the row's largest |entry|; 0: not known */
} SpActivity;

/* Scratch of a walk of the update of Q (quadratic.c): per column of e its entry of
 * q, the columns of e with such an entry, and the entries of q outside e; per
 * column of e, then per entry of q outside e, the entries its row gains, and, once
 * a count has ended, the rows that gain entries and how many each (grow, more). */
typedef struct
{
    SpDblVec qe;
    SpIntVec eq, only;
    SpIntVec gain, grow, more;
} SpQuadScratch;

/* The entries of a row in coordinates of direct cones: all of them, and those whose
 * coordinate weighs nonzero in the interior vector of its cone (sp_geometry_probe).
 * Each is infinite both ways in the row's activity. */
typedef struct
{
    int32_t entries, weighed;
} SpConeEntries;

/* Rows that forbid increasing (up) or decreasing (down) a column. */
typedef struct
{
    int32_t up, down;
} SpLocks;

struct SpTape;
struct SpSupport;

typedef struct SpWorkspace
{
    SpNumerics nm;
    SpStatus failed; /* sticky: set when a maintenance step runs out of memory */

    int32_t n, m;
    int32_t row_capacity; /* rows the row vectors hold; grows with generated rows */
    double *row_lo, *row_hi;
    SpRowTag *row_tag;
    double *col_lo, *col_hi;
    SpColTag *col_tag;
    double *c;
    double c0;
    /* The objective's scale: the largest |c_j| of the input. A row that only the
     * objective receives writes within growth times it (sp_unreceived_pivot); fixed,
     * so that the bound does not compound as the costs change. */
    double cost_scale;
    /* nnz(A) + nnz(Q) + nnz(G) of the input, with both triangles of Q: what growth
     * is measured against (elimination_fill_budget). A fold, which leaves another
     * problem of the same solutions, takes both scales with it: the costs of the
     * lines that joined add up, and the size falls by the share of the entries that
     * went. */
    double input_size;

    SpMatrix A, AT;
    SpMatrix
        Q; /* full symmetric pattern, n x n; 0 x 0 without a quadratic objective */
    /* The factor term (Rx + h_R)'D(Rx + h_R) / 2: R and R', 0 x 0 without one, and
     * the offset h_R per row of R, which starts at zero and is folded into c and c0
     * at emission. D is the input's. */
    SpMatrix R, RT;
    double *h_R;

    /* The rows of G: those of the coordinates of the affine cones that are not
     * identically zero, numbered in coordinate order; every other coordinate is 0
     * and holds nothing. G and G', stored as A and A', 0 x 0 without rows of G, with
     * per row of G its coordinate (the model's), its offset h, its activity over the
     * bounds (of g_r'x, h apart) and its tags. A row that leaves G keeps its index,
     * inactive. */
    SpMatrix G, GT;
    const int32_t *g_coord;
    double *h;
    SpActivity *g_act;
    SpAffineTag *g_tag;
    int32_t live_g_rows;

    /* The cones, direct and affine (cones.h). */
    SpCones cones;
    /* The support cache (support.h): with direct cones only, NULL otherwise. Its
     * readers fill it through a const workspace: the one write a reader makes. */
    struct SpSupport *support;
    /* Per row of A and of G, its entries in coordinates of direct cones, maintained
     * with the entries and the cones: with direct cones only, NULL otherwise. */
    SpConeEntries *cone_entries, *g_cone_entries;

    /* Coefficient epochs: per row of A and of G, a counter that every change of its
     * coefficients, or of the cone membership of one of its columns, advances. */
    uint32_t *epoch, *g_epoch;

    /* The input model, whose D the factor term keeps. */
    const SpModel *input;

    SpActivity *act;
    SpLocks *locks;
    SpChanges changes;
    struct SpTape *tape;

    int32_t live_rows, live_cols;
    /* A position map over the columns, the rows or the rows of G
     * (sp_matrix_scatter), all -1 between uses: the scratch of the maintenance
     * functions and the primitives. */
    int32_t *scatter;      /* [scatter_lines] */
    int32_t scatter_lines; /* max(n, row_capacity, rows of G) */
    SpQuadScratch quad;    /* of the update of Q (quadratic.c) */
    /* The combinations of a substitution's row into the rows that hold x_j, in A,
     * in G and in R, planned before they are written (matrix.h). */
    SpCombinationPlan rows_plan, affine_plan, factor_plan;

    /* The presolver's threads (pool.h), NULL for one: the build and the emission run
     * on it, and so may a rule's reading passes, as long as their results do not
     * depend on its workers. It outlives the workspace. */
    SpPool *pool;
} SpWorkspace;

/* ---- Lifetime ----------------------------------------------------------- */

SpStatus sp_ws_create(SpWorkspace **ws, const SpModel *model, const SpNumerics *nm,
                      struct SpTape *tape);

/* The same on a pool (NULL: sp_ws_create), which the workspace keeps: the matrices
 * built, the vectors copied and the tags, activities and locks derived in parts,
 * the workspace the same, bit for bit. */
SpStatus sp_ws_create_on(SpWorkspace **ws, const SpModel *model,
                         const SpNumerics *nm, struct SpTape *tape, SpPool *pool);
void sp_ws_destroy(SpWorkspace *ws);

/* The reduced problem: live rows and columns, renumbered in order, and the live
 * cones in index order, direct then affine. `col_of[k]` and `row_of[k]` give the
 * workspace index of reduced column and row k. On the workspace's pool, the
 * renumbering and the matrices are written in parts. */
SpStatus sp_ws_emit(const SpWorkspace *ws, SpModel *reduced, int32_t **col_of,
                    int32_t **row_of);

/* sp_ws_emit, the reduced problem taking the workspace's bounds, costs and sides,
 * compacted in place, and its scatter for the column map: the presolve's emission,
 * after which the workspace is read only for its cones, R and h_R, and destroyed.
 * The same reduced problem, bit for bit. */
SpStatus sp_ws_emit_taking(SpWorkspace *ws, SpModel *reduced, int32_t **col_of,
                           int32_t **row_of);

/* The coordinates of the reduced problem, its rows of G in the public form, in the
 * order sp_ws_emit gives them: the live affine cones in index order, each with its
 * coordinates in slot order. `affine_of[r]` is the input coordinate of reduced
 * coordinate r; `*rows` their number. */
SpStatus sp_ws_affine_map(const SpWorkspace *ws, int32_t **affine_of, int32_t *rows);

/* Verifies the invariants of the workspace against a recomputation: every entry has
 * its twin, live entries lie in live rows and columns, the activities, locks, tags,
 * cone entries and cone tables are current. Used by tests and debug builds. */
bool sp_ws_check(const SpWorkspace *ws);

/* ---- Reading ------------------------------------------------------------ */

static inline bool sp_ws_row_live(const SpWorkspace *ws, int32_t i)
{
    return sp_row_active(ws->row_tag[i]);
}

/* Whether row i is a row of the input whose entries and sides no primitive has
 * changed (tags.h): what it says, the input says. */
static inline bool sp_ws_input_row(const SpWorkspace *ws, int32_t i)
{
    return !(ws->row_tag[i] & (SP_ROW_GENERATED | SP_ROW_REWRITTEN));
}

static inline bool sp_ws_col_live(const SpWorkspace *ws, int32_t j)
{
    return sp_col_active(ws->col_tag[j]);
}

static inline int64_t sp_ws_row_len(const SpWorkspace *ws, int32_t i)
{
    return sp_matrix_len(&ws->A, i);
}

static inline int64_t sp_ws_col_len(const SpWorkspace *ws, int32_t j)
{
    return sp_matrix_len(&ws->AT, j);
}

static inline bool sp_ws_affine_live(const SpWorkspace *ws, int32_t r)
{
    return sp_affine_active(ws->g_tag[r]);
}

/* The entries of row r of G, and of column j in G (zero without G). */
static inline int64_t sp_ws_affine_len(const SpWorkspace *ws, int32_t r)
{
    return sp_matrix_len(&ws->G, r);
}

static inline int64_t sp_ws_col_affine_len(const SpWorkspace *ws, int32_t j)
{
    return ws->GT.rows > 0 ? sp_matrix_len(&ws->GT, j) : 0;
}

/* A(i, j), zero when absent. Rows and columns are unsorted; the entry is found by
 * scanning the shorter of row i and column j. */
static inline double sp_ws_coef(const SpWorkspace *ws, int32_t i, int32_t j)
{
    const int64_t p = sp_matrix_find(&ws->A, &ws->AT, i, j);
    return p < 0 ? 0.0 : ws->A.val[p];
}

/* Q(i, j), zero when absent or without a quadratic objective. */
static inline double sp_ws_quad(const SpWorkspace *ws, int32_t i, int32_t j)
{
    if (ws->Q.rows == 0) return 0.0;
    const int64_t p = sp_matrix_find(&ws->Q, &ws->Q, i, j);
    return p < 0 ? 0.0 : ws->Q.val[p];
}

/* The contribution of a column with coefficient a to a row's extreme activities. */
typedef struct
{
    double min, max;
    bool min_inf, max_inf;
} SpContribution;

static inline SpContribution sp_contribution(double a, double lo, double hi,
                                             SpColTag tag)
{
    const bool lo_ok = sp_col_lower_usable(tag), hi_ok = sp_col_upper_usable(tag);
    SpContribution k;
    if (a > 0.0)
    {
        k.min_inf = !lo_ok, k.min = lo_ok ? a * lo : 0.0;
        k.max_inf = !hi_ok, k.max = hi_ok ? a * hi : 0.0;
    }
    else
    {
        k.min_inf = !hi_ok, k.min = hi_ok ? a * hi : 0.0;
        k.max_inf = !lo_ok, k.max = lo_ok ? a * lo : 0.0;
    }
    return k;
}

static inline double sp_ws_min_activity(const SpWorkspace *ws, int32_t i)
{
    return ws->act[i].inf_min > 0 ? -SP_INF : ws->act[i].min;
}

static inline double sp_ws_max_activity(const SpWorkspace *ws, int32_t i)
{
    return ws->act[i].inf_max > 0 ? SP_INF : ws->act[i].max;
}

/* Extreme activities of row i over every column but j, whose coefficient is a. */
double sp_ws_min_activity_without(const SpWorkspace *ws, int32_t i, int32_t j,
                                  double a);
double sp_ws_max_activity_without(const SpWorkspace *ws, int32_t i, int32_t j,
                                  double a);

/* ---- Maintenance: primitives only --------------------------------------- */

/* Each function changes one line in one pass. Bounds and sides are set together;
 * setting one of them keeps the other. */
void sp_ws_set_bounds(SpWorkspace *ws, int32_t j, double lo, double hi);
void sp_ws_set_bound(SpWorkspace *ws, int32_t j, SpSide side, double value);
void sp_ws_set_sides(SpWorkspace *ws, int32_t i, double lo, double hi);
void sp_ws_set_side(SpWorkspace *ws, int32_t i, SpSide side, double value);

/* Adds delta to the finite sides of row i, as the value of a column leaves it. */
void sp_ws_shift_sides(SpWorkspace *ws, int32_t i, double delta);

void sp_ws_add_cost(SpWorkspace *ws, int32_t j, double delta);

/* Sets A(i, j); zero removes the entry. */
void sp_ws_set_coef(SpWorkspace *ws, int32_t i, int32_t j, double value);

/* Row `target` += scale * row `source`, another row, with the entry of column
 * `eliminate` set to zero exactly (scale is chosen to cancel it; pass -1 for none).
 * Coefficients that cancel to rounding residue are removed. The sides are left to
 * the caller. Only the entries of the source's columns (and of `eliminate`)
 * change; each is found in one pass over the target through a position map of the
 * source, or, when that costs less, through the shorter of the target and its
 * column. Planned, then written (below), through ws->rows_plan. */
void sp_ws_combine_rows(SpWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate);

/* The combinations of a substitution of x_j = `eliminate` through row `source`,
 * planned before any is written: sp_ws_plan_rows plans, into ws->rows_plan and
 * reading only, rows[p] += -(a[p] / pivot) * source, x_j leaving it, for p < count
 * but the row `except` (-1: none), as sp_ws_combine_rows makes each, and returns the
 * change of nnz(A) they make; INT64_MAX when, with `tiny` > 0, one would write an
 * entry below `tiny` times the largest entry of its row afterwards (sp_eliminate's
 * guard), the plan then incomplete, or when memory runs out (ws->failed). Then
 * sp_ws_reserve_rows reserves, once, the room the new entries take in the columns of
 * A', and sp_ws_write_combination writes planned target k with its activity, locks
 * and reports, as sp_ws_combine_rows does. Nothing but the writes may change A
 * between the plan and the writes. */
int64_t sp_ws_plan_rows(SpWorkspace *ws, int32_t source, int32_t eliminate,
                        double pivot, int64_t count, const int32_t *rows,
                        const double *a, int32_t except, double tiny);
void sp_ws_reserve_rows(SpWorkspace *ws);
void sp_ws_write_combination(SpWorkspace *ws, int64_t k);

/* Combinations of row `source` into rows of A one at a time, x_j = `eliminate`
 * leaving each (-1: none), when no plan of them all was made first:
 * sp_ws_open_rows opens ws->rows_plan on the source, and each sp_ws_combine_next
 * plans one target, reserves the room of its new entries and writes it, as
 * sp_ws_combine_rows does, the source read once for all of them. Only these writes
 * and changes of sides may come between. */
void sp_ws_open_rows(SpWorkspace *ws, int32_t source, int32_t eliminate);
void sp_ws_combine_next(SpWorkspace *ws, int32_t target, double scale);

/* sp_ws_open_rows with a source that is no row: the `len` entries (cols, vals),
 * distinct live columns other than `eliminate`, nonzero values; the arrays stay
 * the caller's and unchanged until the last sp_ws_combine_next. A substitution
 * x_j = e'x without a row of its own (restrict_kernel) writes target += a_ij e with
 * x_j = `eliminate` leaving it. */
void sp_ws_open_vector(SpWorkspace *ws, int64_t len, const int32_t *cols,
                       const double *vals, int32_t eliminate);

/* A substitution x_j = e_0 + e'x in the quadratic terms and in G: e_0 = rhs / pivot
 * and e_k = -a_k / pivot over the `ne` entries (col_e, a) of its row; q the `nq`
 * entries (col_q, q) of row j of Q, qjj = Q_jj; r the `nr` entries (row_r, r) of
 * column j of R; g the `ng` entries (row_g, g) of column j of G. The row and Q may
 * hold column j, which is skipped; no line holds an index twice. */
typedef struct
{
    int32_t j;
    double pivot, rhs, qjj;
    int64_t ne, nq, nr, ng;
    const int32_t *col_e, *col_q, *row_r, *row_g;
    const double *a, *q, *r, *g;
} SpSubstitution;

/* The change of the number of entries of the upper triangle of Q that
 * sp_ws_update_quad would make, or, once the change is sure to exceed `budget`, a
 * value above it. Writes nothing but the scratch, where a count that ends leaves
 * the rows of Q its update adds entries to, and how many each (ws->quad.grow), for
 * that update to reserve. */
int64_t sp_ws_quad_fill(SpWorkspace *ws, const SpSubstitution *u, int64_t budget);

/* The same count, the workspace only read: through `map`, a position map over the
 * columns that is all -1 and is so again on return, and `scratch`, both the
 * caller's (a rule's). SP_NO_MEMORY when the scratch cannot grow. */
SpStatus sp_quad_fill(const SpWorkspace *ws, int32_t *map, SpQuadScratch *scratch,
                      const SpSubstitution *u, int64_t budget, int64_t *fill);
void sp_quad_scratch_free(SpQuadScratch *scratch);

/* Q += e q' + q e' + qjj e e', one pass over each row of Q in supp(e), the twins in
 * the rows of supp(q) following in constant time. An entry that cancels to within
 * `cancellation` of its terms is removed. Row and column j stay: removing column j
 * takes them. Every column whose entries of Q change is reported (SP_COL_LOCKS:
 * a change of a column's quadratic terms is reported as one of its locks). The rows
 * that gain entries are reserved once, before the pass: from the count of
 * sp_ws_quad_fill when `counted` says that the scratch holds the one of this
 * substitution on Q as it is, from a count made first otherwise. */
void sp_ws_update_quad(SpWorkspace *ws, const SpSubstitution *u, bool counted);

/* Substitutions composed in Q without writing it (sp_ws_quad_compose): the entries
 * of the upper triangle they change, keyed k n + l for k <= l, each with the value
 * the substitutions so far leave it and its magnitude, that of the entry before
 * them plus those of every term since. Starts zeroed; it grows as it fills. */
typedef struct
{
    int64_t *key; /* -1 marks a free slot */
    double *value, *magnitude;
    int64_t capacity, count; /* capacity: a power of two, or zero */
    double largest_read;     /* the largest |entry| of Q it read */
    double largest;          /* the largest magnitude it holds */
} SpQuadOverlay;

/* Composes the substitution u, next after those the overlay holds: the pairs of
 * sp_ws_update_quad with the same arithmetic and cancellations, each on the value
 * the overlay holds, or on the entry of Q before the first substitution that
 * changes it. Returns the change of the number of entries of the upper triangle;
 * writes nothing but the overlay and the scratch (ws->failed when memory runs
 * out). The pairs never include column j, which the substitution removes. */
int64_t sp_ws_quad_compose(SpWorkspace *ws, const SpSubstitution *u,
                           SpQuadOverlay *overlay);

void sp_quad_overlay_free(SpQuadOverlay *overlay);

/* R += r e' and h_R += e_0 r: each row of R that holds x_j combines with the row of
 * the substitution as a row of A does, planned (ws->factor_plan) and then written,
 * the twins in R' following; cancellations and reports as for Q. Column j stays:
 * removing it takes it. */
void sp_ws_update_factor(SpWorkspace *ws, const SpSubstitution *u);

/* h_R += value * column j of R: the value of x_j, which leaves R next, enters the
 * offsets. */
void sp_ws_fold_factor(SpWorkspace *ws, int32_t j, double value);

/* ---- G (affine.c) ---- */

/* G_t += g_tj e' and h_t += g_tj e_0 in each row t of G that holds x_j (u->row_g),
 * with the lookups and the cancellation of a combination of rows: each entry of e
 * joins the row or changes, an entry that cancels to within `cancellation` of its
 * terms is removed, then x_j leaves the row, and the twins in G' follow. Each row's
 * activity is updated once and the row reported (SP_AFFINE_COEFS, its epoch); each
 * column whose entries of G change is reported as a change of its locks, as for Q
 * and R. The combinations are written from ws->affine_plan: the plan of
 * sp_ws_affine_fill when `planned` says that it holds the one of this substitution
 * on G as it is, one made first otherwise. */
void sp_ws_update_affine(SpWorkspace *ws, const SpSubstitution *u, bool planned);

/* The change of nnz(G) that sp_ws_update_affine would make with the same
 * substitution, with its lookups and cancellations: its plan (ws->affine_plan),
 * writing nothing else. With `tiny` > 0, INT64_MAX when a row would receive an
 * entry below `tiny` times the largest entry it holds afterwards (sp_eliminate's
 * guard), the plan then left incomplete. */
int64_t sp_ws_affine_fill(SpWorkspace *ws, const SpSubstitution *u, double tiny);

/* h += value * column j of G: the value of x_j, which leaves G next, enters the
 * offsets. */
void sp_ws_fold_affine(SpWorkspace *ws, int32_t j, double value);

/* How a row of G becomes a row of A (sp_ws_move_affine): g_r'x >= -h_r, = -h_r or
 * <= -h_r. */
typedef enum
{
    SP_AFFINE_AT_LEAST = 0,
    SP_AFFINE_EQUAL,
    SP_AFFINE_AT_MOST
} SpAffineMove;

/* Row r of G becomes a generated row of A (sp_ws_add_row) with the sides `kind`
 * gives, and leaves G and its cone, tagged SP_AFF_MOVED, for the restriction of the
 * cone that follows (sp_ws_cone_restrict). r = -1 stands for a coordinate without a
 * row of G, identically zero, which becomes the row 0 >= 0, = 0 or <= 0 of A.
 * Returns the row of A, or -1 when memory runs out (ws->failed). */
int32_t sp_ws_move_affine(SpWorkspace *ws, int32_t r, SpAffineMove kind);

/* Row r of G, which has no entry, leaves G and its cone, as sp_ws_move_affine
 * leaves it. */
void sp_ws_remove_affine(SpWorkspace *ws, int32_t r);

/* Recomputes the activity of row r of G exactly. */
void sp_ws_refresh_affine_activity(SpWorkspace *ws, int32_t r);

/* ---- Cone membership (cones.c) ---- */

/* Cone k keeps the entries keep[0 .. count), increasing, of its index map: matrix
 * indices of a PSD cone, which keeps every coordinate between two kept indices and
 * has order `count`, slots of another. A direct coordinate it does not keep leaves
 * the cone: its tag loses SP_COL_IN_CONE, before any bound is set, and its bounds
 * stay as they are. A row of G it does not keep must have left already
 * (sp_ws_move_affine, sp_ws_remove_affine); its other coordinates are 0 and go with
 * nothing. With count = 0 the cone goes (SP_CONE_REMOVED); otherwise it is reported
 * (SP_CONE_COORDS). Every row of A and of G holding a coordinate of a direct cone is
 * reported as changed in its coefficients, its epoch advanced: its slices changed.
 * An affine cone's rows of G keep their entries, and the cone alone is reported. */
void sp_ws_cone_restrict(SpWorkspace *ws, int32_t k, int32_t count,
                         const int32_t *keep);

/* Cone k, PSD, becomes `blocks` cones appended after the others, and goes: block b
 * is the principal submatrix on the indices keep[start[b] .. start[b + 1]) of cone
 * k, increasing. Coordinates in no block leave as for sp_ws_cone_restrict, and the
 * same rows are reported. Returns the index of the first block, or -1 when memory
 * runs out (ws->failed). */
int32_t sp_ws_cone_split(SpWorkspace *ws, int32_t k, int32_t blocks,
                         const int32_t *start, const int32_t *keep);

/* The cone entries of row i of A, or of G when `affine`, counted from its entries;
 * none without direct cones. */
SpConeEntries sp_cone_entries_exact(const SpWorkspace *ws, bool affine, int32_t i);

/* The entries of column j, a coordinate of a direct cone at its slot, enter (sign
 * +1) or leave (-1) the cone entries of their rows of A and of G. */
void sp_cone_entries_col(SpWorkspace *ws, int32_t j, int32_t sign);

/* ---- Removal and generated rows ---- */

/* Removes column j from A, A', Q, R, R', G and G'. Its value must already be folded
 * into the sides, the objective and the offsets of R and G; its current bounds
 * leave the activities. */
void sp_ws_remove_col(SpWorkspace *ws, int32_t j, SpColTag why);

/* Removes row i from A and A'; its entries leave the locks of their columns. Either
 * function leaves a removed line as it is. */
void sp_ws_remove_row(SpWorkspace *ws, int32_t i);

/* Appends a generated row, index ws->m, with sides [lo, hi] and the entries
 * (cols[k], vals[k]), k < len: distinct live columns, nonzero values. Its locks,
 * activity and tags (SP_ROW_GENERATED) are set in the same pass. The row vectors
 * at least double when they grow, so that rows generated one at a time cost
 * amortized constant time and a presolve that generates none never grows them.
 * Returns the row, or -1 when memory runs out (ws->failed). */
int32_t sp_ws_add_row(SpWorkspace *ws, double lo, double hi, int64_t len,
                      const int32_t *cols, const double *vals);

/* Recomputes the activity of a row exactly. */
void sp_ws_refresh_activity(SpWorkspace *ws, int32_t i);

/* ---- Lines that join (fold_lines.c) ---- */

/* Column j joins column col_to[j], and row i leaves for row row_to[i], which says
 * the same; a line that stays is its own. A keeps the rows that stay, each holding,
 * in place of its entries in the columns that join one, their sum in that column,
 * left out when it cancels; the columns that joined another have no entry then, and
 * are the caller's to remove, with their terms in Q, R and G and their costs. A and
 * A' are laid out anew, at the cost of the entries that stay and of the lines, in
 * place of the entries that go. */
void sp_ws_fold(SpWorkspace *ws, const int32_t *col_to, const int32_t *row_to);

#endif
