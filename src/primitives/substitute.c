/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* substitute(j, row, fill): eliminates column j through the row `row`,
 *
 *     x_j = (b - sum_{k != j} a_k x_k) / a_j = e_0 + e'x.
 *
 * b is the right-hand side of an equality row. An inequality row qualifies when x_j
 * is a linear singleton column whose cost settles a side of the row (PSLP's free
 * column singletons and equality-to-inequality case): moving a_j x_j against the
 * sign of c_j / a_j lowers the cost, so if the row implies the bound of x_j that
 * way, or that bound is infinite, some optimum has the row at its side that way,
 * which becomes b. With c_j = 0 either way serves. The bounds of x_j that the row
 * implies are then left out of what remains of the row (below).
 *
 * Every other row i of column j becomes row_i - (a_ij / a_j) row, its sides shifted
 * by -(a_ij / a_j) b. The objective is rewritten with x_j = e_0 + e'x (design §7,
 * quadratic terms): with q column j of Q off the diagonal, q_jj its diagonal and r
 * column j of R, Q += e q' + q e' + q_jj e e', c += (c_j + q_jj e_0) e + e_0 q, c0
 * += c_j e_0 + q_jj e_0^2 / 2, R += r e' and h_R += e_0 r. With g column j of G,
 * the rows of G that hold x_j receive the row as rows of A do, G += g e' and h +=
 * e_0 g (design §7, G under fixing and substitution). What is left of the row, s =
 * sum_{k != j} a_k x_k = b - a_j x_j, carries the bounds of x_j:
 *
 *   SUB_DROPPED  x_j has no finite bound, or, for pf_eliminate, none that its
 *                rows do not imply: the row says nothing more and goes;
 *   SUB_MOVED    the row has one other column x_k (not a cone member): the bounds
 *                become bounds of x_k, intersected with its own, and the row goes;
 *   SUB_KEPT     otherwise the row stays without x_j, with the sides b - a_j u_j and
 *                b - a_j l_j (in the order the sign of a_j gives): a bound row.
 *                pf_eliminate leaves out the bounds that the rows of x_j imply.
 *
 * Fill. The change of nnz(A) + nnz(upper triangle of Q) + nnz(G) must not exceed
 * the limit of the call (design §8); R does not count. It is counted exactly, with
 * the lookups and the cancellations of the update itself, but only as far as the
 * decision needs: a singleton column, or a doubleton row, of a column outside Q
 * cannot grow A or G.
 *
 * Record, everything as it was before the change:
 *
 *   (j, a_j) (row, b) (mode, c_j)
 *   (lower moved, previous lower bound of x_k) (upper moved, previous upper bound)
 *   (C, q_jj)
 *   (P, 0) (T, 0)  only for a column of Q or R, which the mode flags (SUB_QUADRATIC)
 *   (U, 0)         only for a column of G, which the mode flags (SUB_AFFINE)
 *   (0, l_j) (0, u_j)  only for a clipped pivot, which the mode flags (SUB_CLIPPED)
 *   (k, a_k)...    the C other entries of the row; x_k is the first one
 *   (i, a_ij)...   the other rows of column j
 *   (l, q_l)...    the P entries of q
 *   (t, r_t)...    the T entries of r
 *   (r, g_r)...    the U entries of g, each at the input coordinate of its row of G
 *                  (design §6.1)
 *
 * A record of a column outside the quadratic terms and G has no q, r or g and ends
 * with the rows of column j, so that LP substitutions take no more room on the
 * tape.
 *
 * Clipped pivots. A singleton column outside Q, R and G (pf_unreceived_singleton)
 * is substituted below nm.pivot of its row when it is free, or when what the
 * objective, its row's one receiver, takes stays within growth times the
 * objective's scale (pf_unreceived_pivot). Recovery computes
 * x_j = (b - s) / a_j from what is left of the row, s; a reduced point that misses
 * a side of s by d puts x_j beyond its bound by d / |a_j|, which the pivot test
 * keeps within 1 / nm.pivot times the row's largest entry, and nothing else does.
 * So a record whose pivot is below nm.pivot of its row, and whose column has a
 * finite bound, keeps the bounds of x_j (SUB_CLIPPED), and recovery clips x_j into
 * them: the row, rather than the bound, then carries the miss, d in the row as it
 * was d in s. Both are exact where the reduced point is: s within its sides puts
 * x_j within its bounds. The multipliers are unchanged: x_j enters them only
 * through its gradient, c_j, and its complementarity, z_j (x_j - l_j) = -y' (b -
 * a_j l_j - s), is that of the side of s, with a clipped x_j on its bound.
 *
 * The two bound entries are (0, 0) unless the mode is SUB_MOVED; "moved" says that
 * the bound of x_k in the reduced problem came from x_j. The row, the column, q and
 * r are copied, not shared through snapshots (tape.h): all leave the problem or
 * change here, so no later record could share them.
 *
 * Inverse. x_j follows from the row. For the multipliers, let y' be the multiplier
 * of what became of the row in the reduced problem: the row's own multiplier
 * (SUB_KEPT), zero (SUB_DROPPED), or z_k / a_k (SUB_MOVED) when the normal z_k of
 * x_k lies on a bound that came from x_j, which leaves zero on x_k's own bounds. Let
 * g_j = c_j + q_jj x_j + q'x + r'w be the gradient of the objective in x_j, with w =
 * D(Rx + h_R), which the substitution leaves unchanged (recover.h). The reduced
 * objective is the original one along x_j = e_0 + e'x, so its gradient in x_k is
 * g_k + e_k g_j = g_k - (a_k / a_j) g_j; with a'_ik = a_ik - (a_ij / a_j) a_k, the
 * stationarity of every x_k, k != j, in the reduced problem is that of the original
 * problem for
 *
 *     y_row = y' - (g_j + sum_{i != row} a_ij y_i) / a_j,   z_j = -a_j y',
 *
 * and the stationarity of x_j holds by construction; with G, g_j'ẑ joins the sum
 * over the rows, the rows of G keeping their multipliers. z_j is a normal to the
 * bounds
 * of x_j at x_j because y' is one to the sides (or the bounds of x_k) that came from
 * them: y' > 0 puts s at b - a_j l_j when a_j > 0, that is x_j at l_j, where z_j <
 * 0. For an inequality row, the bound of x_j that b's way implies is left out, so
 * what remains of the row bounds s only on the side of b (s >= b - a_j u_j when b is
 * the lower side and a_j > 0), and y' and -c_j / a_j both have the sign of a
 * multiplier at b. A Farkas certificate maps the same way without the objective,
 * and its support value is unchanged; a ray takes x_j = -sum_{k != j} a_k x_k /
 * a_j. */

#include "substitute.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

enum
{
    SUB_DROPPED = 0,
    SUB_KEPT = 1,
    SUB_MOVED = 2,
    SUB_MODE = 3,      /* the bits of the mode */
    SUB_QUADRATIC = 4, /* flag: the record holds q and r */
    SUB_AFFINE = 8,    /* flag: the record holds g */
    SUB_CLIPPED = 16   /* flag: the record holds the bounds of x_j, to clip it */
};

/* Entries of a record before the other entries of the row, the two more of a
 * column of Q or R, the one more of a column of G, and the two more of a clipped
 * pivot. */
#define SUB_HEADER 6
#define SUB_QUADRATIC_HEADER 2
#define SUB_CLIPPED_HEADER 2

typedef struct
{
    int32_t j, row, mode;
    double pivot, rhs, cost, qjj;
    bool lower_moved, upper_moved;
    double previous_lower, previous_upper;
    bool clipped;
    double lower, upper; /* the bounds of x_j, for a clipped pivot */
    /* other entries of the row; other rows; q; r; g */
    int64_t n_cols, n_rows, n_q, n_r, n_g;
    const int32_t *col, *in_row, *partner, *factor_row, *affine_row;
    const double *a, *a_in_row, *q, *r, *g;
} SubRecord;

static SubRecord decode(const PfRecord *r)
{
    SubRecord s;
    s.j = r->idx[0];
    s.pivot = r->val[0];
    s.row = r->idx[1];
    s.rhs = r->val[1];
    s.mode = r->idx[2] & SUB_MODE;
    s.cost = r->val[2];
    s.lower_moved = r->idx[3] != 0;
    s.previous_lower = r->val[3];
    s.upper_moved = r->idx[4] != 0;
    s.previous_upper = r->val[4];
    s.n_cols = r->idx[5];
    s.qjj = r->val[5];
    const bool quadratic = (r->idx[2] & SUB_QUADRATIC) != 0;
    const bool affine = (r->idx[2] & SUB_AFFINE) != 0;
    int64_t header = SUB_HEADER + (quadratic ? SUB_QUADRATIC_HEADER : 0);
    s.n_q = quadratic ? r->idx[SUB_HEADER] : 0;
    s.n_r = quadratic ? r->idx[SUB_HEADER + 1] : 0;
    s.n_g = affine ? r->idx[header] : 0;
    header += affine;
    s.clipped = (r->idx[2] & SUB_CLIPPED) != 0;
    s.lower = s.clipped ? r->val[header] : -PF_INF;
    s.upper = s.clipped ? r->val[header + 1] : PF_INF;
    header += s.clipped ? SUB_CLIPPED_HEADER : 0;
    s.n_rows = r->len - header - s.n_cols - s.n_q - s.n_r - s.n_g;
    s.col = r->idx + header;
    s.a = r->val + header;
    s.in_row = s.col + s.n_cols;
    s.a_in_row = s.a + s.n_cols;
    s.partner = s.in_row + s.n_rows;
    s.q = s.a_in_row + s.n_rows;
    s.factor_row = s.partner + s.n_q;
    s.r = s.q + s.n_q;
    s.affine_row = s.factor_row + s.n_r;
    s.g = s.r + s.n_r;
    return s;
}

/* ---- Precondition ------------------------------------------------------- */

/* The equation x_j is eliminated through, a_j x_j + s = b, and the bounds of x_j
 * that what remains of the row carries. */
typedef struct
{
    double pivot, rhs, lower, upper;
    bool clipped; /* the record clips x_j (pf_clipped_singleton) */
} Equation;

/* x_j and the row, without their numbers: both live, x_j substitutable and in the
 * row with another column. */
static bool eligible(const PfWorkspace *ws, int32_t j, int32_t row)
{
    return j >= 0 && j < ws->n && row >= 0 && row < ws->m && pf_ws_col_live(ws, j) &&
           pf_col_substitutable(ws->col_tag[j]) && pf_ws_row_live(ws, row) &&
           pf_ws_row_len(ws, row) >= 2;
}

/* The pivot test of pf_substitution_pivot over the row; *clipped, whether the
 * record will clip x_j (pf_clipped_singleton), from the same pass. */
static bool pivot_ok(const PfWorkspace *ws, int32_t j, int32_t row, double a,
                     bool *clipped)
{
    const double *vals = pf_matrix_vals(&ws->A, row);
    double largest = 0.0, sum = 0.0;
    for (int64_t k = 0; k < pf_ws_row_len(ws, row); ++k)
    {
        largest = pf_max(largest, fabs(vals[k]));
        sum += fabs(vals[k]);
    }
    *clipped = pf_clipped_singleton(ws, j, a, largest);
    return pf_substitution_pivot(ws, j, a, largest, sum - fabs(a));
}

/* x_j, with coefficient a, a singleton column of the inequality row: sets b to the
 * side of the row that some optimum reaches and leaves out the bounds of x_j that
 * the row implies; false if the cost of x_j settles no side. */
static bool inequality_side(const PfWorkspace *ws, int32_t j, int32_t row, double a,
                            Equation *eq)
{
    const double lo = ws->row_lo[row], hi = ws->row_hi[row], c = ws->c[j];
    const double rest_min = pf_ws_min_activity_without(ws, row, j, a);
    const double rest_max = pf_ws_max_activity_without(ws, row, j, a);
    /* The bounds of x_j the row implies: a x_j >= lo - rest_max, a x_j <= hi -
     * rest_min. */
    double lower = -PF_INF, upper = PF_INF;
    if (pf_finite(lo) && pf_finite(rest_max))
        *(a > 0.0 ? &lower : &upper) = (lo - rest_max) / a;
    if (pf_finite(hi) && pf_finite(rest_min))
        *(a > 0.0 ? &upper : &lower) = (hi - rest_min) / a;
    const bool lower_free =
        !pf_finite(ws->col_lo[j]) || pf_ge(lower, ws->col_lo[j], &ws->nm);
    const bool upper_free =
        !pf_finite(ws->col_hi[j]) || pf_le(upper, ws->col_hi[j], &ws->nm);
    /* a x_j falls toward the lower side as x_j falls (a > 0) or rises (a < 0); the
     * row meets that side first when the bound of x_j that way gives way. The cost
     * pushes a x_j down when c / a > 0, up when c / a < 0. */
    const bool falls = pf_finite(lo) && (a > 0.0 ? lower_free : upper_free);
    const bool rises = pf_finite(hi) && (a > 0.0 ? upper_free : lower_free);
    const int push = c == 0.0 ? 0 : (c > 0.0) == (a > 0.0) ? -1 : 1;
    if (falls && push <= 0)
        eq->rhs = lo;
    else if (rises && push >= 0)
        eq->rhs = hi;
    else
        return false;
    if (lower_free) eq->lower = -PF_INF;
    if (upper_free) eq->upper = PF_INF;
    return true;
}

/* An equality row with a finite side, or an inequality row of which x_j is a linear
 * singleton column whose cost settles a side: the cost is the gradient of x_j only
 * outside the quadratic terms. */
static PfStatus check(const PfWorkspace *ws, int32_t j, int32_t row, Equation *eq)
{
    if (!eligible(ws, j, row)) return PF_REJECTED;
    const double a = pf_ws_coef(ws, row, j);
    if (a == 0.0 || !pivot_ok(ws, j, row, a, &eq->clipped)) return PF_REJECTED;
    eq->pivot = a;
    eq->lower = ws->col_lo[j];
    eq->upper = ws->col_hi[j];
    if (ws->row_tag[row] & PF_ROW_EQ)
    {
        eq->rhs = ws->row_lo[row];
        return pf_finite(eq->rhs) ? PF_OK : PF_REJECTED;
    }
    return pf_col_linear(ws->col_tag[j]) && pf_ws_col_len(ws, j) == 1 &&
                   inequality_side(ws, j, row, a, eq)
               ? PF_OK
               : PF_REJECTED;
}

bool pf_substitute_settles_side(const PfWorkspace *ws, int32_t j, int32_t row)
{
    if (!eligible(ws, j, row) || !pf_col_linear(ws->col_tag[j]) ||
        (ws->row_tag[row] & PF_ROW_EQ) || pf_ws_col_len(ws, j) != 1)
        return false;
    const double a = pf_ws_coef(ws, row, j);
    Equation eq = {a, 0.0, ws->col_lo[j], ws->col_hi[j], false};
    return a != 0.0 && inequality_side(ws, j, row, a, &eq);
}

/* The interval of s = b - a_j x_j over the bounds of x_j. */
static void remaining_sides(double pivot, double rhs, double l, double u, double *lo,
                            double *hi)
{
    const double at_lower =
        pf_finite(l) ? rhs - pivot * l : (pivot > 0.0 ? PF_INF : -PF_INF);
    const double at_upper =
        pf_finite(u) ? rhs - pivot * u : (pivot > 0.0 ? -PF_INF : PF_INF);
    *lo = pivot > 0.0 ? at_upper : at_lower;
    *hi = pivot > 0.0 ? at_lower : at_upper;
}

static int32_t other_column(const PfWorkspace *ws, int32_t j, int32_t row)
{
    const int32_t *cols = pf_matrix_cols(&ws->A, row);
    return cols[0] == j ? cols[1] : cols[0];
}

static int32_t mode_of(const PfWorkspace *ws, int32_t j, int32_t row,
                       const Equation *eq)
{
    if (!pf_finite(eq->lower) && !pf_finite(eq->upper)) return SUB_DROPPED;
    /* Members of cones keep free bounds; their row stays. */
    if (pf_ws_row_len(ws, row) == 2 &&
        !(ws->col_tag[other_column(ws, j, row)] & PF_COL_IN_CONE))
        return SUB_MOVED;
    return SUB_KEPT;
}

/* The bounds of x_k once a_k x_k = s takes the interval [lo, hi] of s. Bounds that
 * cross within x_k's tolerance close x_k (the row relaxed by what it misses).
 * Further apart, they prove infeasibility when a_k x_k cannot meet [lo, hi] within
 * the row's tolerance; otherwise the excess is that tolerance divided by a small
 * a_k, which says nothing on x_k's scale, and the substitution is refused (design
 * §11). */
static PfStatus moved_bounds(const PfWorkspace *ws, int32_t k, double ak, double lo,
                             double hi, double *lower, double *upper)
{
    const double from_lo = ak > 0.0 ? lo / ak : hi / ak;
    const double from_hi = ak > 0.0 ? hi / ak : lo / ak;
    double l = ws->col_lo[k], u = ws->col_hi[k];
    const bool raised = from_lo > l, lowered = from_hi < u;
    if (raised) l = from_lo;
    if (lowered) u = from_hi;
    if (l > u)
    {
        if (pf_gt(l, u, &ws->nm))
        {
            const double at_lo = ak * ws->col_lo[k], at_hi = ak * ws->col_hi[k];
            return pf_le(pf_min(at_lo, at_hi), hi, &ws->nm) &&
                           pf_le(lo, pf_max(at_lo, at_hi), &ws->nm)
                       ? PF_REJECTED
                       : PF_INFEASIBLE;
        }
        if (raised && !lowered)
            l = u;
        else
            u = l;
    }
    *lower = l;
    *upper = u;
    return PF_OK;
}

/* ---- Fill --------------------------------------------------------------- */

/* What the precondition leaves for the commit to write (design §7): the plans of
 * the combinations of the row into the other rows of x_j (ws->rows_plan) and into
 * the rows of G (ws->affine_plan), and the count of the update of Q, with the rows
 * it adds entries to (ws->quad). Each is made on the workspace as the commit finds
 * it: nothing the precondition reads changes before the commit writes it. What the
 * precondition did not make, the commit makes first. */
typedef struct
{
    bool rows, affine, quad;
} Planned;

/* Whether the change of nnz(A) + nnz(upper triangle of Q) + nnz(G) stays within
 * `limit`. The row goes, or keeps all but x_j; each other row i of x_j, and each
 * row of G that holds it, changes by its combination with the row; Q loses the
 * entries of x_j and changes by the update. A combination adds at most the C - 1
 * columns of the row other than x_j and removes x_j, so outside Q it is counted
 * only when that bound does not settle it. With `tiny` > 0 (pf_eliminate), every
 * combination is counted, and none may write an entry below `tiny` times the
 * largest entry of its row: a chain of eliminations would otherwise leave rows
 * whose small entries carry less than the tolerance of the row, from which the
 * rules that compare with tolerances draw wrong conclusions. A combination is
 * counted from its plan, which the commit then writes; counting writes only the
 * plans and the scratch. */
static bool change_within(PfWorkspace *ws, int32_t j, int32_t row, int32_t mode,
                          double pivot, int64_t limit, double tiny, Planned *planned)
{
    *planned = (Planned){false, false, false};
    const int64_t len = pf_ws_row_len(ws, row), others = pf_ws_col_len(ws, j) - 1;
    const int64_t in_q = ws->Q.rows > 0 ? pf_matrix_len(&ws->Q, j) : 0;
    const int64_t in_g = pf_ws_col_affine_len(ws, j);
    int64_t budget = limit + (mode == SUB_KEPT ? 1 : len) + in_q;
    if (!(tiny > 0.0) && in_q == 0 && (others + in_g) * (len - 2) <= budget)
        return true;
    const PfSubstitution u = pf_live_substitution(ws, j, row, pivot);
    const int64_t fill = pf_ws_plan_rows(ws, row, j, pivot, pf_ws_col_len(ws, j),
                                         pf_matrix_cols(&ws->AT, j),
                                         pf_matrix_vals(&ws->AT, j), row, tiny);
    if (fill == INT64_MAX) return false;
    budget -= fill;
    planned->rows = true;
    if (in_g > 0)
    {
        const int64_t affine = pf_ws_affine_fill(ws, &u, tiny);
        if (affine == INT64_MAX) return false;
        budget -= affine;
        planned->affine = true;
    }
    /* A count within the budget has walked every pair. */
    planned->quad = pf_ws_quad_fill(ws, &u, budget) <= budget;
    return planned->quad;
}

/* ---- Record, then apply ------------------------------------------------- */

static void record(PfWorkspace *ws, int32_t j, int32_t row, const Equation *eq,
                   int32_t mode, double lower, double upper)
{
    PfTape *tape = ws->tape;
    const int64_t len = pf_ws_row_len(ws, row);
    const int32_t *cols = pf_matrix_cols(&ws->A, row);
    const double *vals = pf_matrix_vals(&ws->A, row);
    const int32_t k = mode == SUB_MOVED ? other_column(ws, j, row) : -1;
    const double l = k >= 0 ? ws->col_lo[k] : 0.0, u = k >= 0 ? ws->col_hi[k] : 0.0;
    const int64_t in_q = ws->Q.rows > 0 ? pf_matrix_len(&ws->Q, j) : 0;
    const int64_t in_r = ws->R.rows > 0 ? pf_matrix_len(&ws->RT, j) : 0;
    const int64_t in_g = pf_ws_col_affine_len(ws, j);
    const double qjj = in_q > 0 ? pf_ws_quad(ws, j, j) : 0.0;
    const bool quadratic = in_q > 0 || in_r > 0;
    const bool clipped = eq->clipped;
    pf_tape_begin(tape, PF_REC_SUBSTITUTE);
    pf_tape_push(tape, j, eq->pivot);
    pf_tape_push(tape, row, eq->rhs);
    pf_tape_push(tape,
                 mode | (quadratic ? SUB_QUADRATIC : 0) |
                     (in_g > 0 ? SUB_AFFINE : 0) | (clipped ? SUB_CLIPPED : 0),
                 ws->c[j]);
    pf_tape_push(tape, k >= 0 && lower != l, l);
    pf_tape_push(tape, k >= 0 && upper != u, u);
    pf_tape_push(tape, (int32_t) (len - 1), qjj);
    if (quadratic)
    {
        pf_tape_push(tape, (int32_t) (in_q - (qjj != 0.0)), 0.0);
        pf_tape_push(tape, (int32_t) in_r, 0.0);
    }
    if (in_g > 0) pf_tape_push(tape, (int32_t) in_g, 0.0);
    if (clipped)
    {
        pf_tape_push(tape, 0, ws->col_lo[j]);
        pf_tape_push(tape, 0, ws->col_hi[j]);
    }
    for (int64_t p = 0; p < len; ++p)
        if (cols[p] != j) pf_tape_push(tape, cols[p], vals[p]);
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *a = pf_matrix_vals(&ws->AT, j);
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
        if (rows[p] != row) pf_tape_push(tape, rows[p], a[p]);
    for (int64_t p = 0; p < in_q; ++p)
        if (pf_matrix_cols(&ws->Q, j)[p] != j)
            pf_tape_push(tape, pf_matrix_cols(&ws->Q, j)[p],
                         pf_matrix_vals(&ws->Q, j)[p]);
    for (int64_t p = 0; p < in_r; ++p)
        pf_tape_push(tape, pf_matrix_cols(&ws->RT, j)[p],
                     pf_matrix_vals(&ws->RT, j)[p]);
    for (int64_t p = 0; p < in_g; ++p)
        pf_tape_push(tape, ws->g_coord[pf_matrix_cols(&ws->GT, j)[p]],
                     pf_matrix_vals(&ws->GT, j)[p]);
    pf_tape_end(tape);
}

/* The substitution the record holds, its arrays the record's, which stay put while
 * the matrices change; but the rows of G of g, which the record names by their
 * coordinates (apply). */
static PfSubstitution recorded(const SubRecord *s)
{
    PfSubstitution u = {0};
    u.j = s->j;
    u.pivot = s->pivot;
    u.rhs = s->rhs;
    u.qjj = s->qjj;
    u.ne = s->n_cols;
    u.col_e = s->col;
    u.a = s->a;
    u.nq = s->n_q;
    u.col_q = s->partner;
    u.q = s->q;
    u.nr = s->n_r;
    u.row_r = s->factor_row;
    u.r = s->r;
    u.ng = s->n_g;
    u.g = s->g;
    return u;
}

/* The objective along x_j = e_0 + e'x, from the record: c_k += (c_j + q_jj e_0) e_k
 * over the row, c_l += e_0 q_l over q, c0 += c_j e_0 + q_jj e_0^2 / 2; then Q, R
 * and h_R. */
static void rewrite_objective(PfWorkspace *ws, const SubRecord *s, bool counted)
{
    const double e0 = s->rhs / s->pivot;
    const double gradient = s->qjj != 0.0 ? s->cost + s->qjj * e0 : s->cost;
    if (gradient != 0.0)
    {
        const double ratio = gradient / s->pivot;
        for (int64_t p = 0; p < s->n_cols; ++p)
            pf_ws_add_cost(ws, s->col[p], -ratio * s->a[p]);
    }
    if (s->cost != 0.0) ws->c0 += s->cost / s->pivot * s->rhs;
    if (s->qjj != 0.0) ws->c0 += 0.5 * s->qjj * e0 * e0;
    for (int64_t p = 0; p < s->n_q && e0 != 0.0; ++p)
        pf_ws_add_cost(ws, s->partner[p], e0 * s->q[p]);
    if (s->n_q == 0 && s->qjj == 0.0 && s->n_r == 0) return;
    const PfSubstitution u = recorded(s);
    pf_ws_update_quad(ws, &u, counted);
    pf_ws_update_factor(ws, &u);
}

/* Works from the record, whose arrays stay put while the matrices move, and from
 * what the precondition planned. [lo, hi] is the interval of s that the bounds of
 * x_j give; [lower, upper] the bounds of x_k for SUB_MOVED. The combinations take
 * x_j out of the other rows, so that it is left in the row alone: a row that goes
 * takes x_j's entry with it, before x_k takes its new bounds in one pass over the
 * rows that remain. Combinations the precondition planned, in the order of the
 * record's rows, are written from their plans, the room of the columns their new
 * entries join reserved once; the others are planned and written row by row
 * (pf_ws_combine_next), each row's writes following its reads while they are at
 * hand. */
static void apply(PfWorkspace *ws, const SubRecord *s, const Planned *planned,
                  double lo, double hi, double lower, double upper)
{
    rewrite_objective(ws, s, planned->quad);
    if (planned->rows)
        pf_ws_reserve_rows(ws);
    else
        pf_ws_open_rows(ws, s->row, s->j);
    for (int64_t p = 0; p < s->n_rows && !ws->failed; ++p)
    {
        const int32_t i = s->in_row[p];
        const double scale = -s->a_in_row[p] / s->pivot;
        if (planned->rows)
        {
            assert(ws->rows_plan.rows[p].row == i);
            pf_ws_write_combination(ws, p);
        }
        else
            pf_ws_combine_next(ws, i, scale);
        if (s->rhs != 0.0) pf_ws_shift_sides(ws, i, scale * s->rhs);
    }
    if (s->n_g > 0)
    {
        /* the record names coordinates; the update takes the rows of G, column j of
         * G' as recorded, copied since the update changes it */
        PfSubstitution u = recorded(s);
        int32_t *rows = malloc((size_t) s->n_g * sizeof(int32_t));
        if (!rows)
            ws->failed = true;
        else
        {
            memcpy(rows, pf_matrix_cols(&ws->GT, s->j),
                   (size_t) s->n_g * sizeof(int32_t));
            u.row_g = rows;
            pf_ws_update_affine(ws, &u, planned->affine);
        }
        free(rows);
    }
    if (s->mode == SUB_KEPT)
    {
        pf_ws_remove_col(ws, s->j, PF_COL_SUBSTITUTED);
        pf_ws_set_sides(ws, s->row, lo, hi);
        return;
    }
    pf_ws_remove_row(ws, s->row);
    pf_ws_remove_col(ws, s->j, PF_COL_SUBSTITUTED);
    if (s->lower_moved || s->upper_moved)
    {
        const int32_t k = s->col[0];
        pf_ws_set_bounds(ws, k, s->lower_moved ? lower : ws->col_lo[k],
                         s->upper_moved ? upper : ws->col_hi[k]);
    }
}

/* Whether one of the rows of x_j implies its bound on `side` (pf_implied_bound),
 * within tolerance at the scale of x_j; an infinite bound counts as implied. Each
 * row's test is its own, so the rows read for one side and then for the other find
 * what one pass for both sides would. */
static bool implied_side(const PfWorkspace *ws, int32_t j, PfSide side)
{
    const double bound = side == PF_LOWER ? ws->col_lo[j] : ws->col_hi[j];
    if (!pf_finite(bound)) return true;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *vals = pf_matrix_vals(&ws->AT, j);
    const int64_t len = pf_ws_col_len(ws, j);
    for (int64_t p = 0; p < len; ++p)
    {
        const double implied = pf_implied_bound(ws, rows[p], j, vals[p], side);
        if (side == PF_LOWER ? pf_ge(implied, bound, &ws->nm)
                             : pf_le(implied, bound, &ws->nm))
            return true;
    }
    return false;
}

void pf_implied_sides(const PfWorkspace *ws, int32_t j, bool *lower, bool *upper)
{
    *lower = implied_side(ws, j, PF_LOWER);
    *upper = implied_side(ws, j, PF_UPPER);
}

bool pf_implied_free(const PfWorkspace *ws, int32_t j)
{
    return implied_side(ws, j, PF_LOWER) && implied_side(ws, j, PF_UPPER);
}

/* pf_eliminate's precondition beyond check(): an equality row, and a pivot that
 * reaches nm.pivot of every entry of column j. The bounds of x_j that its rows
 * imply leave the equation; the others stay, as sides of what is left of the row
 * (SUB_KEPT), or as bounds of the other column of a doubleton (SUB_MOVED). */
static bool eliminable(const PfWorkspace *ws, int32_t j, int32_t row, Equation *eq)
{
    if (!(ws->row_tag[row] & PF_ROW_EQ)) return false;
    const double *a = pf_matrix_vals(&ws->AT, j);
    for (int64_t p = 0; p < pf_ws_col_len(ws, j); ++p)
        if (fabs(eq->pivot) < ws->nm.pivot * fabs(a[p])) return false;
    bool lower, upper;
    pf_implied_sides(ws, j, &lower, &upper);
    if (lower) eq->lower = -PF_INF;
    if (upper) eq->upper = PF_INF;
    return true;
}

/* Records the substitution that the precondition settled, then applies it. */
static PfStatus commit(PfWorkspace *ws, int32_t j, int32_t row, const Equation *eq,
                       const Planned *planned, int32_t mode, double lo, double hi,
                       double lower, double upper)
{
    if (ws->tape->failed) return PF_NO_MEMORY;
    record(ws, j, row, eq, mode, lower, upper);
    if (ws->tape->failed) return PF_NO_MEMORY;
    const PfRecord last = pf_tape_record(ws->tape, ws->tape->count - 1);
    const SubRecord s = decode(&last);
    apply(ws, &s, planned, lo, hi, lower, upper);
    return PF_OK;
}

static PfStatus substitute(PfWorkspace *ws, int32_t j, int32_t row,
                           int32_t fill_limit, bool eliminate)
{
    Equation eq;
    PfStatus status = check(ws, j, row, &eq);
    if (status != PF_OK) return status;
    if (eliminate && !eliminable(ws, j, row, &eq)) return PF_REJECTED;
    double lo, hi, lower = 0.0, upper = 0.0;
    remaining_sides(eq.pivot, eq.rhs, eq.lower, eq.upper, &lo, &hi);
    const int32_t mode = mode_of(ws, j, row, &eq);
    if (mode == SUB_MOVED)
    {
        const int32_t k = other_column(ws, j, row);
        status = moved_bounds(ws, k, pf_ws_coef(ws, row, k), lo, hi, &lower, &upper);
        if (status != PF_OK) return status;
    }
    Planned planned;
    if (!change_within(ws, j, row, mode, eq.pivot, fill_limit,
                       eliminate ? ws->nm.tiny : 0.0, &planned))
        return ws->failed ? PF_NO_MEMORY : PF_REJECTED;
    return commit(ws, j, row, &eq, &planned, mode, lo, hi, lower, upper);
}

PfStatus pf_substitute(PfWorkspace *ws, int32_t j, int32_t row, int32_t fill_limit)
{
    return substitute(ws, j, row, fill_limit, false);
}

PfStatus pf_eliminate(PfWorkspace *ws, int32_t j, int32_t row, int32_t fill_limit)
{
    return substitute(ws, j, row, fill_limit, true);
}

/* eliminable() with every bound of x_j implied, so that nothing of the row is
 * left (SUB_DROPPED): the members of a block (eliminate_block.c). */
static bool leaves_nothing(const PfWorkspace *ws, int32_t j, int32_t row,
                           Equation *eq)
{
    return eliminable(ws, j, row, eq) && !pf_finite(eq->lower) &&
           !pf_finite(eq->upper);
}

bool pf_eliminate_admits(const PfWorkspace *ws, int32_t j, int32_t row)
{
    Equation eq;
    return check(ws, j, row, &eq) == PF_OK && leaves_nothing(ws, j, row, &eq);
}

PfStatus pf_eliminate_settled(PfWorkspace *ws, int32_t j, int32_t row)
{
    Equation eq;
    if (check(ws, j, row, &eq) != PF_OK || !leaves_nothing(ws, j, row, &eq))
        return PF_REJECTED;
    /* The block's precondition counted on the workspace before its first member
     * (eliminate_block.c): each member plans its own writes. */
    const Planned planned = {false, false, false};
    return commit(ws, j, row, &eq, &planned, SUB_DROPPED, -PF_INF, PF_INF, 0.0, 0.0);
}

/* ---- Inverse ------------------------------------------------------------ */

/* sum_{k != j} a_k x_k */
static double rest_of_row(const SubRecord *s, const double *x)
{
    double sum = 0.0;
    for (int64_t p = 0; p < s->n_cols; ++p) sum += s->a[p] * x[s->col[p]];
    return sum;
}

/* x_j within [lower, upper] when the record clips it. */
static double clip(const SubRecord *s, double x, double lower, double upper)
{
    return s->clipped ? pf_min(pf_max(x, lower), upper) : x;
}

static void undo_primal(const PfRecord *record, PfRecoverState *state)
{
    const SubRecord s = decode(record);
    state->x[s.j] =
        clip(&s, (s.rhs - rest_of_row(&s, state->x)) / s.pivot, s.lower, s.upper);
}

/* A ray clips x_j into the recession cone of its bounds. */
static void undo_ray(const PfRecord *record, PfRecoverState *state)
{
    const SubRecord s = decode(record);
    state->x[s.j] =
        clip(&s, -rest_of_row(&s, state->x) / s.pivot,
             pf_finite(s.lower) ? 0.0 : -PF_INF, pf_finite(s.upper) ? 0.0 : PF_INF);
}

/* y' of the header: the multiplier of what became of the row. A normal of x_k on a
 * bound that came from x_j belongs to the row, as a_k y'. */
static double reduced_multiplier(const SubRecord *s, PfRecoverState *state)
{
    if (s->mode == SUB_KEPT) return state->y[s->row];
    if (s->mode == SUB_DROPPED) return 0.0;
    const int32_t k = s->col[0];
    const double zk = state->z[k];
    if (!(zk > 0.0 && s->upper_moved) && !(zk < 0.0 && s->lower_moved)) return 0.0;
    state->z[k] = 0.0;
    return zk / s->a[0];
}

static void restore_multipliers(const SubRecord *s, PfRecoverState *state,
                                double gradient)
{
    const double reduced = reduced_multiplier(s, state);
    double force = gradient + pf_affine_gradient(state, s->n_g, s->affine_row, s->g);
    for (int64_t p = 0; p < s->n_rows; ++p)
        force += s->a_in_row[p] * state->y[s->in_row[p]];
    state->y[s->row] = reduced - force / s->pivot;
    state->z[s->j] = -s->pivot * reduced;
}

/* g_j = c_j + q_jj x_j + q'x + r'w, with x_j already recovered. */
static double gradient_of(const SubRecord *s, const PfRecoverState *state)
{
    const double *x = state->x;
    double gradient = s->cost;
    if (s->qjj != 0.0) gradient += s->qjj * x[s->j];
    for (int64_t p = 0; p < s->n_q; ++p) gradient += s->q[p] * x[s->partner[p]];
    return gradient + pf_factor_gradient(state, s->n_r, s->factor_row, s->r);
}

static void undo_dual(const PfRecord *record, PfRecoverState *state)
{
    const SubRecord s = decode(record);
    restore_multipliers(&s, state, gradient_of(&s, state));
}

static void undo_farkas(const PfRecord *record, PfRecoverState *state)
{
    const SubRecord s = decode(record);
    restore_multipliers(&s, state, 0.0);
}

const PfRecordOps pf_substitute_ops = {
    "substitute", PF_CAN_PRIMAL | PF_CAN_DUAL | PF_CAN_FARKAS | PF_CAN_RAY,
    undo_primal,  undo_dual,
    undo_farkas,  undo_ray};
