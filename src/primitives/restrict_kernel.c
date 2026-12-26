/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* restrict_kernel: reduces PSD cone k, direct, of order n, to a face {X : Xk = 0 for
 * k in N} that rows force, X = V Y V'. The matrix indices P leave: row p of X, p in
 * P, is Σ_j t_pj X_j. over the kept indices j, Y is X on the kept indices, and V is
 * the identity on them and t_p' on row p; N = null(V') is spanned by the kernel
 * directions k_p = e_p - Σ_j t_pj e_j. Two proofs give such faces.
 *
 * Kernel face (sp_restrict_kernel(k, row, side, pivot)). Side `side` of row `row`
 * of A is exactly 0, its box columns sit at bounds exactly 0 toward it
 * (sp_forcing_box), and its slice on k, negated for a lower side, is σ = d uu' with
 * d > 0 and |u_j| equal on S = supp u, |S| >= 2 (sp_geometry_kernel). Each other
 * slice is supported toward the side (sp_geometry_dual) or is such a σ of its own
 * cone. Every term of the row is then at least 0 toward the side, which is 0: <σ,
 * X> = d u'Xu = 0, and X ⪰ 0 gives Xu = 0. P = {p}, the pivot, an index of S; with
 * t = u / u_p (±1 on S), row p of X is -Σ_{j in S \ p} t_j X_j. The proof row loses
 * its slice on k, which the face makes zero (V'σV = 0), and goes when nothing else
 * is left of it. Its proof term is σ itself, through the row.
 *
 * Merges (sp_merge_indices(k, tree, extra, rows, input_rows)). Live equality rows
 * of one entry fix X_ii = a > 0, X_jj = b > 0 and X_ij = c with c^2 = ab up to the
 * rounding of the sqrt 2 that the row of X_ij carries (sp_geometry_singular_minor):
 * u = b e_i - c e_j has u'Xu = b (ab - c^2) = 0, so Xu = 0, and row j of X is
 * sign(c) sqrt(b / a) times row i (sp_geometry_merge_ratio). The first `tree` pairs
 * come as a forest, the parent i of each a root or the child of an earlier pair,
 * its child j new; P is the children, and the row of t of a child is its ratio r to
 * its root, the product of the ratios on its path. A ratio takes its magnitude from
 * the diagonals, which carry no sqrt 2, and its sign from c. The three rows of each
 * pair stay: the expressions make them parallel rows of the root's, which
 * parallel_rows removes (or which prove infeasibility, where other pairs contradict
 * the forest). Each pair's proof term is u_e u_e' / |u_e|^2, u_e = r_j e_i - r_i
 * e_j, in N exactly, which its three rows realize: the combination's right-hand
 * side is a multiple of ab - c^2, zero to that rounding. The `extra` pairs after the
 * forest's change nothing but the record: each lies in one tree and agrees with its
 * ratios (sp_geometry_merge_consistent: the sign of r_i r_j, the magnitude to the
 * roundings of the path), so that its rows realize its term as a tree pair's do,
 * and L holds every pair a group has, not its tree's edges alone: for m indices
 * fixed pairwise with ratios 1, L on the group's part of N is m / 2 times the
 * identity, where a star's has eigenvalues from 1 / 2 to m / 2, and the repair's λ
 * is up to m times smaller. With input_rows every row must be a row of the input,
 * unchanged (sp_ws_input_row): then no merge rests on a row that another reduction
 * wrote, whose recovery may repair in turn.
 *
 * Forward. In svec, each slot of a row or column of P is linear in the kept slots:
 * X_ab = t_a'Y t_b (t_a = e_a for a kept), so that slot (a, b) = f_ab Σ_{j, l} t_aj
 * t_bl X_jl, f the svec's 1 or sqrt2; X ⪰ 0 on the face holds exactly when Y ⪰ 0.
 * Those columns leave: each row that holds one takes its expression
 * (sp_ws_open_vector), and so does the cost; the cone keeps the indices but P (an
 * order of one leaves a box column x >= 0). First, when a live equality row r other
 * than a kernel face's proof holds the diagonal (p, p) of a leaving index alone, its
 * cost moves into the constant through r, c0 += c_pp b_r / a_r, so that it does not
 * spread over the pairs of t_p.
 *
 * Refused, with nothing changed: an affine cone or another type; a proof that does
 * not hold on the stored rows (above); a leaving column with a finite bound, or
 * with an entry in Q, R or G, where the expressions would have to be written too;
 * and, for a kernel face, fill: the change of nnz(A) + nnz(c), the proof row's slice
 * removed and cancellations not counted, above `fill_limit`. Merges add no entry:
 * each leaving slot is a multiple of one kept slot.
 *
 * Inverses. PRIMAL and RAY: each leaving slot from its expression. DUAL (FARKAS the
 * same without the gradient), with y at this stage: each leaving column takes its
 * stationarity without a kernel face's proof row, w_L = -(c_L + Σ_{r != proof} a_rL
 * y_r); the kept columns give back what the expressions moved into their rows and
 * cost, z_K -= E'w_L, E the expressions; then the proof row of a kernel face its
 * slice's term, z -= y_proof σ. The cone's multiplier S = -z then has V'SV equal to
 * the reduced cone's, in K* of order n - |P|: S lies in the dual of the face, not
 * always in K*. The repair adds the least λ >= 0 with S + λL ⪰ -eps I, L = Σ_e w_e
 * u_e u_e' over the proof terms, whose range is N (sp_geometry_kernel_repair), to
 * the multipliers of the proof rows, λ times each row's factor, the rows' other
 * columns absorbing it through their snapshots, as restrict_cone repairs a face;
 * the sides of the proofs combine to 0 (to the rounding of sqrt 2 for merges), so
 * that λ changes neither objective nor complementarity. Such a λ is finite only for
 * eps > 0 in general, and grows like 1 / eps. The three rows of a merged pair of the
 * forest hold one more direction that costs nothing and leaves V'SV: C_e = u_e e_i'
 * + e_i u_e', i the parent, which moves multiplier among those rows. A reduced
 * multiplier that parallel rows leave on the root's row alone couples S between
 * range V and N outside the range of V'SV, and asks a λ of the order of 1 / eps; so
 * the repair first takes eta_e C_e, eta least squares on that coupling, and then λ
 * (the rows of one entry that hold C_e's slots, found through their snapshots,
 * realize it; a kernel face has none, nor do the pairs off the forest). C_e moves
 * the coupling only along the root's column of V, one direction per group: where
 * V'SV has one zero eigenvalue, as at a reduced multiplier on the boundary of the
 * dual cone with a simple zero, that removes it and λ does not depend on eps; where
 * it has several, as at an optimum whose X has rank above one, a part stays, and λ
 * and the recovered multipliers grow like 1 / eps. eps is the request's tolerance
 * divided by j + 1, j the kernel records before this one on the tape, less
 * kernel_repair_margin of it, which the rounding of the factorization may take:
 * spruce_evaluate divides the distance to K* by 1 + the multipliers' norm, at least
 * 1, so that a least eigenvalue of -tolerance is within the tolerance at every
 * scale; and a repair leaves its multiplier at -eps, which the repairs of the
 * records before it, replayed after it, must hold strictly inside their own eps.
 * Last, y_r of each row that moved a cost gives it back, y_r -= c_pp / a_r. The face
 * is no coordinate face, so it has no normal of the public form: the record repairs
 * with face normals too, on the matrix indices that the faces of those normals leave
 * (SpRecoverState.zero_on_face), and the presolver does not list it. */

#include "coordinates.h"
#include "options/options.h"

#include <stdlib.h>
#include <string.h>

#define KERNEL_HEADER 8

/* ---- The face ----------------------------------------------------------- */

/* P and the rows of t: row q (of p = leaving[q]) holds entries start[q] ..
 * start[q + 1] of kept and t; place maps a matrix index to its place in P, or -1. */
typedef struct
{
    int32_t n, np;
    const int32_t *leaving, *start, *kept;
    const double *t;
    const int32_t *place;
} Face;

/* The slots of the rows and columns of P in svec order: row a of the triangle, then
 * its columns b <= a, every one when a leaves, else those in P. */
typedef struct
{
    int32_t a, b, q;
} Walk;

static bool walk_next(const Face *f, Walk *w, int32_t *a, int32_t *b)
{
    while (w->a < f->n)
    {
        if (f->place[w->a] >= 0)
        {
            if (w->b <= w->a)
            {
                *a = w->a;
                *b = w->b++;
                return true;
            }
        }
        else if (w->q < f->np && f->leaving[w->q] < w->a)
        {
            *a = w->a;
            *b = f->leaving[w->q++];
            return true;
        }
        ++w->a;
        w->b = w->q = 0;
    }
    return false;
}

/* The most entries an expression has: r (r + 1) / 2 for the diagonal of a leaving
 * index, r^2 for a slot of two, r for a kept and a leaving index, r the longest row
 * of t. */
static int64_t expression_capacity(const Face *f)
{
    int64_t r = 1;
    for (int32_t q = 0; q < f->np; ++q)
        if (f->start[q + 1] - f->start[q] > r) r = f->start[q + 1] - f->start[q];
    return f->np > 1 ? r * r : r * (r + 1) / 2;
}

/* One side of a slot: the row of t of a leaving index, or a kept index alone. */
typedef struct
{
    int32_t count;
    const int32_t *index;
    const double *t;
} Side;

static Side side_of(const Face *f, const int32_t *self, int32_t i)
{
    static const double one = 1.0;
    const int32_t q = f->place[i];
    Side s = {1, self, &one};
    if (q >= 0)
    {
        s.count = f->start[q + 1] - f->start[q];
        s.index = f->kept + f->start[q];
        s.t = f->t + f->start[q];
    }
    return s;
}

/* t of a side at index j, by bisection: false when the side does not reach j. */
static bool t_at(const Side *s, int32_t j, double *t)
{
    int32_t lo = 0, hi = s->count;
    while (lo < hi)
    {
        const int32_t mid = lo + (hi - lo) / 2;
        if (s->index[mid] < j)
            lo = mid + 1;
        else
            hi = mid;
    }
    const bool found = lo < s->count && s->index[lo] == j;
    *t = found ? s->t[lo] : 0.0;
    return found;
}

/* The expression of leaving slot (a, b) over the kept slots: their slots, factors
 * m (products of t) and whether sqrt2 scales them, each coefficient sqrt2 m or m.
 * X_aa = Σ_{x >= y} (2 - [x = y]) t_x t_y X_xy, pairs in the order of t (the off-
 * diagonal ones sqrt2 m on their slots); for a != b, slot (a, b) = sqrt2 Σ_{j, l}
 * t_aj t_bl X_jl, which is sqrt2 t_aj t_bj on a diagonal (j, j) and t_aj t_bl +
 * t_al t_bj on a slot (j, l). Entries whose factor cancels to zero are left out.
 * Returns their number. */
static int64_t expression(const Face *f, int32_t a, int32_t b, int32_t *slot,
                          double *m, uint8_t *scaled)
{
    const int32_t self[2] = {a, b};
    const Side A = side_of(f, self, a), B = side_of(f, self + 1, b);
    int64_t n = 0;
    if (a == b)
    {
        for (int32_t x = 0; x < A.count; ++x)
            for (int32_t y = 0; y <= x; ++y)
            {
                slot[n] = sp_geometry_psd_slot(A.index[x], A.index[y]);
                m[n] = A.t[x] * A.t[y];
                scaled[n] = (uint8_t) (x != y);
                n += m[n] != 0.0;
            }
        return n;
    }
    const bool both = A.count > 1 && B.count > 1;
    for (int32_t x = 0; x < A.count; ++x)
        for (int32_t y = 0; y < B.count; ++y)
        {
            const int32_t j = A.index[x], l = B.index[y];
            double v = A.t[x] * B.t[y], ta = 0.0, tb = 0.0;
            /* the slot (j, l) also takes t_al t_bj: written once, at j > l */
            if (j != l && both && t_at(&A, l, &ta) && t_at(&B, j, &tb))
            {
                if (j < l) continue;
                v += ta * tb;
            }
            slot[n] = sp_geometry_psd_slot(j, l);
            m[n] = v;
            scaled[n] = (uint8_t) (j == l);
            n += m[n] != 0.0;
        }
    return n;
}

/* ---- Forward ------------------------------------------------------------ */

typedef struct
{
    int32_t k, n, dim;
    int32_t row; /* a kernel face's proof row, whose slice leaves; -1 for merges */
    SpSide side;
    int32_t slice;   /* the entries of that slice */
    double *proof;   /* per slot: the proof row's coefficient, 0 off its slice */
    int32_t *coords; /* the cone's columns by slot */
    /* the face */
    int32_t np;
    int32_t *leaving, *start, *kept, *place;
    double *t;
    /* the proof terms: entries term_start[e] .. term_start[e + 1], weights w, and
     * the index of each one's coupling, -1 none */
    int32_t terms;
    int32_t *term_start, *term_index, *couple;
    double *term_u, *w;
    /* the rows that take λ L: λ times their factors */
    int32_t n_real;
    int32_t *real_row, *real_snapshot;
    double *real_factor;
    /* the costs of leaving diagonals that move into the constant */
    int32_t moves;
    int32_t *move_row, *move_p;
    double *move_a, *move_c;
    /* scratch: an expression */
    int32_t *e_slot, *e_col;
    double *e_m, *e_val;
    uint8_t *e_scaled;
} Kernel;

static void release(Kernel *g)
{
    free(g->proof);
    free(g->coords);
    free(g->leaving);
    free(g->start);
    free(g->kept);
    free(g->place);
    free(g->t);
    free(g->term_start);
    free(g->couple);
    free(g->term_index);
    free(g->term_u);
    free(g->w);
    free(g->real_row);
    free(g->real_snapshot);
    free(g->real_factor);
    free(g->move_row);
    free(g->move_p);
    free(g->move_a);
    free(g->move_c);
    free(g->e_slot);
    free(g->e_col);
    free(g->e_m);
    free(g->e_val);
    free(g->e_scaled);
}

static Face face_of(const Kernel *g)
{
    const Face f = {g->n, g->np, g->leaving, g->start, g->kept, g->t, g->place};
    return f;
}

/* The cone and its columns, and the face's arrays for np leaving indices and nt
 * entries of t. */
static SpStatus open_face(const SpWorkspace *ws, int32_t k, int32_t np, int32_t nt,
                          Kernel *g)
{
    if (k < 0 || k >= ws->cones.count) return SP_REJECTED;
    const SpConeInfo *cone = &ws->cones.cone[k];
    if (!cone->live || cone->affine || cone->type != SPRUCE_PSD || cone->order < 2)
        return SP_REJECTED;
    g->k = k;
    g->n = cone->order;
    g->dim = cone->dim;
    const size_t n = (size_t) g->n + 1, dim = (size_t) g->dim;
    g->coords = malloc(dim * sizeof(int32_t));
    g->proof = calloc(dim, sizeof(double));
    g->place = malloc(n * sizeof(int32_t));
    g->leaving = malloc(((size_t) np + 1) * sizeof(int32_t));
    g->start = malloc(((size_t) np + 2) * sizeof(int32_t));
    g->kept = malloc(((size_t) nt + 1) * sizeof(int32_t));
    g->t = malloc(((size_t) nt + 1) * sizeof(double));
    if (!g->coords || !g->proof || !g->place || !g->leaving || !g->start ||
        !g->kept || !g->t)
        return SP_NO_MEMORY;
    memcpy(g->coords, sp_cone_coords(&ws->cones, k), dim * sizeof(int32_t));
    for (int32_t i = 0; i < g->n; ++i) g->place[i] = -1;
    return SP_OK;
}

/* The column of slot (a, b) of the face's cone. */
static int32_t column_of(const Kernel *g, int32_t a, int32_t b)
{
    return g->coords[sp_geometry_psd_slot(a, b)];
}

/* The move of slot (a, b), when it is a leaving diagonal whose cost moves; -1. */
static int32_t move_of(const Kernel *g, int32_t a, int32_t b)
{
    for (int32_t x = 0; a == b && x < g->moves; ++x)
        if (g->move_p[x] == a) return x;
    return -1;
}

/* What the face needs once P is known: every leaving column may leave; the costs
 * of leaving diagonals that a row fixes alone (but a kernel face's proof) move; the
 * scratch of an expression. */
static SpStatus settle(SpWorkspace *ws, Kernel *g)
{
    const Face f = face_of(g);
    Walk walk = {0, 0, 0};
    int32_t a, b;
    while (walk_next(&f, &walk, &a, &b))
        if (!sp_may_leave(ws, column_of(g, a, b))) return SP_REJECTED;
    const size_t np = (size_t) g->np + 1;
    g->move_row = malloc(np * sizeof(int32_t));
    g->move_p = malloc(np * sizeof(int32_t));
    g->move_a = malloc(np * sizeof(double));
    g->move_c = malloc(np * sizeof(double));
    const size_t capacity = (size_t) expression_capacity(&f);
    g->e_slot = malloc(capacity * sizeof(int32_t));
    g->e_col = malloc(capacity * sizeof(int32_t));
    g->e_m = malloc(capacity * sizeof(double));
    g->e_val = malloc(capacity * sizeof(double));
    g->e_scaled = malloc(capacity);
    if (!g->move_row || !g->move_p || !g->move_a || !g->move_c || !g->e_slot ||
        !g->e_col || !g->e_m || !g->e_val || !g->e_scaled)
        return SP_NO_MEMORY;
    g->moves = 0;
    for (int32_t q = 0; q < g->np; ++q)
    {
        const int32_t p = g->leaving[q], pp = column_of(g, p, p);
        if (ws->c[pp] == 0.0) continue;
        const int32_t r = sp_fixing_singleton(ws, pp, g->row);
        if (r < 0) continue;
        g->move_row[g->moves] = r;
        g->move_p[g->moves] = p;
        g->move_a[g->moves] = sp_matrix_vals(&ws->A, r)[0];
        g->move_c[g->moves++] = ws->c[pp];
    }
    return SP_OK;
}

/* The expression of a leaving slot into the scratch, as columns and coefficients;
 * returns its entries. */
static int64_t write_expression(const Kernel *g, int32_t a, int32_t b)
{
    const Face f = face_of(g);
    const int64_t n = expression(&f, a, b, g->e_slot, g->e_m, g->e_scaled);
    for (int64_t x = 0; x < n; ++x)
    {
        g->e_col[x] = g->coords[g->e_slot[x]];
        g->e_val[x] = g->e_scaled[x] ? SP_SVEC_SQRT2 * g->e_m[x] : g->e_m[x];
    }
    return n;
}

/* The change of nnz(A) + nnz(c) the reduction makes, cancellations not counted:
 * each row that holds leaving columns gains the slots of their expressions it does
 * not hold and loses them; the cost the same; a kernel face's proof row loses its
 * slice. `mark` (dim bytes, zero) and the workspace's scatter, over the rows, are
 * left as they were. */
static int64_t fill(SpWorkspace *ws, const Kernel *g, uint8_t *mark)
{
    const SpCones *cones = &ws->cones;
    const Face f = face_of(g);
    int64_t change = -g->slice;
    SpIntVec rows = {0}, marked = {0};
    Walk walk = {0, 0, 0};
    int32_t a, b;
    while (change != INT64_MAX && walk_next(&f, &walk, &a, &b))
    {
        const int32_t L = column_of(g, a, b);
        const int32_t *in = sp_matrix_cols(&ws->AT, L);
        for (int64_t q = 0; q < sp_ws_col_len(ws, L) && change != INT64_MAX; ++q)
        {
            const int32_t r = in[q];
            if (r == g->row || ws->scatter[r] >= 0) continue;
            ws->scatter[r] = 0;
            if (sp_int_push(&rows, r) != SP_OK)
            {
                change = INT64_MAX;
                break;
            }
            /* the row's slots of cone k, then the slots its expressions add */
            const int32_t *cols = sp_matrix_cols(&ws->A, r);
            const int64_t len = sp_ws_row_len(ws, r);
            for (int64_t e = 0; e < len; ++e)
                if (sp_cone_of_col(cones, cols[e]) == g->k)
                    mark[cones->col_slot[cols[e]]] = 1;
            for (int64_t e = 0; e < len && change != INT64_MAX; ++e)
            {
                if (sp_cone_of_col(cones, cols[e]) != g->k) continue;
                int32_t i, j;
                sp_geometry_psd_pair(cones->col_slot[cols[e]], &i, &j);
                if (g->place[i] < 0 && g->place[j] < 0) continue;
                --change;
                const int64_t n = write_expression(g, i, j);
                for (int64_t x = 0; x < n; ++x)
                {
                    if (mark[g->e_slot[x]]) continue;
                    mark[g->e_slot[x]] = 1;
                    ++change;
                    if (sp_int_push(&marked, g->e_slot[x]) != SP_OK)
                    {
                        change = INT64_MAX;
                        break;
                    }
                }
            }
            for (int64_t e = 0; e < len; ++e)
                if (sp_cone_of_col(cones, cols[e]) == g->k)
                    mark[cones->col_slot[cols[e]]] = 0;
            for (int64_t x = 0; x < marked.count; ++x) mark[marked.data[x]] = 0;
            marked.count = 0;
        }
    }
    for (int64_t x = 0; x < rows.count; ++x) ws->scatter[rows.data[x]] = -1;
    /* the cost: a moved diagonal costs nothing */
    walk = (Walk) {0, 0, 0};
    while (change != INT64_MAX && walk_next(&f, &walk, &a, &b))
    {
        const int32_t L = column_of(g, a, b);
        if (ws->c[L] == 0.0 || move_of(g, a, b) >= 0) continue;
        --change;
        const int64_t n = write_expression(g, a, b);
        for (int64_t x = 0; x < n; ++x)
        {
            const int32_t s = g->e_slot[x];
            if (mark[s] || ws->c[g->coords[s]] != 0.0) continue;
            mark[s] = 1;
            ++change;
            if (sp_int_push(&marked, s) != SP_OK)
            {
                change = INT64_MAX;
                break;
            }
        }
    }
    for (int64_t x = 0; x < marked.count; ++x) mark[marked.data[x]] = 0;
    sp_int_free(&rows);
    sp_int_free(&marked);
    return change;
}

/* ---- Kernel faces ------------------------------------------------------- */

/* Whether slice `slice` of cone `cone` is supported toward the side (sign): in K*,
 * certified, or the pattern of a kernel face of a direct PSD cone. */
static SpStatus supported(const SpWorkspace *ws, int32_t cone, SpSlice slice,
                          double sign, SpRowSlices *slices)
{
    const SpConeShape shape = sp_cone_shape(ws, cone);
    const SpGeometryWork work = sp_row_slices_work(slices, &shape, slice.n);
    if (!work.ints) return SP_NO_MEMORY;
    if (sp_geometry_dual(&shape, slice, sign, work) != SP_DUAL_UNCERTIFIED)
        return SP_OK;
    if (shape.type != SPRUCE_PSD || ws->cones.cone[cone].affine) return SP_REJECTED;
    const size_t order = (size_t) shape.order + 1;
    int32_t *index = malloc(2 * order * sizeof(int32_t));
    double *t = malloc(order * sizeof(double));
    int32_t m = 0;
    double d = 0.0;
    SpStatus status = !index || !t ? SP_NO_MEMORY : SP_REJECTED;
    if (status == SP_REJECTED &&
        sp_geometry_kernel(&shape, slice, sign, index, t, &m, &d, index + order))
        status = SP_OK;
    free(index);
    free(t);
    return status;
}

/* The proof of a kernel face: row `row` forcing toward `side`, its slice on k the
 * pattern, its other slices supported; S into index (m entries), the signs of u on
 * it into u, d, map (per matrix index its place in S or -1), and the slice by
 * slot. */
static SpStatus kernel_proof(const SpWorkspace *ws, Kernel *g, int32_t *index,
                             double *u, int32_t *m, double *d, int32_t *map)
{
    if (g->row < 0 || g->row >= ws->m || !sp_forcing_box(ws, g->row, g->side))
        return SP_REJECTED;
    const double sign = g->side == SP_UPPER ? 1.0 : -1.0;
    SpRowSlices slices = {0};
    SpStatus status = sp_row_slices(ws, g->row, &slices);
    bool found = false;
    for (int32_t s = 0; status == SP_OK && s < slices.count; ++s)
    {
        const SpSlice slice = sp_row_slice(&slices, s);
        if (slices.cone[s] != g->k)
        {
            status = supported(ws, slices.cone[s], slice, sign, &slices);
            continue;
        }
        const SpConeShape shape = sp_cone_shape(ws, g->k);
        found = sp_geometry_kernel(&shape, slice, sign, index, u, m, d, map);
        if (!found) status = SP_REJECTED;
        for (int32_t e = 0; found && e < slice.n; ++e)
            g->proof[slice.slot[e]] = slice.val[e];
        g->slice = slice.n;
    }
    sp_row_slices_free(&slices);
    return status == SP_OK && !found ? SP_REJECTED : status;
}

/* A kernel face's data: P = {p} with the row -t_j on S \ p, t = u / u_p, and one
 * proof term, σ = d tt' through the proof row, with the sign of its side. */
static SpStatus prepare_kernel(SpWorkspace *ws, int32_t k, int32_t row, SpSide side,
                               int32_t pivot, int64_t fill_limit, Kernel *g)
{
    memset(g, 0, sizeof(*g));
    g->row = row;
    g->side = side;
    if (k < 0 || k >= ws->cones.count) return SP_REJECTED;
    SpStatus status = open_face(ws, k, 1, ws->cones.cone[k].order, g);
    if (status != SP_OK) return status;
    const size_t n = (size_t) g->n + 1;
    int32_t *index = malloc(n * sizeof(int32_t)), *map = malloc(n * sizeof(int32_t));
    double *u = malloc(n * sizeof(double)), d = 0.0;
    int32_t m = 0, p = -1, q = -1;
    status = !index || !map || !u ? SP_NO_MEMORY
                                  : kernel_proof(ws, g, index, u, &m, &d, map);
    /* the pivot: a diagonal of S */
    if (status == SP_OK &&
        (pivot < 0 || pivot >= ws->n || sp_cone_of_col(&ws->cones, pivot) != k))
        status = SP_REJECTED;
    if (status == SP_OK)
    {
        sp_geometry_psd_pair(ws->cones.col_slot[pivot], &p, &q);
        if (p != q || map[p] < 0) status = SP_REJECTED;
    }
    g->term_start = malloc(2 * sizeof(int32_t));
    g->couple = malloc(sizeof(int32_t));
    g->term_index = malloc(n * sizeof(int32_t));
    g->term_u = malloc(n * sizeof(double));
    g->w = malloc(2 * sizeof(double));
    g->real_row = malloc(sizeof(int32_t));
    g->real_snapshot = malloc(sizeof(int32_t));
    g->real_factor = malloc(sizeof(double));
    if (status == SP_OK &&
        (!g->term_start || !g->couple || !g->term_index || !g->term_u || !g->w ||
         !g->real_row || !g->real_snapshot || !g->real_factor))
        status = SP_NO_MEMORY;
    if (status == SP_OK)
    {
        const double up = u[map[p]];
        int32_t nt = 0;
        for (int32_t a = 0; a < m; ++a)
        {
            const double t = u[a] * up;
            g->term_index[a] = index[a];
            g->term_u[a] = t;
            if (index[a] == p) continue;
            g->kept[nt] = index[a];
            g->t[nt++] = -t;
        }
        g->np = 1;
        g->leaving[0] = p;
        g->start[0] = 0;
        g->start[1] = nt;
        g->place[p] = 0;
        g->terms = 1;
        g->term_start[0] = 0;
        g->term_start[1] = m;
        g->couple[0] = -1;
        g->w[0] = d;
        g->w[1] = 0.0;
        g->n_real = 1;
        g->real_row[0] = row;
        g->real_factor[0] = side == SP_UPPER ? 1.0 : -1.0;
        status = settle(ws, g);
    }
    free(index);
    free(map);
    free(u);
    if (status != SP_OK) return status;
    uint8_t *mark = calloc((size_t) g->dim, 1);
    if (!mark) return SP_NO_MEMORY;
    const int64_t change = fill(ws, g, mark);
    free(mark);
    return change == INT64_MAX   ? SP_NO_MEMORY
           : change > fill_limit ? SP_REJECTED
                                 : SP_OK;
}

/* ---- Merges ------------------------------------------------------------- */

/* Whether row r is a live equality of one entry with a finite side on a column of
 * cone k: its slot, the value it fixes (side / a) and a. */
static bool fixing_row(const SpWorkspace *ws, int32_t r, int32_t k, int32_t *slot,
                       double *value, double *a)
{
    if (r < 0 || r >= ws->m || !sp_ws_row_live(ws, r) || sp_ws_row_len(ws, r) != 1 ||
        ws->row_lo[r] != ws->row_hi[r] || !sp_finite(ws->row_lo[r]))
        return false;
    const int32_t j = sp_matrix_cols(&ws->A, r)[0];
    *a = sp_matrix_vals(&ws->A, r)[0];
    if (sp_cone_of_col(&ws->cones, j) != k || *a == 0.0) return false;
    *slot = ws->cones.col_slot[j];
    *value = ws->row_lo[r] / *a;
    return true;
}

static int compare_ints(const void *x, const void *y)
{
    const int32_t a = *(const int32_t *) x, b = *(const int32_t *) y;
    return (a > b) - (a < b);
}

/* Each row that takes λ L once, the factors of its entries summed in their order:
 * `entries` rows and factors in, real_row and real_factor out. */
static SpStatus distinct_rows(Kernel *g, int32_t entries, const int32_t *row,
                              const double *factor)
{
    g->real_row = malloc((size_t) entries * sizeof(int32_t));
    g->real_snapshot = malloc((size_t) entries * sizeof(int32_t));
    g->real_factor = malloc((size_t) entries * sizeof(double));
    if (!g->real_row || !g->real_snapshot || !g->real_factor) return SP_NO_MEMORY;
    memcpy(g->real_row, row, (size_t) entries * sizeof(int32_t));
    qsort(g->real_row, (size_t) entries, sizeof(int32_t), compare_ints);
    int32_t distinct = 0;
    for (int32_t x = 0; x < entries; ++x)
        if (x == 0 || g->real_row[x] != g->real_row[distinct - 1])
            g->real_row[distinct++] = g->real_row[x];
    for (int32_t x = 0; x < distinct; ++x) g->real_factor[x] = 0.0;
    for (int32_t x = 0; x < entries; ++x)
    {
        int32_t lo = 0, hi = distinct - 1;
        while (lo < hi)
        {
            const int32_t mid = lo + (hi - lo) / 2;
            if (g->real_row[mid] < row[x])
                lo = mid + 1;
            else
                hi = mid;
        }
        g->real_factor[lo] += factor[x];
    }
    g->n_real = distinct;
    return SP_OK;
}

/* The values a pair's rows fix, read and tested as merges need them: rows r[0], r[1]
 * and r[2] fix X_ij = s / sqrt 2 (s the svec slot), X_ii = a and X_jj = b on
 * diagonals, i != j, a, b > 0 and the minor singular; their coefficients into c,
 * i and j into ij. With `input_rows` each row must be the input's, unchanged. */
static bool pair_rows(const SpWorkspace *ws, int32_t k, const int32_t *r,
                      bool input_rows, int32_t ij[2], double v[3], double c[3])
{
    int32_t sij = 0, sii = 0, sjj = 0, other = 0;
    if (!fixing_row(ws, r[0], k, &sij, &v[0], &c[0]) ||
        !fixing_row(ws, r[1], k, &sii, &v[1], &c[1]) ||
        !fixing_row(ws, r[2], k, &sjj, &v[2], &c[2]) ||
        !sp_geometry_psd_diagonal(sii) || !sp_geometry_psd_diagonal(sjj))
        return false;
    for (int x = 0; input_rows && x < 3; ++x)
        if (!sp_ws_input_row(ws, r[x])) return false;
    sp_geometry_psd_pair(sii, &ij[0], &other);
    sp_geometry_psd_pair(sjj, &ij[1], &other);
    return ij[0] != ij[1] && sij == sp_geometry_psd_slot(ij[0], ij[1]) &&
           v[1] > 0.0 && v[2] > 0.0 && sp_geometry_singular_minor(v[1], v[2], v[0]);
}

/* Term e of a pair (i, j) whose ratios to their root are ri and rj: u_e = rj e_i -
 * ri e_j and w_e = 1 / |u_e|^2, realized by its three rows r (coefficients c) with
 * the factors of w_e u_e u_e'; `couple` its coupling's index, -1 none. */
static void pair_term(Kernel *g, int32_t e, int32_t i, int32_t j, double ri,
                      double rj, int32_t couple, const int32_t *r, const double *c,
                      int32_t *real, double *factor)
{
    const double w = 1.0 / (ri * ri + rj * rj);
    g->term_start[e] = 2 * e;
    g->couple[e] = couple;
    g->term_index[2 * e] = i < j ? i : j;
    g->term_index[2 * e + 1] = i < j ? j : i;
    g->term_u[2 * e] = i < j ? rj : -ri;
    g->term_u[2 * e + 1] = i < j ? -ri : rj;
    g->w[e] = w;
    real[3 * e] = r[0];
    factor[3 * e] = -SP_SVEC_SQRT2 * w * ri * rj / c[0];
    real[3 * e + 1] = r[1];
    factor[3 * e + 1] = w * rj * rj / c[1];
    real[3 * e + 2] = r[2];
    factor[3 * e + 2] = w * ri * ri / c[2];
}

/* Merges: per pair e, rows[3e] fixes X_ij, rows[3e + 1] the parent's X_ii and
 * rows[3e + 2] the child's X_jj; each of the first `tree` pairs has a parent that is
 * a root or an earlier child, and a new child; each of the `extra` pairs after them
 * lies in one tree and agrees with its ratios. Refused also when a ratio to a root
 * is not a finite nonzero double. */
static SpStatus prepare_merges(SpWorkspace *ws, int32_t k, int32_t tree,
                               int32_t extra, const int32_t *rows, bool input_rows,
                               Kernel *g)
{
    memset(g, 0, sizeof(*g));
    g->row = -1;
    if (tree < 1 || extra < 0 || extra > INT32_MAX / 3 - tree) return SP_REJECTED;
    SpStatus status = open_face(ws, k, tree, tree, g);
    if (status != SP_OK) return status;
    const int32_t n = g->n, count = tree + extra, entries = 3 * count;
    /* per matrix index: 0 unseen, 1 root, 2 child; its root, its ratio to it, and
     * the pairs on its path from it */
    uint8_t *state = calloc((size_t) n, 1);
    int32_t *root = malloc((size_t) n * sizeof(int32_t));
    int32_t *depth = malloc((size_t) n * sizeof(int32_t));
    double *ratio = malloc((size_t) n * sizeof(double));
    int32_t *real = malloc((size_t) entries * sizeof(int32_t));
    double *factor = malloc((size_t) entries * sizeof(double));
    g->term_start = malloc(((size_t) count + 1) * sizeof(int32_t));
    g->couple = malloc(((size_t) count + 1) * sizeof(int32_t));
    g->term_index = malloc(2 * (size_t) count * sizeof(int32_t));
    g->term_u = malloc(2 * (size_t) count * sizeof(double));
    g->w = malloc(((size_t) count + 1) * sizeof(double));
    if (!state || !root || !depth || !ratio || !real || !factor || !g->term_start ||
        !g->couple || !g->term_index || !g->term_u || !g->w)
        status = SP_NO_MEMORY;
    for (int32_t e = 0; status == SP_OK && e < tree; ++e)
    {
        const int32_t *r = rows + 3 * (int64_t) e;
        int32_t ij[2];
        double v[3], c[3];
        if (!pair_rows(ws, k, r, input_rows, ij, v, c) || state[ij[1]] != 0)
        {
            status = SP_REJECTED;
            break;
        }
        const int32_t i = ij[0], j = ij[1];
        if (state[i] == 0)
        {
            state[i] = 1;
            root[i] = i;
            depth[i] = 0;
            ratio[i] = 1.0;
        }
        /* row j of X is sign(c) sqrt(b / a) times row i; a ratio, or a product of
         * them along the tree, that overflows or underflows is refused */
        const double ri = ratio[i],
                     rj = ri * sp_geometry_merge_ratio(v[1], v[2], v[0]);
        const double w = 1.0 / (ri * ri + rj * rj);
        if (!sp_finite(rj) || rj == 0.0 || !(w > 0.0) || !sp_finite(w) ||
            !sp_finite(w * rj * rj))
        {
            status = SP_REJECTED;
            break;
        }
        state[j] = 2;
        root[j] = root[i];
        depth[j] = depth[i] + 1;
        ratio[j] = rj;
        pair_term(g, e, i, j, ri, rj, i, r, c, real, factor);
    }
    /* the pairs off the forest: proof terms alone, without a coupling */
    for (int32_t e = tree; status == SP_OK && e < count; ++e)
    {
        const int32_t *r = rows + 3 * (int64_t) e;
        int32_t ij[2];
        double v[3], c[3];
        if (!pair_rows(ws, k, r, input_rows, ij, v, c))
        {
            status = SP_REJECTED;
            break;
        }
        const int32_t i = ij[0], j = ij[1];
        if (state[i] == 0 || state[j] == 0 || root[i] != root[j] ||
            !sp_geometry_merge_consistent(ratio[i], ratio[j], v[1], v[2], v[0],
                                          depth[i] + depth[j]))
        {
            status = SP_REJECTED;
            break;
        }
        pair_term(g, e, i, j, ratio[i], ratio[j], -1, r, c, real, factor);
    }
    if (status == SP_OK)
    {
        g->terms = count;
        g->term_start[count] = 2 * count;
        g->w[count] = 0.0;
        /* P, increasing, each child's row of t its ratio at its root */
        for (int32_t i = 0; i < n; ++i)
        {
            if (state[i] != 2) continue;
            g->place[i] = g->np;
            g->leaving[g->np] = i;
            g->start[g->np] = g->np;
            g->kept[g->np] = root[i];
            g->t[g->np++] = ratio[i];
        }
        g->start[g->np] = g->np;
        status = distinct_rows(g, entries, real, factor);
    }
    free(state);
    free(root);
    free(depth);
    free(ratio);
    free(real);
    free(factor);
    return status == SP_OK ? settle(ws, g) : status;
}

/* ---- Record and apply --------------------------------------------------- */

/* The record:
 *
 *   (k, 0) (n, 0) (row, sign) (j, 0) (|P|, 0) (terms, 0) (rows, 0) (moves, 0)
 *   (p, 0)...                    P, increasing
 *   (start, 0)...                |P| + 1: the rows of t
 *   (j, t_pj)...                 the rows of t
 *   (term_start, w_e)...         terms + 1 (the last weight 0)
 *   (couple, 0)...               per term: the index of its coupling, -1 none
 *   (i, u_e,i)...                the terms' entries
 *   (r, factor)... (snapshot, 0)...    the rows that take λ L
 *   (r, a_r)... (p, c_pp)...           the moved costs
 *   (x, a)...                    the cone's columns in slot order, each with its
 *                                coefficient in a kernel face's proof row (0 off
 *                                its slice)
 *   per leaving slot in svec order, its column as it leaves:
 *   (rows, c) (r, a_r)...        its cost (0 when moved) and its entries but the
 *                                proof row's
 *
 * row = -1 (sign 0) for merges; j the kernel records on the tape before it. */
static void record(SpWorkspace *ws, const Kernel *g)
{
    SpTape *tape = ws->tape;
    int32_t before = 0; /* the kernel records on the tape before this one */
    for (int64_t r = 0; r < tape->count; ++r)
        before += tape->kind[r] == SP_REC_RESTRICT_KERNEL;
    const Face f = face_of(g);
    const double sign = g->row < 0 ? 0.0 : g->side == SP_UPPER ? 1.0 : -1.0;
    sp_tape_begin(tape, SP_REC_RESTRICT_KERNEL);
    sp_tape_push(tape, g->k, 0.0);
    sp_tape_push(tape, g->n, 0.0);
    sp_tape_push(tape, g->row, sign);
    sp_tape_push(tape, before, 0.0);
    sp_tape_push(tape, g->np, 0.0);
    sp_tape_push(tape, g->terms, 0.0);
    sp_tape_push(tape, g->n_real, 0.0);
    sp_tape_push(tape, g->moves, 0.0);
    for (int32_t q = 0; q < g->np; ++q) sp_tape_push(tape, g->leaving[q], 0.0);
    for (int32_t q = 0; q <= g->np; ++q) sp_tape_push(tape, g->start[q], 0.0);
    for (int32_t x = 0; x < g->start[g->np]; ++x)
        sp_tape_push(tape, g->kept[x], g->t[x]);
    for (int32_t e = 0; e <= g->terms; ++e)
        sp_tape_push(tape, g->term_start[e], g->w[e]);
    for (int32_t e = 0; e < g->terms; ++e) sp_tape_push(tape, g->couple[e], 0.0);
    for (int32_t x = 0; x < g->term_start[g->terms]; ++x)
        sp_tape_push(tape, g->term_index[x], g->term_u[x]);
    for (int32_t x = 0; x < g->n_real; ++x)
        sp_tape_push(tape, g->real_row[x], g->real_factor[x]);
    for (int32_t x = 0; x < g->n_real; ++x)
        sp_tape_push(tape, g->real_snapshot[x], 0.0);
    for (int32_t x = 0; x < g->moves; ++x)
        sp_tape_push(tape, g->move_row[x], g->move_a[x]);
    for (int32_t x = 0; x < g->moves; ++x)
        sp_tape_push(tape, g->move_p[x], g->move_c[x]);
    for (int32_t s = 0; s < g->dim; ++s)
        sp_tape_push(tape, g->coords[s], g->proof[s]);
    Walk walk = {0, 0, 0};
    int32_t a, b;
    while (walk_next(&f, &walk, &a, &b))
    {
        const int32_t L = column_of(g, a, b);
        const int32_t *rows = sp_matrix_cols(&ws->AT, L);
        const double *vals = sp_matrix_vals(&ws->AT, L);
        const int64_t len = sp_ws_col_len(ws, L);
        const bool proof = g->proof[sp_geometry_psd_slot(a, b)] != 0.0;
        sp_tape_push(tape, (int32_t) (len - proof),
                     move_of(g, a, b) >= 0 ? 0.0 : ws->c[L]);
        for (int64_t q = 0; q < len; ++q)
            if (rows[q] != g->row) sp_tape_push(tape, rows[q], vals[q]);
    }
    sp_tape_end(tape);
}

/* A kernel face's proof row loses its slice: the row goes when nothing else is left
 * of it and its sides hold 0, as they do unless they cross. */
static void remove_slice(SpWorkspace *ws, const Kernel *g)
{
    const int32_t i = g->row;
    if (sp_ws_row_len(ws, i) == g->slice && !(ws->row_lo[i] > 0.0) &&
        !(ws->row_hi[i] < 0.0))
    {
        sp_ws_remove_row(ws, i);
        return;
    }
    for (int32_t s = 0; s < g->dim && !ws->failed; ++s)
        if (g->proof[s] != 0.0) sp_ws_set_coef(ws, i, g->coords[s], 0.0);
}

/* The moved costs; each leaving column into its rows and the cost; the cone
 * without P; the columns removed. */
static SpStatus apply(SpWorkspace *ws, const Kernel *g)
{
    const Face f = face_of(g);
    for (int32_t x = 0; x < g->moves; ++x)
    {
        ws->c0 += g->move_c[x] * ws->row_lo[g->move_row[x]] / g->move_a[x];
        sp_ws_add_cost(ws, column_of(g, g->move_p[x], g->move_p[x]), -g->move_c[x]);
    }
    if (g->row >= 0) remove_slice(ws, g);
    SpIntVec rows = {0};
    SpDblVec vals = {0};
    Walk walk = {0, 0, 0};
    int32_t a, b;
    while (!ws->failed && walk_next(&f, &walk, &a, &b))
    {
        const int32_t L = column_of(g, a, b);
        const int64_t len = sp_ws_col_len(ws, L);
        const int64_t e = write_expression(g, a, b);
        if (len > 0)
        {
            /* the column changes as its rows lose it: its entries first */
            if (sp_int_reserve(&rows, len) != SP_OK ||
                sp_dbl_reserve(&vals, len) != SP_OK)
            {
                ws->failed = SP_NO_MEMORY;
                break;
            }
            memcpy(rows.data, sp_matrix_cols(&ws->AT, L),
                   (size_t) len * sizeof(int32_t));
            memcpy(vals.data, sp_matrix_vals(&ws->AT, L),
                   (size_t) len * sizeof(double));
            sp_ws_open_vector(ws, e, g->e_col, g->e_val, L);
            for (int64_t q = 0; q < len && !ws->failed; ++q)
                sp_ws_combine_next(ws, rows.data[q], vals.data[q]);
        }
        const double c = ws->c[L];
        for (int64_t x = 0; c != 0.0 && x < e; ++x)
            sp_ws_add_cost(ws, g->e_col[x], c * g->e_val[x]);
    }
    sp_int_free(&rows);
    sp_dbl_free(&vals);
    if (ws->failed) return SP_NO_MEMORY;
    int32_t *keep = malloc((size_t) g->n * sizeof(int32_t));
    if (!keep) return SP_NO_MEMORY;
    int32_t kept = 0;
    for (int32_t i = 0; i < g->n; ++i)
        if (g->place[i] < 0) keep[kept++] = i;
    if (kept >= 2)
        sp_ws_cone_restrict(ws, g->k, kept, keep);
    else
    {
        /* an order of one: the diagonal left is a box column x >= 0 */
        sp_ws_cone_restrict(ws, g->k, 0, NULL);
        sp_ws_set_bound(ws, column_of(g, keep[0], keep[0]), SP_LOWER, 0.0);
    }
    free(keep);
    walk = (Walk) {0, 0, 0};
    while (!ws->failed && walk_next(&f, &walk, &a, &b))
        sp_ws_remove_col(ws, column_of(g, a, b), SP_COL_SUBSTITUTED);
    return ws->failed ? SP_NO_MEMORY : SP_OK;
}

/* The snapshots of the rows that take λ L, the record, and the reduction. */
static SpStatus commit(SpWorkspace *ws, Kernel *g)
{
    for (int32_t x = 0; x < g->n_real; ++x)
        if ((g->real_snapshot[x] = sp_snapshot_row(ws, g->real_row[x])) < 0)
            return SP_NO_MEMORY;
    record(ws, g);
    return ws->tape->failed ? SP_NO_MEMORY : apply(ws, g);
}

SpStatus sp_restrict_kernel(SpWorkspace *ws, int32_t k, int32_t row, SpSide side,
                            int32_t pivot, int64_t fill_limit)
{
    if (ws->tape->failed) return SP_NO_MEMORY;
    Kernel g;
    SpStatus status = prepare_kernel(ws, k, row, side, pivot, fill_limit, &g);
    if (status == SP_OK) status = commit(ws, &g);
    release(&g);
    return status;
}

SpStatus sp_merge_indices(SpWorkspace *ws, int32_t k, int32_t tree, int32_t extra,
                          const int32_t *rows, bool input_rows)
{
    if (ws->tape->failed) return SP_NO_MEMORY;
    Kernel g;
    SpStatus status = prepare_merges(ws, k, tree, extra, rows, input_rows, &g);
    if (status == SP_OK) status = commit(ws, &g);
    release(&g);
    return status;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    int32_t k, n, dim, row, sequence, n_real, moves;
    SpKernelFace face; /* P, t and the proof terms */
    const int32_t *real_row, *real_snapshot, *move_row, *move_p, *coords;
    const double *real_factor, *move_a, *move_c, *proof;
    int64_t columns; /* the entry of the first leaving column */
} KernelRecord;

static KernelRecord decode(const SpRecord *r)
{
    KernelRecord d;
    SpKernelFace *f = &d.face;
    d.k = r->idx[0];
    d.n = r->idx[1];
    d.dim = (int32_t) ((int64_t) d.n * (d.n + 1) / 2);
    d.row = r->idx[2];
    d.sequence = r->idx[3];
    f->order = d.n;
    f->n_leaving = r->idx[4];
    f->n_terms = r->idx[5];
    d.n_real = r->idx[6];
    d.moves = r->idx[7];
    int64_t at = KERNEL_HEADER;
    f->leaving = r->idx + at;
    at += f->n_leaving;
    f->start = r->idx + at;
    at += f->n_leaving + 1;
    f->kept = r->idx + at;
    f->t = r->val + at;
    at += f->start[f->n_leaving];
    f->term_start = r->idx + at;
    f->w = r->val + at;
    at += f->n_terms + 1;
    f->couple = r->idx + at;
    at += f->n_terms;
    f->term_index = r->idx + at;
    f->term_u = r->val + at;
    at += f->term_start[f->n_terms];
    d.real_row = r->idx + at;
    d.real_factor = r->val + at;
    d.real_snapshot = r->idx + at + d.n_real;
    at += 2 * (int64_t) d.n_real;
    d.move_row = r->idx + at;
    d.move_a = r->val + at;
    d.move_p = r->idx + at + d.moves;
    d.move_c = r->val + at + d.moves;
    at += 2 * (int64_t) d.moves;
    d.coords = r->idx + at;
    d.proof = r->val + at;
    d.columns = at + d.dim;
    return d;
}

/* The face of a record and the scratch of its expressions: false when memory runs
 * out. */
typedef struct
{
    Face face;
    int32_t *place, *slot;
    double *m;
    uint8_t *scaled;
} Scratch;

static void scratch_free(Scratch *s)
{
    free(s->place);
    free(s->slot);
    free(s->m);
    free(s->scaled);
}

static bool scratch_open(const KernelRecord *d, Scratch *s)
{
    memset(s, 0, sizeof(*s));
    s->place = malloc(((size_t) d->n + 1) * sizeof(int32_t));
    if (!s->place) return false;
    for (int32_t i = 0; i < d->n; ++i) s->place[i] = -1;
    for (int32_t q = 0; q < d->face.n_leaving; ++q) s->place[d->face.leaving[q]] = q;
    const Face face = {d->n,          d->face.n_leaving, d->face.leaving,
                       d->face.start, d->face.kept,      d->face.t,
                       s->place};
    s->face = face;
    const size_t capacity = (size_t) expression_capacity(&s->face);
    s->slot = malloc(capacity * sizeof(int32_t));
    s->m = malloc(capacity * sizeof(double));
    s->scaled = malloc(capacity);
    return s->slot && s->m && s->scaled;
}

/* Slot (a, b) from the kept slots of x through its expression, the products by t
 * exact, the sums compensated and sqrt2 applied once: the many terms of a diagonal
 * would otherwise leave a rounding that grows with them. */
static double leaving_value(const KernelRecord *d, Scratch *s, int32_t a, int32_t b,
                            const double *x)
{
    const int64_t n = expression(&s->face, a, b, s->slot, s->m, s->scaled);
    SpAcc sum = sp_acc(0.0), scaled = sp_acc(0.0);
    for (int64_t e = 0; e < n; ++e)
        sp_acc_add(s->scaled[e] ? &scaled : &sum,
                   s->m[e] * x[d->coords[s->slot[e]]]);
    sp_acc_add(&sum, SP_SVEC_SQRT2 * (scaled.sum + scaled.compensation));
    return sum.sum + sum.compensation;
}

/* PRIMAL and RAY: each leaving slot from its expression. */
static void undo_primal(const SpRecord *record, SpRecoverState *s)
{
    const KernelRecord d = decode(record);
    Scratch e;
    if (!scratch_open(&d, &e))
    {
        scratch_free(&e);
        s->failed = true;
        return;
    }
    Walk walk = {0, 0, 0};
    int32_t a, b;
    while (walk_next(&e.face, &walk, &a, &b))
        s->x[d.coords[sp_geometry_psd_slot(a, b)]] =
            leaving_value(&d, &e, a, b, s->x);
    scratch_free(&e);
}

/* The proof rows of one entry by its column (the snapshots of merges' rows), for
 * the couplings: (column, place among the rows), sorted by column. */
typedef struct
{
    int32_t col, at;
} Single;

static int compare_singles(const void *x, const void *y)
{
    const Single *a = (const Single *) x, *b = (const Single *) y;
    if (a->col != b->col) return (a->col > b->col) - (a->col < b->col);
    return (a->at > b->at) - (a->at < b->at);
}

/* The place of the proof row of one entry on column j, or -1. */
static int32_t single_at(const Single *singles, int32_t count, int32_t j)
{
    int32_t lo = 0, hi = count;
    while (lo < hi)
    {
        const int32_t mid = lo + (hi - lo) / 2;
        if (singles[mid].col < j)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < count && singles[lo].col == j ? singles[lo].at : -1;
}

/* The slots of the coupling C_e = u_e e_i' + e_i u_e' of term e, i = couple[e]: slot
 * (i, j) for j in supp u_e, value sqrt2 u_j off the diagonal and 2 u_i on it. Calls
 * `visit` on each; false when one returns false. */
typedef bool (*SlotVisit)(void *context, int32_t slot, double value);

static bool coupling_slots(const KernelRecord *d, int32_t e, SlotVisit visit,
                           void *context)
{
    const SpKernelFace *f = &d->face;
    const int32_t i = f->couple[e];
    for (int32_t x = f->term_start[e]; x < f->term_start[e + 1]; ++x)
    {
        const int32_t j = f->term_index[x];
        const double v = j == i ? 2.0 * f->term_u[x] : SP_SVEC_SQRT2 * f->term_u[x];
        if (v != 0.0 && !visit(context, sp_geometry_psd_slot(i, j), v)) return false;
    }
    return true;
}

typedef struct
{
    const KernelRecord *d;
    const SpRecord *record;
    const Single *singles;
    int32_t count;
    SpRecoverState *s;
    double eta;
} Coupling;

/* Whether a proof row of one entry holds the slot: C_e is realized only so. */
static bool held(void *context, int32_t slot, double value)
{
    const Coupling *c = (const Coupling *) context;
    (void) value;
    return single_at(c->singles, c->count, c->d->coords[slot]) >= 0;
}

/* eta times the slot's value of C_e through the row that holds it alone. */
static bool realize(void *context, int32_t slot, double value)
{
    const Coupling *c = (const Coupling *) context;
    const int32_t x = single_at(c->singles, c->count, c->d->coords[slot]);
    const SpLine row = sp_record_line(c->record, c->d->real_snapshot[x]);
    const double dy = c->eta * value / row.val[0];
    c->s->y[c->d->real_row[x]] += dy;
    c->s->z[row.idx[0]] -= dy * row.val[0];
    return true;
}

/* Adds λ times each proof row's factor to its multiplier, its columns absorbing it
 * through its snapshot, as restrict_cone's repair does; then eta_e C_e of each
 * coupling, through the rows that hold its slots alone. */
static void add_to_proof(const SpRecord *record, const KernelRecord *d,
                         SpRecoverState *s, double lambda, const int32_t *couple,
                         const double *eta, const Single *singles, int32_t count)
{
    for (int32_t x = 0; lambda > 0.0 && x < d->n_real; ++x)
    {
        const double dy = lambda * d->real_factor[x];
        s->y[d->real_row[x]] += dy;
        const SpLine row = sp_record_line(record, d->real_snapshot[x]);
        for (int64_t q = 0; q < row.len; ++q) s->z[row.idx[q]] -= dy * row.val[q];
    }
    for (int32_t e = 0; couple && e < d->face.n_terms; ++e)
    {
        if (couple[e] < 0 || eta[e] == 0.0) continue;
        Coupling c = {d, record, singles, count, s, eta[e]};
        coupling_slots(d, e, realize, &c);
    }
}

/* The couplings a record can realize: each term's whose slots proof rows of one
 * entry hold, the rest -1 in `couple`; the rows of one entry into `singles`.
 * Returns whether any is left. */
static bool realizable(const SpRecord *record, const KernelRecord *d,
                       int32_t *couple, Single *singles, int32_t *count)
{
    *count = 0;
    for (int32_t x = 0; x < d->n_real; ++x)
    {
        const SpLine row = sp_record_line(record, d->real_snapshot[x]);
        if (row.len == 1) singles[(*count)++] = (Single) {row.idx[0], x};
    }
    qsort(singles, (size_t) *count, sizeof(Single), compare_singles);
    bool any = false;
    for (int32_t e = 0; e < d->face.n_terms; ++e)
    {
        couple[e] = d->face.couple[e];
        Coupling c = {d, record, singles, *count, NULL, 0.0};
        if (couple[e] >= 0 && !coupling_slots(d, e, held, &c)) couple[e] = -1;
        any |= couple[e] >= 0;
    }
    return any;
}

/* The repair: the least λ >= 0 with S + Σ eta_e C_e + λL ⪰ -eps I, S = -z on the
 * cone, the couplings' eta least squares on the coupling of the face's two blocks
 * (sp_geometry_kernel_repair), on the matrix indices whose diagonal no face of a
 * returned normal holds at zero (every index without face normals, and always P,
 * which no later face holds). */
static void repair(const SpRecord *record, const KernelRecord *d, const Face *f,
                   SpRecoverState *s)
{
    const int32_t n = d->n, terms = d->face.n_terms;
    int32_t *rows = malloc((size_t) n * sizeof(int32_t));
    double *S = malloc((size_t) d->dim * sizeof(double));
    int32_t *couple = malloc(((size_t) terms + 1) * sizeof(int32_t));
    double *eta = malloc(((size_t) terms + 1) * sizeof(double));
    Single *singles = malloc(((size_t) d->n_real + 1) * sizeof(Single));
    int32_t m = 0, count = 0;
    for (int32_t i = 0; rows && i < n; ++i)
    {
        const int32_t diagonal = d->coords[sp_geometry_psd_slot(i, i)];
        if (f->place[i] < 0 && s->zero_on_face && s->zero_on_face[diagonal])
            continue;
        rows[m++] = i;
    }
    for (int32_t q = 0; S && q < d->dim; ++q) S[q] = -s->z[d->coords[q]];
    SpKernelFace face = d->face;
    face.couple =
        couple && eta && singles && realizable(record, d, couple, singles, &count)
            ? couple
            : NULL;
    const SpConeShape shape = {SPRUCE_PSD, d->dim, n, 0.0};
    const SpGeometrySize size = sp_geometry_kernel_repair_work(&face, m);
    const SpGeometryWork work = {
        malloc((size_t) (size.ints + 1) * sizeof(int32_t)),
        malloc((size_t) (size.doubles + 1) * sizeof(double))};
    const double eps =
        (1.0 - sp_fixed.kernel_repair_margin) * s->tolerance / (d->sequence + 1.0);
    double lambda = 0.0;
    if (!rows || !S || !couple || !eta || !singles || !work.ints || !work.doubles ||
        !sp_geometry_kernel_repair(&shape, &face, m, rows, S, eps, &lambda,
                                   face.couple ? eta : NULL, work))
        s->failed = true;
    else
        add_to_proof(record, d, s, lambda, face.couple, eta, singles, count);
    free(rows);
    free(S);
    free(couple);
    free(eta);
    free(singles);
    free(work.ints);
    free(work.doubles);
}

/* DUAL (with the gradient) and FARKAS (without). */
static void multipliers(const SpRecord *record, SpRecoverState *s, bool gradient)
{
    const KernelRecord d = decode(record);
    Scratch e;
    if (!scratch_open(&d, &e))
    {
        scratch_free(&e);
        s->failed = true;
        return;
    }
    const double y_proof = d.row >= 0 ? s->y[d.row] : 0.0;
    int64_t at = d.columns;
    Walk walk = {0, 0, 0};
    int32_t a, b;
    while (walk_next(&e.face, &walk, &a, &b))
    {
        const int32_t rows = record->idx[at];
        double force = gradient ? record->val[at] : 0.0;
        for (int32_t q = 1; q <= rows; ++q)
            force += record->val[at + q] * s->y[record->idx[at + q]];
        at += 1 + rows;
        const double w = -force;
        s->z[d.coords[sp_geometry_psd_slot(a, b)]] = w;
        if (w == 0.0) continue;
        const int64_t n = expression(&e.face, a, b, e.slot, e.m, e.scaled);
        for (int64_t q = 0; q < n; ++q)
            s->z[d.coords[e.slot[q]]] -=
                (e.scaled[q] ? SP_SVEC_SQRT2 * e.m[q] : e.m[q]) * w;
    }
    for (int32_t q = 0; y_proof != 0.0 && q < d.dim; ++q)
        if (d.proof[q] != 0.0) s->z[d.coords[q]] -= y_proof * d.proof[q];
    repair(record, &d, &e.face, s);
    scratch_free(&e);
    for (int32_t x = 0; gradient && x < d.moves; ++x)
        s->y[d.move_row[x]] -= d.move_c[x] / d.move_a[x];
}

static void undo_dual(const SpRecord *record, SpRecoverState *s)
{
    multipliers(record, s, true);
}

static void undo_farkas(const SpRecord *record, SpRecoverState *s)
{
    multipliers(record, s, false);
}

/* Standard multipliers through a repair that may fail, with face normals too; no
 * face of the public form (SP_CAN_FACE_DUAL), so the presolver lists none. */
const SpRecordOps sp_restrict_kernel_ops = {
    "restrict_kernel", SP_CAN_PRIMAL | SP_CAN_RAY | SP_CAN_REPAIR,
    undo_primal,       undo_dual,
    undo_farkas,       undo_primal};
