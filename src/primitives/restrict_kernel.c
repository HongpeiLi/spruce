/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* restrict_kernel(k, row, side, pivot): reduces PSD cone k, direct, of order n, to
 * the face {X : Xu = 0} that a forcing row exposes, a PSD cone of order n - 1.
 *
 * Proof. Side `side` of row `row` of A is exactly 0, its box columns sit at bounds
 * exactly 0 toward it (sp_forcing_box), and its slice on k, negated for a lower
 * side, is σ = d uu' with d > 0 and |u_j| equal on S = supp u, |S| >= 2
 * (sp_geometry_kernel). Each other slice is supported toward the side
 * (sp_geometry_dual) or is such a σ of its own cone. Every term of the row is then
 * at least 0 toward the side, which is 0: <σ, X> = d u'Xu = 0, and X ⪰ 0 gives
 * Xu = 0.
 *
 * Forward. With p the pivot, an index of S, and t = u / u_p (±1 on S, 0 off it), Xu
 * = 0 reads X_ip = -Σ_{j in S \ p} t_j X_ij for i != p, and X_pp = Σ_{a, b in S \ p}
 * t_a t_b X_ab. In svec, the n slots of row and column p are linear in the others:
 *   slot(i, p) = -sqrt2 t_i slot(i, i) - Σ_{j in S \ {p, i}} t_j slot(i, j),
 *   slot(p, p) = Σ_{a in S \ p} slot(a, a) + sqrt2 Σ_{a < b in S \ p} t_a t_b
 * slot(a, b), that is X = V Y V', Y the principal submatrix without p and V the
 * identity off row p, -t' on it; X ⪰ 0 with Xu = 0 holds exactly when Y ⪰ 0. Those n
 * columns leave: each row that holds one takes its expression (sp_ws_open_vector),
 * and so does the cost; the proof row loses its slice on k, which the expressions
 * make zero (V'σV = 0), and goes when nothing else is left of it; the cone keeps
 * every index but p (an order of one leaves a box column x >= 0). First, when a live
 * equality row r holds slot (p, p) alone, its cost moves into the constant through
 * r, c0 += c_pp b_r / a_r, so that it does not spread over the pairs of S \ p.
 *
 * Refused, with nothing changed: an affine cone or another type; a slice not of
 * that pattern; a pivot that is no diagonal of S; a leaving column with a finite
 * bound, or with an entry in Q, R or G, where the expressions would have to be
 * written too; and fill: the change of nnz(A) + nnz(c), the proof row's slice
 * removed and cancellations not counted, above `fill_limit`.
 *
 * Inverses. PRIMAL and RAY: each leaving slot from its expression. DUAL (FARKAS the
 * same without the gradient), with y at this stage: each leaving column takes its
 * stationarity without the proof row, w_L = -(c_L + Σ_{r != proof} a_rL y_r); the
 * kept columns give back what the expressions moved into their rows and cost, z_K -=
 * E'w_L, E the expressions; then the proof row's slice its term, z -= y_proof σ.
 * The cone's multiplier S = -z then has V'SV equal to the reduced cone's, in K* of
 * order n - 1: S lies in the dual of the face, not always in K*. The repair adds the
 * least λ >= 0 with S + λσ ⪰ -eps I (sp_geometry_kernel_repair) to y_proof, the
 * row's other columns absorbing -λ a through its snapshot, as restrict_cone repairs
 * a face; the side and bounds of the proof are exactly 0, so λ changes neither
 * objective nor complementarity. Such a λ is finite only for eps > 0 in general, and
 * grows like 1 / eps. eps is the request's tolerance divided by j + 1, j the kernel
 * records before this one on the tape, less kernel_repair_margin of it, which the
 * rounding of the factorization may take: spruce_evaluate divides the distance to K*
 * by 1 + the multipliers' norm, at least 1, so that a least eigenvalue of -tolerance
 * is within the tolerance at every scale; and a repair leaves its multiplier at
 * -eps, which the repairs of the records before it, replayed after it, must hold
 * strictly inside their own eps. Last, y_r of the row that moved c_pp gives it back,
 * y_r -= c_pp / a_r. The face is no coordinate face, so it has no normal of the
 * public form: the record repairs with face normals too, on the matrix indices that
 * the faces of those normals leave (SpRecoverState.zero_on_face), and the presolver
 * does not list it. */

#include "coordinates.h"
#include "options/options.h"

#include <stdlib.h>
#include <string.h>

#define KERNEL_HEADER 8

/* The support of u and the pivot: S increasing, t = u / u_p on it, p = index[at]. */
typedef struct
{
    int32_t m, p, at;
    const int32_t *index;
    const double *t;
} Support;

/* The expression of slot (i, p) over the kept slots, into slot and val: m - 1
 * entries for i != p, m (m - 1) / 2 for i = p. Returns their number. */
static int64_t expression(const Support *u, int32_t i, int32_t *slot, double *val)
{
    int64_t n = 0;
    if (i != u->p)
    {
        for (int32_t a = 0; a < u->m; ++a)
        {
            const int32_t j = u->index[a];
            if (j == u->p) continue;
            slot[n] = sp_geometry_psd_slot(i, j);
            val[n++] = j == i ? -SP_SVEC_SQRT2 * u->t[a] : -u->t[a];
        }
        return n;
    }
    for (int32_t a = 0; a < u->m; ++a)
    {
        if (a == u->at) continue;
        for (int32_t b = 0; b <= a; ++b)
        {
            if (b == u->at) continue;
            slot[n] = sp_geometry_psd_slot(u->index[a], u->index[b]);
            val[n++] = a == b ? 1.0 : SP_SVEC_SQRT2 * u->t[a] * u->t[b];
        }
    }
    return n;
}

/* The most entries an expression has. */
static int64_t expression_capacity(int32_t m)
{
    const int64_t pairs = (int64_t) m * (m - 1) / 2;
    return pairs > m ? pairs : m;
}

/* ---- Forward ------------------------------------------------------------ */

typedef struct
{
    int32_t k, row, n, dim;
    SpSide side;
    double d;
    Support u;
    int32_t *index; /* S, then scratch: capacity n */
    double *t;      /* t on S */
    int32_t *map;   /* per index: its place in S, or -1 */
    int32_t *coords;
    double *proof; /* per slot: the proof row's coefficient, 0 off its slice */
    int32_t slice; /* the entries of that slice */
    int32_t move;  /* the row that holds slot (p, p) alone and takes c_pp; -1 */
    double move_a, move_c;
    int32_t *e_slot, *e_col; /* an expression */
    double *e_val;
} Kernel;

static void release(Kernel *g)
{
    free(g->index);
    free(g->t);
    free(g->map);
    free(g->coords);
    free(g->proof);
    free(g->e_slot);
    free(g->e_col);
    free(g->e_val);
}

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

/* The proof: row `row` forcing toward `side`, its slice on k the pattern, its other
 * slices supported; S, t and d, and the slice by slot. */
static SpStatus proof_of(const SpWorkspace *ws, Kernel *g)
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
        found = sp_geometry_kernel(&shape, slice, sign, g->index, g->t, &g->u.m,
                                   &g->d, g->map);
        if (!found) status = SP_REJECTED;
        for (int32_t e = 0; found && e < slice.n; ++e)
            g->proof[slice.slot[e]] = slice.val[e];
        g->slice = slice.n;
    }
    sp_row_slices_free(&slices);
    return status == SP_OK && !found ? SP_REJECTED : status;
}

/* Whether column j may leave through its expression: infinite bounds, no entry in
 * Q, R or G. */
static bool may_leave(const SpWorkspace *ws, int32_t j)
{
    return !sp_finite(ws->col_lo[j]) && !sp_finite(ws->col_hi[j]) &&
           !(ws->col_tag[j] & (SP_COL_IN_Q | SP_COL_IN_R | SP_COL_IN_G));
}

/* The change of nnz(A) + nnz(c) the reduction makes, cancellations not counted:
 * each row that holds leaving columns gains the slots of their expressions it does
 * not hold and loses them; the cost the same; the proof row loses its slice. `mark`
 * (dim bytes, zero) and the workspace's scatter, over the rows, are left as they
 * were. */
static int64_t fill(SpWorkspace *ws, Kernel *g, uint8_t *mark)
{
    const SpCones *cones = &ws->cones;
    int64_t change = -g->slice;
    SpIntVec rows = {0}, marked = {0};
    for (int32_t i = 0; i < g->n && change != INT64_MAX; ++i)
    {
        const int32_t L = g->coords[sp_geometry_psd_slot(i, g->u.p)];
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
                const int32_t slot = cones->col_slot[cols[e]];
                int32_t a, b;
                sp_geometry_psd_pair(slot, &a, &b);
                if (a != g->u.p && b != g->u.p) continue;
                --change;
                const int64_t n =
                    expression(&g->u, a == g->u.p ? b : a, g->e_slot, g->e_val);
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
    /* the cost: slot (p, p) costs nothing once moved */
    for (int32_t i = 0; i < g->n && change != INT64_MAX; ++i)
    {
        const int32_t L = g->coords[sp_geometry_psd_slot(i, g->u.p)];
        if (ws->c[L] == 0.0 || (i == g->u.p && g->move >= 0)) continue;
        --change;
        const int64_t n = expression(&g->u, i, g->e_slot, g->e_val);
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

/* The preconditions, on the stored data; the reduction's data into g. */
static SpStatus prepare(SpWorkspace *ws, int32_t k, int32_t row, SpSide side,
                        int32_t pivot, int64_t fill_limit, Kernel *g)
{
    memset(g, 0, sizeof(*g));
    if (k < 0 || k >= ws->cones.count) return SP_REJECTED;
    const SpConeInfo *cone = &ws->cones.cone[k];
    if (!cone->live || cone->affine || cone->type != SPRUCE_PSD || cone->order < 2)
        return SP_REJECTED;
    g->k = k;
    g->row = row;
    g->side = side;
    g->n = cone->order;
    g->dim = cone->dim;
    g->move = -1;
    const size_t n = (size_t) g->n + 1, dim = (size_t) g->dim;
    g->index = malloc(n * sizeof(int32_t));
    g->t = malloc(n * sizeof(double));
    g->map = malloc(n * sizeof(int32_t));
    g->coords = malloc(dim * sizeof(int32_t));
    g->proof = calloc(dim, sizeof(double));
    if (!g->index || !g->t || !g->map || !g->coords || !g->proof)
        return SP_NO_MEMORY;
    memcpy(g->coords, sp_cone_coords(&ws->cones, k), dim * sizeof(int32_t));
    SpStatus status = proof_of(ws, g);
    if (status != SP_OK) return status;
    /* the pivot: a diagonal of S; t = u / u_p */
    if (pivot < 0 || pivot >= ws->n || sp_cone_of_col(&ws->cones, pivot) != k)
        return SP_REJECTED;
    int32_t p, q;
    sp_geometry_psd_pair(ws->cones.col_slot[pivot], &p, &q);
    if (p != q || g->map[p] < 0) return SP_REJECTED;
    g->u = (Support) {g->u.m, p, g->map[p], g->index, g->t};
    const double up = g->t[g->u.at];
    for (int32_t a = 0; a < g->u.m; ++a) g->t[a] *= up;
    for (int32_t i = 0; i < g->n; ++i)
        if (!may_leave(ws, g->coords[sp_geometry_psd_slot(i, p)]))
            return SP_REJECTED;
    const int32_t pp = g->coords[sp_geometry_psd_slot(p, p)];
    if (ws->c[pp] != 0.0 && (g->move = sp_fixing_singleton(ws, pp, row)) >= 0)
    {
        g->move_a = sp_matrix_vals(&ws->A, g->move)[0];
        g->move_c = ws->c[pp];
    }
    const int64_t capacity = expression_capacity(g->u.m);
    g->e_slot = malloc((size_t) capacity * sizeof(int32_t));
    g->e_col = malloc((size_t) capacity * sizeof(int32_t));
    g->e_val = malloc((size_t) capacity * sizeof(double));
    uint8_t *mark = calloc(dim, 1);
    if (!g->e_slot || !g->e_col || !g->e_val || !mark)
        status = SP_NO_MEMORY;
    else
    {
        const int64_t change = fill(ws, g, mark);
        status = change == INT64_MAX   ? SP_NO_MEMORY
                 : change > fill_limit ? SP_REJECTED
                                       : SP_OK;
    }
    free(mark);
    return status;
}

/* The record:
 *
 *   (k, d) (n, sign) (p, 0) (row, side) (snapshot, 0) (m, 0) (move, a_r) (j, c_pp)
 *   (S_a, t_a)...           S and t, m entries
 *   (x, a)...               the cone's columns in slot order, each with its
 *                           coefficient in the proof row (0 off its slice)
 *   per index i in order, the column of slot (i, p) as it leaves:
 *   (rows, c) (r, a_r)...   its cost (0 for c_pp moved) and its entries but the
 *                           proof row's
 *
 * move = -1 when no cost moved; j the kernel records on the tape before it. */
static void record(SpWorkspace *ws, const Kernel *g, int32_t snapshot)
{
    SpTape *tape = ws->tape;
    int32_t before = 0; /* the kernel records on the tape before this one */
    for (int64_t r = 0; r < tape->count; ++r)
        before += tape->kind[r] == SP_REC_RESTRICT_KERNEL;
    sp_tape_begin(tape, SP_REC_RESTRICT_KERNEL);
    sp_tape_push(tape, g->k, g->d);
    sp_tape_push(tape, g->n, g->side == SP_UPPER ? 1.0 : -1.0);
    sp_tape_push(tape, g->u.p, 0.0);
    sp_tape_push(tape, g->row, (double) g->side);
    sp_tape_push(tape, snapshot, 0.0);
    sp_tape_push(tape, g->u.m, 0.0);
    sp_tape_push(tape, g->move, g->move_a);
    sp_tape_push(tape, before, g->move_c);
    for (int32_t a = 0; a < g->u.m; ++a) sp_tape_push(tape, g->index[a], g->t[a]);
    for (int32_t s = 0; s < g->dim; ++s)
        sp_tape_push(tape, g->coords[s], g->proof[s]);
    for (int32_t i = 0; i < g->n; ++i)
    {
        const int32_t L = g->coords[sp_geometry_psd_slot(i, g->u.p)];
        const int32_t *rows = sp_matrix_cols(&ws->AT, L);
        const double *vals = sp_matrix_vals(&ws->AT, L);
        const int64_t len = sp_ws_col_len(ws, L);
        const bool proof = g->proof[sp_geometry_psd_slot(i, g->u.p)] != 0.0;
        sp_tape_push(tape, (int32_t) (len - proof),
                     i == g->u.p && g->move >= 0 ? 0.0 : ws->c[L]);
        for (int64_t q = 0; q < len; ++q)
            if (rows[q] != g->row) sp_tape_push(tape, rows[q], vals[q]);
    }
    sp_tape_end(tape);
}

/* The proof row loses its slice: the row goes when nothing else is left of it and
 * its sides hold 0, as they do unless they cross. */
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

/* Each leaving column into its rows and the cost, the cone without p, and the
 * columns removed. */
static SpStatus apply(SpWorkspace *ws, const Kernel *g)
{
    const int32_t p = g->u.p, n = g->n;
    const int32_t pp = g->coords[sp_geometry_psd_slot(p, p)];
    if (g->move >= 0)
    {
        ws->c0 += g->move_c * ws->row_lo[g->move] / g->move_a;
        sp_ws_add_cost(ws, pp, -g->move_c);
    }
    remove_slice(ws, g);
    SpIntVec rows = {0};
    SpDblVec vals = {0};
    for (int32_t i = 0; i < n && !ws->failed; ++i)
    {
        const int32_t L = g->coords[sp_geometry_psd_slot(i, p)];
        const int64_t len = sp_ws_col_len(ws, L);
        const int64_t e = expression(&g->u, i, g->e_slot, g->e_val);
        for (int64_t x = 0; x < e; ++x) g->e_col[x] = g->coords[g->e_slot[x]];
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
    int32_t *keep = malloc((size_t) n * sizeof(int32_t));
    if (!keep) return SP_NO_MEMORY;
    int32_t kept = 0;
    for (int32_t i = 0; i < n; ++i)
        if (i != p) keep[kept++] = i;
    if (kept >= 2)
        sp_ws_cone_restrict(ws, g->k, kept, keep);
    else
    {
        /* an order of one: the diagonal left is a box column x >= 0 */
        sp_ws_cone_restrict(ws, g->k, 0, NULL);
        sp_ws_set_bound(ws, g->coords[sp_geometry_psd_slot(keep[0], keep[0])],
                        SP_LOWER, 0.0);
    }
    free(keep);
    for (int32_t i = 0; i < n && !ws->failed; ++i)
        sp_ws_remove_col(ws, g->coords[sp_geometry_psd_slot(i, p)],
                         SP_COL_SUBSTITUTED);
    return ws->failed ? SP_NO_MEMORY : SP_OK;
}

SpStatus sp_restrict_kernel(SpWorkspace *ws, int32_t k, int32_t row, SpSide side,
                            int32_t pivot, int64_t fill_limit)
{
    if (ws->tape->failed) return SP_NO_MEMORY;
    Kernel g;
    SpStatus status = prepare(ws, k, row, side, pivot, fill_limit, &g);
    if (status == SP_OK)
    {
        const int32_t snapshot = sp_snapshot_row(ws, row);
        if (snapshot >= 0) record(ws, &g, snapshot);
        status = snapshot < 0 || ws->tape->failed ? SP_NO_MEMORY : apply(ws, &g);
    }
    release(&g);
    return status;
}

/* ---- Inverse ------------------------------------------------------------ */

typedef struct
{
    int32_t k, n, dim, row, snapshot, move, sequence;
    SpSide side;
    double d, move_a, move_c;
    Support u;
    const int32_t *coords;
    const double *proof;
    int64_t columns; /* the entry of the first leaving column */
} KernelRecord;

static KernelRecord decode(const SpRecord *r)
{
    KernelRecord d;
    d.k = r->idx[0];
    d.d = r->val[0];
    d.n = r->idx[1];
    d.dim = (int32_t) ((int64_t) d.n * (d.n + 1) / 2);
    d.u.p = r->idx[2];
    d.row = r->idx[3];
    d.side = (SpSide) r->val[3];
    d.snapshot = r->idx[4];
    d.u.m = r->idx[5];
    d.move = r->idx[6];
    d.move_a = r->val[6];
    d.sequence = r->idx[7];
    d.move_c = r->val[7];
    d.u.index = r->idx + KERNEL_HEADER;
    d.u.t = r->val + KERNEL_HEADER;
    d.u.at = 0;
    while (d.u.index[d.u.at] != d.u.p) ++d.u.at;
    d.coords = r->idx + KERNEL_HEADER + d.u.m;
    d.proof = r->val + KERNEL_HEADER + d.u.m;
    d.columns = KERNEL_HEADER + d.u.m + d.dim;
    return d;
}

/* Scratch for the expressions of a record; false when memory runs out. */
static bool expression_scratch(const KernelRecord *d, int32_t **slot, double **val)
{
    const int64_t capacity = expression_capacity(d->u.m);
    *slot = malloc((size_t) capacity * sizeof(int32_t));
    *val = malloc((size_t) capacity * sizeof(double));
    return *slot && *val;
}

/* Slot (i, p) from the kept slots of x through its expression, the products by t
 * exact, the sums compensated and sqrt2 applied once: the m (m - 1) / 2 terms of
 * (p, p) would otherwise leave a rounding that grows with them. */
static double leaving_value(const KernelRecord *d, int32_t i, const double *x)
{
    const Support *u = &d->u;
    SpAcc sum = sp_acc(0.0), pairs = sp_acc(0.0);
    double scaled = 0.0; /* the sum the factor sqrt2 multiplies */
    for (int32_t a = 0; a < u->m; ++a)
    {
        if (a == u->at) continue;
        const int32_t j = u->index[a];
        if (i != u->p)
        {
            /* -sqrt2 t_i slot(i, i) - Σ t_j slot(i, j) */
            const double v = x[d->coords[sp_geometry_psd_slot(i, j)]];
            if (j == i)
                scaled = -u->t[a] * v;
            else
                sp_acc_add(&sum, -u->t[a] * v);
            continue;
        }
        /* Σ slot(a, a) + sqrt2 Σ_{b < a} t_a t_b slot(a, b) */
        sp_acc_add(&sum, x[d->coords[sp_geometry_psd_slot(j, j)]]);
        for (int32_t b = 0; b < a; ++b)
            if (b != u->at)
                sp_acc_add(&pairs,
                           u->t[a] * u->t[b] *
                               x[d->coords[sp_geometry_psd_slot(j, u->index[b])]]);
    }
    if (i == u->p) scaled = pairs.sum + pairs.compensation;
    sp_acc_add(&sum, SP_SVEC_SQRT2 * scaled);
    return sum.sum + sum.compensation;
}

/* PRIMAL and RAY: each leaving slot from its expression. */
static void undo_primal(const SpRecord *record, SpRecoverState *s)
{
    const KernelRecord d = decode(record);
    for (int32_t i = 0; i < d.n; ++i)
        s->x[d.coords[sp_geometry_psd_slot(i, d.u.p)]] = leaving_value(&d, i, s->x);
}

/* Adds λ to the multiplier of the proof row, its columns absorbing -λ a_il through
 * its snapshot, as restrict_cone's repair does. */
static void add_to_proof(const SpRecord *record, const KernelRecord *d,
                         SpRecoverState *s, double lambda)
{
    const double dy = d->side == SP_UPPER ? lambda : -lambda;
    s->y[d->row] += dy;
    const SpLine row = sp_record_line(record, d->snapshot);
    for (int64_t q = 0; q < row.len; ++q) s->z[row.idx[q]] -= dy * row.val[q];
}

/* The repair: the least λ >= 0 with S + λσ ⪰ -eps I, S = -z on the cone, on the
 * matrix indices whose diagonal no face of a returned normal holds at zero (every
 * index without face normals, and always p, which no later face holds). */
static void repair(const SpRecord *record, const KernelRecord *d, SpRecoverState *s)
{
    const int32_t n = d->n;
    int32_t *rows = malloc((size_t) n * sizeof(int32_t));
    double *u = malloc((size_t) n * sizeof(double));
    double *S = malloc((size_t) d->dim * sizeof(double));
    double *work =
        malloc((size_t) sp_geometry_kernel_repair_work(n) * sizeof(double));
    int32_t m = 0, pivot = 0;
    for (int32_t i = 0, a = 0; rows && u && i < n; ++i)
    {
        const bool on_s = a < d->u.m && d->u.index[a] == i;
        const double t = on_s ? d->u.t[a] : 0.0;
        a += on_s;
        const int32_t diagonal = d->coords[sp_geometry_psd_slot(i, i)];
        if (i != d->u.p && s->zero_on_face && s->zero_on_face[diagonal]) continue;
        if (i == d->u.p) pivot = m;
        rows[m] = i;
        u[m++] = t;
    }
    for (int32_t q = 0; S && q < d->dim; ++q) S[q] = -s->z[d->coords[q]];
    const SpConeShape shape = {SPRUCE_PSD, d->dim, n, 0.0};
    const double eps =
        (1.0 - sp_fixed.kernel_repair_margin) * s->tolerance / (d->sequence + 1.0);
    double lambda = 0.0;
    if (!rows || !u || !S || !work ||
        !sp_geometry_kernel_repair(&shape, m, rows, u, pivot, d->d, S, eps, &lambda,
                                   work))
        s->failed = true;
    else if (lambda > 0.0)
        add_to_proof(record, d, s, lambda);
    free(rows);
    free(u);
    free(S);
    free(work);
}

/* DUAL (with the gradient) and FARKAS (without). */
static void multipliers(const SpRecord *record, SpRecoverState *s, bool gradient)
{
    const KernelRecord d = decode(record);
    int32_t *slot;
    double *val;
    if (!expression_scratch(&d, &slot, &val))
    {
        free(slot);
        free(val);
        s->failed = true;
        return;
    }
    const double y_proof = s->y[d.row];
    int64_t at = d.columns;
    for (int32_t i = 0; i < d.n; ++i)
    {
        const int32_t rows = record->idx[at];
        double force = gradient ? record->val[at] : 0.0;
        for (int32_t q = 1; q <= rows; ++q)
            force += record->val[at + q] * s->y[record->idx[at + q]];
        at += 1 + rows;
        const double w = -force;
        s->z[d.coords[sp_geometry_psd_slot(i, d.u.p)]] = w;
        if (w == 0.0) continue;
        const int64_t e = expression(&d.u, i, slot, val);
        for (int64_t q = 0; q < e; ++q) s->z[d.coords[slot[q]]] -= val[q] * w;
    }
    free(slot);
    free(val);
    for (int32_t q = 0; y_proof != 0.0 && q < d.dim; ++q)
        if (d.proof[q] != 0.0) s->z[d.coords[q]] -= y_proof * d.proof[q];
    repair(record, &d, s);
    if (gradient && d.move >= 0) s->y[d.move] -= d.move_c / d.move_a;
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
