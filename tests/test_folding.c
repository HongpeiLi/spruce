/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Folding: the arithmetic modulo a prime; the partition, against a plain refinement
 * written here, and on pools of every size; the primitive on planted linear,
 * quadratic and conic problems, its reduced problem and its inverse measured by
 * spruce_evaluate, and what it refuses; certificates and rays; quadratic terms that
 * averaging could raise, which nothing folds; the faces of folded cones; and the
 * rule through the presolver, before the other rules and after them. */

#include "core/equitable.h"
#include "core/modular.h"
#include "planted_fold.h"
#include "primitives/primitives.h"
#include "recover/recover.h"
#include "support.h"

/* ---- Arithmetic --------------------------------------------------------- */

static int modular(void)
{
    uint64_t state = 0x510e527fade682d1ull;
    for (int k = 0; k < 20000; ++k)
    {
        const uint64_t a = sp_mod_name(1, (uint32_t) below(&state, 1 << 30));
        const uint64_t b = sp_mod_name(2, (uint32_t) below(&state, 1 << 30));
        const uint64_t c = sp_mod_name(3, (uint32_t) k);
        CHECK(a < SP_MOD_PRIME && sp_mod_mul(a, b) == sp_mod_mul_halves(a, b));
        CHECK(sp_mod_mul(a, b) == sp_mod_mul(b, a));
        CHECK(sp_mod_mul(a, sp_mod_add(b, c)) ==
              sp_mod_add(sp_mod_mul(a, b), sp_mod_mul(a, c)));
        CHECK(sp_mod_add(sp_mod_sub(a, b), b) == a);
    }
    const uint64_t top = SP_MOD_PRIME - 1;
    CHECK(sp_mod_mul(top, top) == 1 && sp_mod_mul_halves(top, top) == 1);
    /* values of doubles: exact sums, whatever their order or scale */
    CHECK(sp_mod_double(0.0) == 0 && sp_mod_double(-0.0) == 0);
    CHECK(sp_mod_double(1.0) == 1 && sp_mod_double(6.0) == 6);
    CHECK(sp_mod_add(sp_mod_double(-3.5), sp_mod_double(3.5)) == 0);
    CHECK(sp_mod_add(sp_mod_double(0.1), sp_mod_double(0.2)) != sp_mod_double(0.3));
    for (int k = 0; k < 20000; ++k)
    {
        /* a = b + c without rounding */
        const double unit = ldexp(1.0, (int) below(&state, 1900) - 1000);
        const double b = (double) (below(&state, 1 << 30) - (1 << 29)) * unit;
        const double c = (double) (below(&state, 1 << 30) - (1 << 29)) * unit;
        CHECK(sp_mod_double(b + c) ==
              sp_mod_add(sp_mod_double(b), sp_mod_double(c)));
        CHECK(sp_mod_mul(sp_mod_double(b), sp_mod_double(4.0)) ==
              sp_mod_double(4.0 * b));
    }
    /* whole numbers, up to where they stop being their own values, and beyond */
    for (int e = 0; e < 70; ++e)
        for (int k = 0; k < 64; ++k)
        {
            const double x = ldexp((double) (1 + below(&state, 1 << 30)), e - 20);
            CHECK(sp_mod_double(x) == sp_mod_dyadic(x) &&
                  sp_mod_double(-x) == sp_mod_dyadic(-x));
            CHECK(sp_mod_add(sp_mod_double(x), sp_mod_double(-x)) == 0);
        }
    CHECK(sp_mod_mul(sp_mod_double(5e-324), sp_mod_double(ldexp(1.0, 1000))) ==
          sp_mod_double(ldexp(1.0, -74)));
    return 0;
}

/* ---- A workspace of a planted problem ----------------------------------- */

typedef struct
{
    SpModel model;
    SpTape tape;
    SpWorkspace *ws;
} Work;

static int open_work(Work *w, const SpruceProblem *p, SpPool *pool)
{
    const SpNumerics nm = sp_numerics_default();
    memset(w, 0, sizeof(*w));
    CHECK(sp_model_copy(&w->model, p) == SP_OK);
    CHECK(sp_ws_create_on(&w->ws, &w->model, &nm, &w->tape, pool) == SP_OK);
    return 0;
}

static void close_work(Work *w)
{
    sp_ws_destroy(w->ws);
    sp_tape_free(&w->tape);
    sp_model_free(&w->model);
}

/* ---- The partition ------------------------------------------------------ */

/* The classes of a refinement by comparison of every pair of lines. */
typedef struct
{
    int32_t row[F_MAX], col[F_MAX], cone[F_CONES];
} Classes;

static bool in_cone(const Planted *t, int32_t j)
{
    for (int32_t k = 0; k < t->n_cones; ++k)
        for (int32_t s = 0; s < t->cones[k].dim; ++s)
            if (t->index[k][s] == j) return true;
    return false;
}

static bool dominated(const Planted *t, int32_t j)
{
    double others = 0.0;
    for (int32_t k = 0; k < t->n; ++k) others += k == j ? 0.0 : fabs(t->Q[j][k]);
    return t->Q[j][j] >= others;
}

static bool rows_agree(const Planted *t, const Classes *c, int32_t a, int32_t b)
{
    if (c->row[a] != c->row[b] || t->row_lo[a] != t->row_lo[b] ||
        t->row_hi[a] != t->row_hi[b])
        return false;
    double sum[F_MAX] = {0};
    for (int32_t j = 0; j < t->n; ++j) sum[c->col[j]] += t->A[a][j] - t->A[b][j];
    for (int32_t k = 0; k < t->n; ++k)
        if (sum[k] != 0.0) return false;
    return true;
}

static bool cols_agree(const Planted *t, const Classes *c, int32_t a, int32_t b)
{
    if (c->col[a] != c->col[b] || t->col_lo[a] != t->col_lo[b] ||
        t->col_hi[a] != t->col_hi[b] || t->c[a] != t->c[b] || !dominated(t, a) ||
        !dominated(t, b))
        return false;
    for (int32_t r = 0; r < t->factor; ++r)
        if (t->R[r][a] != t->R[r][b]) return false;
    for (int32_t r = 0; r < t->affine; ++r)
        if (t->G[r][a] != t->G[r][b]) return false;
    double sum[F_MAX] = {0};
    for (int32_t i = 0; i < t->m; ++i) sum[c->row[i]] += t->A[i][a] - t->A[i][b];
    for (int32_t k = 0; k < t->m; ++k)
        if (sum[k] != 0.0) return false;
    memset(sum, 0, sizeof(sum));
    for (int32_t j = 0; j < t->n; ++j) sum[c->col[j]] += t->Q[a][j] - t->Q[b][j];
    for (int32_t k = 0; k < t->n; ++k)
        if (sum[k] != 0.0) return false;
    /* coordinates: the same slot of cones of a class */
    int32_t cone[2] = {-1, -1}, slot[2] = {-1, -1};
    for (int32_t k = 0; k < t->n_cones; ++k)
        for (int32_t s = 0; s < t->cones[k].dim; ++s)
            for (int v = 0; v < 2; ++v)
                if (t->index[k][s] == (v ? b : a)) cone[v] = k, slot[v] = s;
    return slot[0] == slot[1] &&
           (cone[0] < 0 || c->cone[cone[0]] == c->cone[cone[1]]);
}

static bool cones_agree(const Planted *t, const Classes *c, int32_t a, int32_t b)
{
    const SpruceCone *x = &t->cones[a], *y = &t->cones[b];
    if (c->cone[a] != c->cone[b] || x->type != y->type || x->dim != y->dim ||
        x->alpha != y->alpha)
        return false;
    for (int32_t s = 0; s < x->dim; ++s)
        if (c->col[t->index[a][s]] != c->col[t->index[b][s]]) return false;
    return true;
}

/* Each line takes the class of the first line it agrees with, numbered by it. */
static bool
refine_lines(const Planted *t, const Classes *old, int32_t *now, int32_t count,
             bool (*agree)(const Planted *, const Classes *, int32_t, int32_t),
             const int32_t *before)
{
    bool changed = false;
    for (int32_t v = 0; v < count; ++v)
    {
        int32_t u = 0;
        while (u < v && !(now[u] == u && agree(t, old, u, v))) ++u;
        now[v] = u;
        changed |= u != before[v];
    }
    return changed;
}

static void plain_partition(const Planted *t, Classes *c)
{
    Classes next;
    memset(c, 0, sizeof(*c));
    for (bool changed = true; changed; *c = next)
    {
        changed = refine_lines(t, c, next.row, t->m, rows_agree, c->row);
        changed |= refine_lines(t, c, next.col, t->n, cols_agree, c->col);
        changed |= refine_lines(t, c, next.cone, t->n_cones, cones_agree, c->cone);
    }
}

/* Whether the classes list the lines of `cls` that share theirs with another, and
 * that `skip` does not leave out: each class in order, the classes too. */
static bool same_classes(const SpClasses *classes, const int32_t *cls, int32_t count,
                         const Planted *skip)
{
    int32_t k = 0;
    for (int32_t v = 0; v < count; ++v)
    {
        if (cls[v] != v || (skip && in_cone(skip, v))) continue;
        int32_t size = 0;
        for (int32_t u = v; u < count; ++u)
        {
            if (cls[u] != v) continue;
            if (k < classes->count &&
                classes->start[k] + size < classes->start[k + 1] &&
                classes->member[classes->start[k] + size] == u)
                ++size;
            else if (u > v || size > 0)
                return false;
        }
        if (size < 2) continue;
        if (classes->start[k + 1] - classes->start[k] != size) return false;
        ++k;
    }
    return k == classes->count;
}

/* The partition of planted problems is the plain one's, with and without a pool,
 * from every column or from a list. */
static int partitions(void)
{
    static Planted t;
    int64_t coarser = 0, folded = 0;
    for (uint64_t seed = 0; seed < 1600; ++seed)
    {
        int32_t rows, cols;
        plant(&t, seed, (int) (seed % 16), &rows, &cols);
        if (seed % 7 == 3) t.c[seed % (uint64_t) t.n] += 0.5; /* one stands out */
        if (seed % 11 == 5) t.Q[0][0] -= 0.25; /* not dominated, if it is in Q */
        planted_view(&t);
        Classes plain;
        plain_partition(&t, &plain);
        SpPool *pool;
        CHECK(open_config(&pool, (int) (seed % CONFIGS)) == SP_OK);
        Work w;
        CHECK(open_work(&w, &t.p, pool) == 0);
        SpPartition p;
        int32_t all[F_MAX];
        for (int32_t j = 0; j < t.n; ++j) all[j] = j;
        CHECK(sp_equitable_partition(w.ws, seed % 2 ? all : NULL, t.n, true, &p) ==
              SP_OK);
        CHECK(same_classes(&p.rows, plain.row, t.m, NULL));
        CHECK(same_classes(&p.cols, plain.col, t.n, &t));
        CHECK(same_classes(&p.cones, plain.cone, t.n_cones, NULL));
        int32_t count = 0;
        for (int32_t i = 0; i < t.m; ++i) count += plain.row[i] == i;
        coarser += count < rows;
        folded += count < t.m;
        sp_partition_free(&p);
        close_work(&w);
        sp_pool_destroy(pool);
    }
    CHECK(folded > 1000 && coarser > 0);
    return 0;
}

/* A path, whose ends tell every line apart only after as many rounds as it is long,
 * and a cycle, which nothing tells apart: the refinement by renamed lines. So long
 * that a step that costs what is left of the path shows in the time. */
#define LONG 100000

static int long_chain(void)
{
    static int64_t start[LONG + 1];
    static int32_t col[2 * LONG];
    static double val[2 * LONG], lo[LONG], hi[LONG], zero[LONG], one[LONG];
    for (int cycle = 0; cycle < 2; ++cycle)
    {
        const int32_t n = LONG, m = cycle ? LONG : LONG - 1;
        for (int32_t i = 0; i < m; ++i)
        {
            col[2 * i] = i + 1 < n ? i : 0;
            col[2 * i + 1] = i + 1 < n ? i + 1 : n - 1;
            val[2 * i] = val[2 * i + 1] = 1.0;
            start[i + 1] = 2 * (i + 1);
            lo[i] = 1.0;
            hi[i] = INFINITY;
        }
        for (int32_t j = 0; j < n; ++j) one[j] = 1.0;
        SpruceProblem p = {0};
        p.n = n;
        p.A = (SpruceSparse) {m, n, start[m], start, col, val};
        p.row_lower = lo;
        p.row_upper = hi;
        p.col_lower = zero;
        p.col_upper = hi;
        p.c = one;
        static double upper[LONG];
        for (int32_t j = 0; j < n; ++j) upper[j] = INFINITY;
        p.col_upper = upper;
        Work w;
        CHECK(open_work(&w, &p, NULL) == 0);
        SpPartition part;
        CHECK(sp_equitable_partition(w.ws, NULL, 0, true, &part) == SP_OK);
        /* the path keeps its mirror: columns j and n - 1 - j */
        CHECK(part.cols.count == (cycle ? 1 : n / 2));
        CHECK(part.rows.count == (cycle ? 1 : m / 2));
        CHECK(part.cols.start[1] == (cycle ? n : 2));
        CHECK(sp_fold(w.ws, &part.rows, &part.cols, &part.cones) == SP_OK);
        CHECK(sp_ws_check(w.ws) && w.ws->live_cols == (cycle ? 1 : n / 2));
        sp_partition_free(&part);
        close_work(&w);
    }
    return 0;
}

/* ---- The primitive ------------------------------------------------------ */

/* The point of the folded problem that averages the planted one: x averaged over
 * the classes, multipliers summed; in the workspace's numbering. */
static void average(const SpClasses *classes, double *v, bool sum)
{
    for (int32_t k = 0; k < classes->count; ++k)
    {
        const int32_t first = classes->start[k], end = classes->start[k + 1];
        double total = 0.0;
        for (int32_t t = first; t < end; ++t) total += v[classes->member[t]];
        v[classes->member[first]] = sum ? total : total / (end - first);
    }
}

static double worst_of(const SpruceResiduals *r)
{
    return fmax(fmax(r->primal_residual, r->dual_residual),
                fmax(r->dual_cone_residual, r->complementarity));
}

/* Folds the planted problem along its partition; the average of the planted point
 * solves the folded problem, at the same objective, and its recovery solves the
 * planted one. */
static int fold_case(const Planted *t, int32_t *joined)
{
    Work w;
    CHECK(open_work(&w, &t->p, NULL) == 0);
    SpPartition p;
    CHECK(sp_equitable_partition(w.ws, NULL, 0, true, &p) == SP_OK);
    /* the slots of joined cones are classes of columns too */
    static int32_t start[F_MAX + 1], member[F_MAX];
    SpClasses slots = {0, start, member};
    for (int32_t k = 0; k < p.cones.count; ++k)
        for (int32_t s = 0; s < t->cones[p.cones.member[p.cones.start[k]]].dim; ++s)
        {
            start[slots.count + 1] = start[slots.count];
            for (int32_t q = p.cones.start[k]; q < p.cones.start[k + 1]; ++q)
                member[start[slots.count + 1]++] = t->index[p.cones.member[q]][s];
            ++slots.count;
        }
    double x[F_MAX], y[F_MAX], z[F_MAX], az[F_AFFINE];
    memcpy(x, t->x, sizeof(x));
    memcpy(y, t->y, sizeof(y));
    memcpy(z, t->z, sizeof(z));
    memcpy(az, t->affine_z, sizeof(az));
    average(&p.rows, y, true);
    average(&p.cols, x, false), average(&slots, x, false);
    average(&p.cols, z, true), average(&slots, z, true);
    *joined = p.rows.count + p.cols.count + p.cones.count;
    if (*joined > 0)
    {
        CHECK(sp_fold(w.ws, &p.rows, &p.cols, &p.cones) == SP_OK);
        CHECK(w.tape.count == 1 && sp_ws_check(w.ws));
    }
    SpModel reduced;
    int32_t *col_of, *row_of;
    CHECK(sp_ws_emit(w.ws, &reduced, &col_of, &row_of) == SP_OK);
    double rx[F_MAX], ry[F_MAX], rz[F_MAX], factor[F_FACTOR];
    for (int32_t j = 0; j < reduced.n; ++j)
        rx[j] = x[col_of[j]], rz[j] = z[col_of[j]];
    for (int32_t i = 0; i < reduced.m; ++i) ry[i] = y[row_of[i]];
    SpruceProblem view;
    SpruceCone cones[F_CONES + 1];
    sp_model_view(&reduced, &view, cones);
    SpruceResiduals planted, folded, recovered;
    const SprucePointView input = {t->x, t->y, t->z, t->affine_z};
    const SprucePointView small = {rx, ry, rz, az}, back = {x, y, z, az};
    CHECK(spruce_evaluate(&t->p, SPRUCE_PRIMAL_DUAL, &input, &planted) == SPRUCE_OK);
    CHECK(worst_of(&planted) < 1e-13);
    CHECK(spruce_evaluate(&view, SPRUCE_PRIMAL_DUAL, &small, &folded) == SPRUCE_OK);
    CHECK(worst_of(&folded) < 1e-13);
    if (reduced.R.rows > 0)
        sp_factor_point(&reduced.R, w.model.D, w.ws->h_R, rx, factor);
    SpRecoverState state = {.kind = SPRUCE_PRIMAL_DUAL,
                            .tolerance = 1e-9,
                            .x = x,
                            .y = y,
                            .z = z,
                            .w = reduced.R.rows > 0 ? factor : NULL,
                            .affine_z = az};
    CHECK(sp_replay(&w.tape, &state, false) == SP_OK && !state.failed);
    CHECK(spruce_evaluate(&t->p, SPRUCE_PRIMAL_DUAL, &back, &recovered) ==
          SPRUCE_OK);
    CHECK(worst_of(&recovered) < 1e-13);
    const double value = 1.0 + fabs(planted.primal_objective);
    CHECK(fabs(planted.primal_objective - folded.primal_objective) < 1e-12 * value);
    CHECK(fabs(planted.primal_objective - recovered.primal_objective) <
          1e-12 * value);
    sp_model_free(&reduced);
    free(col_of);
    free(row_of);
    sp_partition_free(&p);
    close_work(&w);
    return 0;
}

static int folds(void)
{
    static Planted t;
    int64_t joined[16] = {0};
    for (uint64_t seed = 0; seed < 2400; ++seed)
    {
        int32_t rows, cols, count;
        plant(&t, seed + 5000, (int) (seed % 16), &rows, &cols);
        if (fold_case(&t, &count) != 0)
        {
            fprintf(stderr, "  seed %d\n", (int) seed);
            return 1;
        }
        joined[seed % 16] += count > 0;
    }
    for (int with = 0; with < 16; ++with) CHECK(joined[with] > 100);
    return 0;
}

/* ---- What the primitive refuses ----------------------------------------- */

/* min x0 + x1 + x2 over x0 + x1 >= 1, x1 + x2 >= 1, x2 + x0 >= 1, 0 <= x <= 1, with
 * Q the identity: one class of rows and one of columns. `flaw` spoils one datum or
 * the classes. */
static int refused(void)
{
    enum
    {
        NONE,
        COST,
        BOUND,
        SIDE,
        ROW_SUM,
        COL_SUM,
        QUADRATIC,
        NOT_DOMINATED,
        TWICE,
        SINGLE,
        OUTSIDE,
        REMOVED,
        FLAWS
    };
    for (int flaw = NONE; flaw < FLAWS; ++flaw)
    {
        double A[] = {1, 1, 0, 0, 1, 1, 1, 0, 1};
        double Q[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        double rl[] = {1, 1, 1}, cu[] = {1, 1, 1}, c[] = {1, 1, 1};
        const double ru[] = {INFINITY, INFINITY, INFINITY}, cl[] = {0, 0, 0};
        if (flaw == COST) c[2] = 1.5;
        if (flaw == BOUND) cu[1] = 2.0;
        if (flaw == SIDE) rl[2] = 0.5;
        if (flaw == ROW_SUM) A[0] = 2.0;
        if (flaw == QUADRATIC) Q[4] = 2.0;
        if (flaw == NOT_DOMINATED) Q[1] = Q[2] = Q[5] = Q[3] = Q[6] = Q[7] = 1.0;
        TestProblem t;
        test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
        test_quadratic(&t, Q);
        int32_t starts[] = {0, 3}, lines[] = {0, 1, 2}, columns[] = {0, 1, 2};
        const int32_t no_start[] = {0};
        SpClasses rows = {1, starts, lines}, cols = {1, starts, columns};
        const SpClasses none = {0, no_start, NULL};
        const int32_t one[] = {0, 1};
        if (flaw == TWICE) columns[2] = 1;
        if (flaw == SINGLE) rows = (SpClasses) {1, one, lines};
        if (flaw == OUTSIDE) lines[1] = 3;
        if (flaw == COL_SUM) rows = none;
        Work w;
        CHECK(open_work(&w, &t.p, NULL) == 0);
        if (flaw == REMOVED) sp_ws_remove_row(w.ws, 1);
        const SpStatus status = sp_fold(w.ws, &rows, &cols, &none);
        CHECK(status == (flaw == NONE ? SP_OK : SP_REJECTED));
        CHECK(sp_ws_check(w.ws) && w.tape.count == (flaw == NONE));
        CHECK(w.ws->live_cols == (flaw == NONE ? 1 : 3));
        if (flaw == NONE)
        {
            CHECK(sp_ws_coef(w.ws, 0, 0) == 2.0 && w.ws->c[0] == 3.0);
            CHECK(sp_ws_quad(w.ws, 0, 0) == 3.0 && w.ws->live_rows == 1);
            CHECK(sp_fold(w.ws, &none, &none, &none) == SP_REJECTED);
        }
        close_work(&w);
    }
    return 0;
}

/* Cones that are not alike, or named as plain columns, do not join. */
static int refused_cones(void)
{
    const double A[] = {1, 0, 0, 1, 0, 0}, side[] = {1};
    const int32_t two[] = {0, 2}, pair[] = {0, 1}, columns[] = {0, 3};
    const int32_t index[2][3] = {{0, 1, 2}, {3, 4, 5}}, no_start[] = {0};
    const SpClasses none = {0, no_start, NULL}, both = {1, two, pair};
    const SpClasses coordinates = {1, two, columns};
    for (int other = 0; other < 3; ++other)
    {
        TestProblem t;
        double lo[6], hi[6], c[6] = {0};
        for (int j = 0; j < 6; ++j) lo[j] = -INFINITY, hi[j] = INFINITY;
        test_problem(&t, 1, 6, A, side, side, lo, hi, c);
        SpruceCone cones[2] = {{SPRUCE_POW, 3, 0, 0.5, index[0]},
                               {SPRUCE_POW, 3, 0, 0.5, index[1]}};
        if (other == 1) cones[1].alpha = 0.25;
        if (other == 2) cones[1] = (SpruceCone) {SPRUCE_SOC, 3, 0, 0.0, index[1]};
        t.p.n_cones = 2;
        t.p.cones = cones;
        Work w;
        CHECK(open_work(&w, &t.p, NULL) == 0);
        CHECK(sp_fold(w.ws, &none, &coordinates, &none) == SP_REJECTED);
        CHECK(sp_fold(w.ws, &none, &none, &both) ==
              (other == 0 ? SP_OK : SP_REJECTED));
        CHECK(sp_ws_check(w.ws) && w.ws->cones.live == (other == 0 ? 1 : 2));
        if (other == 0) CHECK(sp_ws_coef(w.ws, 0, 0) == 2.0);
        close_work(&w);
    }
    return 0;
}

/* ---- Through the presolver ---------------------------------------------- */

static const char *const others[] = {
    "rule_fixed_columns",       "rule_empty_rows",
    "rule_empty_columns",       "rule_singleton_rows",
    "rule_singleton_columns",   "rule_singleton_inequalities",
    "rule_doubleton_equations", "rule_dual_fixing",
    "rule_propagation",         "rule_redundant_rows",
    "rule_parallel_rows",       "rule_parallel_columns",
    "rule_elimination",         "rule_block_elimination",
    "rule_projection",          "relax_bounds",
    "remove_dependent_rows",    "rule_doubleton_inequalities"};

/* A presolve with every option at its preset, but for `option` where one is named;
 * or with folding as the one rule. */
static SprucePresolver *presolved_with(const SpruceProblem *p, bool alone,
                                       const char *option, double value)
{
    SpruceOptions *o = spruce_options_create(SPRUCE_PRESET_IPM);
    bool ok = o != NULL;
    for (size_t k = 0; alone && k < sizeof(others) / sizeof(others[0]); ++k)
        ok = ok && spruce_options_set(o, others[k], 0) == SPRUCE_OK;
    if (option) ok = ok && spruce_options_set(o, option, value) == SPRUCE_OK;
    SprucePresolver *s = NULL;
    ok = ok && spruce_create(p, o, &s) == SPRUCE_OK &&
         spruce_presolve(s) == SPRUCE_OK;
    spruce_options_free(o);
    if (ok) return s;
    spruce_free(s);
    return NULL;
}

static SprucePresolver *presolved(const SpruceProblem *p, bool alone)
{
    return presolved_with(p, alone, NULL, 0.0);
}

static double stat(const SprucePresolver *s, const char *key)
{
    double value = -1.0;
    return spruce_stat(s, key, &value) == SPRUCE_OK ? value : -1.0;
}

/* min c'x + x'Qx / 2 + D (r'x)^2 / 2 over x0 + x1 = 1, 0 <= x <= 1, which nothing
 * but the quadratic terms could tell apart. Averaging raises the value of every form
 * here that is not convex along x0 - x1, and none of those folds; one that depends
 * on x0 + x1 alone folds whatever its sign. */
static int not_convex(void)
{
    static const struct
    {
        double q00, q01, r0, r1, D;
        bool folds;
    } cases[] = {
        {1, 0, 0, 0, 0, true},  {1, 1, 0, 0, 0, true},    {1, -1, 0, 0, 0, true},
        {2, 1, 0, 0, 0, true},  {-1, 0, 0, 0, 0, false},  {-2, 2, 0, 0, 0, false},
        {0, 1, 0, 0, 0, false}, {1, 1.5, 0, 0, 0, false}, {0, 0, 1, 1, 1, true},
        {0, 0, 1, 1, -1, true}, {0, 0, 1, -1, 1, false},  {0, 0, 1, -1, -1, false},
        {1, 0, 1, 1, -4, true}, {-1, 0, 1, 1, 4, false}};
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k)
    {
        const double A[] = {1, 1}, side[] = {1}, lo[] = {0, 0}, hi[] = {1, 1};
        const double c[] = {1, 1}, R[] = {cases[k].r0, cases[k].r1};
        const double Q[] = {cases[k].q00, cases[k].q01, cases[k].q01, cases[k].q00};
        TestProblem t;
        test_problem(&t, 1, 2, A, side, side, lo, hi, c);
        test_quadratic(&t, Q);
        if (cases[k].D != 0.0) test_factor(&t, 1, R, &cases[k].D);
        SprucePresolver *s = presolved(&t.p, true);
        CHECK(s != NULL);
        CHECK(spruce_reduced(s)->n == (cases[k].folds ? 1 : 2));
        CHECK(stat(s, "fold.records") == (cases[k].folds ? 1 : 0));
        /* the value along the fold is the input's at x0 = x1 = 1/2 */
        if (cases[k].folds)
        {
            const double x[] = {0.5};
            double full[2];
            const SpruceRequest request = {.kind = SPRUCE_PRIMAL, .tolerance = 1e-9};
            const SprucePointView in = {x, NULL, NULL, NULL};
            SprucePoint out = {full, NULL, NULL, NULL};
            SpruceResiduals a, b;
            CHECK(spruce_recover(s, &request, &in, &out) == SPRUCE_OK);
            const SprucePointView back = {full, NULL, NULL, NULL};
            CHECK(spruce_evaluate(spruce_reduced(s), SPRUCE_PRIMAL, &in, &a) ==
                      SPRUCE_OK &&
                  spruce_evaluate(&t.p, SPRUCE_PRIMAL, &back, &b) == SPRUCE_OK);
            CHECK(full[0] == 0.5 && full[1] == 0.5 && b.primal_residual == 0.0);
            CHECK(fabs(a.primal_objective - b.primal_objective) < 1e-15);
        }
        spruce_free(s);
    }
    return 0;
}

/* A certificate of a folded infeasible problem and a ray of a folded unbounded one:
 * n columns in a cycle, x_j + x_(j+1) >= 2 and <= 2 against x <= 0.75; and the same
 * rows without upper bounds, at costs -1. */
static int certificates(void)
{
    enum
    {
        N = 6
    };
    for (int ray = 0; ray < 2; ++ray)
    {
        double A[N * N] = {0}, rl[N], ru[N], cl[N], cu[N], c[N];
        for (int i = 0; i < N; ++i)
        {
            A[i * N + i] = A[i * N + (i + 1) % N] = 1.0;
            rl[i] = 2.0, ru[i] = INFINITY;
            cl[i] = 0.0, cu[i] = ray ? INFINITY : 0.75, c[i] = ray ? -1.0 : 1.0;
        }
        TestProblem t;
        test_problem(&t, N, N, A, rl, ru, cl, cu, c);
        Work w;
        CHECK(open_work(&w, &t.p, NULL) == 0);
        SpPartition p;
        CHECK(sp_equitable_partition(w.ws, NULL, 0, true, &p) == SP_OK);
        CHECK(p.rows.count == 1 && p.cols.count == 1);
        CHECK(sp_fold(w.ws, &p.rows, &p.cols, &p.cones) == SP_OK);
        /* folded: 2 v >= 2, 0 <= v (<= 0.75), cost 6 c v */
        double x[N] = {ray ? 1.0 : 0.0}, y[N] = {-1.0}, z[N] = {2.0};
        SpRecoverState state = {.kind = ray ? SPRUCE_RAY : SPRUCE_FARKAS,
                                .tolerance = 1e-9,
                                .x = x,
                                .y = y,
                                .z = z};
        CHECK(sp_replay(&w.tape, &state, false) == SP_OK);
        const SprucePointView view = {x, y, z, NULL};
        SpruceResiduals r;
        CHECK(spruce_evaluate(&t.p, ray ? SPRUCE_RAY : SPRUCE_FARKAS, &view, &r) ==
              SPRUCE_OK);
        CHECK(r.primal_residual < 1e-15 && r.dual_residual < 1e-15);
        CHECK(r.dual_cone_residual < 1e-15 && r.certificate_value < -0.1);
        sp_partition_free(&p);
        close_work(&w);
    }
    return 0;
}

/* Two PSD cones of order 2 that a row each holds to X_11 = 0, and a free column per
 * cone in rows that see the rest: the cones fold, the row that stays exposes the
 * face, and the face is listed for both cones of the input. The normals to it that
 * recovery gives are normals to both. */
static int faces(void)
{
    enum
    {
        N = 8
    };
    /* X, Y (svec), then f, g */
    const double A[] = {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                        1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1};
    const double rl[] = {-INFINITY, -INFINITY, 1, 1}, ru[] = {0, 0, 1, 1};
    double lo[N], hi[N], c[N] = {1, 0.5, 0, 1, 0.5, 0, 1.25, 1.25};
    const int32_t index[2][3] = {{0, 1, 2}, {3, 4, 5}};
    for (int j = 0; j < N; ++j) lo[j] = -INFINITY, hi[j] = INFINITY;
    lo[6] = lo[7] = 0.0;
    TestProblem t;
    test_problem(&t, 4, N, A, rl, ru, lo, hi, c);
    const SpruceCone cones[2] = {{SPRUCE_PSD, 3, 2, 0.0, index[0]},
                                 {SPRUCE_PSD, 3, 2, 0.0, index[1]}};
    t.p.n_cones = 2;
    t.p.cones = cones;
    SprucePresolver *s = presolved(&t.p, false);
    CHECK(s != NULL && stat(s, "fold.records") == 1);
    int32_t count;
    const SpruceFace *list;
    CHECK(spruce_faces(s, &count, &list) == SPRUCE_OK && count == 2);
    for (int k = 0; k < 2; ++k)
        CHECK(!list[k].affine && list[k].cone == k && list[k].n_zero == 2 &&
              list[k].zero[0] == 1 && list[k].zero[1] == 2);
    /* X_00 = Y_00 = 1, f = g = 0, found by the presolve itself */
    CHECK(spruce_reduced(s)->n == 0 && spruce_reduced(s)->A.rows == 0);
    const double none[] = {0};
    double x[N], y[4], z[N];
    const SprucePointView in = {none, none, none, NULL};
    SprucePoint out = {x, y, z, NULL};
    const SpruceRequest request = {
        .kind = SPRUCE_PRIMAL_DUAL, .face_normals = 1, .tolerance = 1e-9};
    CHECK(spruce_recover(s, &request, &in, &out) == SPRUCE_OK);
    const SprucePointView back = {x, y, z, NULL};
    SpruceResiduals r;
    CHECK(spruce_evaluate_faces(&t.p, SPRUCE_PRIMAL_DUAL, &back, count, list, &r) ==
          SPRUCE_OK);
    CHECK(worst_of(&r) < 1e-12 && fabs(r.primal_objective - 2.0) < 1e-12);
    CHECK(x[0] == 1.0 && x[3] == 1.0 && x[6] == 0.0 && x[7] == 0.0);
    spruce_free(s);
    return 0;
}

/* Two columns that only a redundant row tells apart: the opening fold finds nothing,
 * and the late one folds them once the row is gone. */
static int late(void)
{
    /* cycles of rows over x0 .. x4, odd, so that no other rule takes them */
    enum
    {
        N = 5
    };
    double A[(N + 1) * N] = {0}, rl[N + 1], ru[N + 1], cl[N], cu[N], c[N];
    for (int i = 0; i < N; ++i)
    {
        A[i * N + i] = A[i * N + (i + 1) % N] = 1.0;
        rl[i] = 1.0, ru[i] = 1.75, cl[i] = 0.0, cu[i] = 1.0, c[i] = 1.0;
    }
    for (int j = 0; j < N; ++j) A[N * N + j] = j + 1.0;
    rl[N] = -INFINITY, ru[N] = 100.0;
    TestProblem t;
    test_problem(&t, N + 1, N, A, rl, ru, cl, cu, c);
    SprucePresolver *s = presolved(&t.p, false);
    CHECK(s != NULL && stat(s, "folding.steps") == 0);
    CHECK(stat(s, "folding_late.steps") == 1);
    spruce_free(s);
    /* one row of ten lines gone, and its columns, are too few for a high threshold
     */
    s = presolved_with(&t.p, false, "folding_change", 1.0);
    CHECK(s != NULL && stat(s, "folding.steps") == 0);
    CHECK(stat(s, "folding_late.steps") == 0 && spruce_reduced(s)->n == N);
    spruce_free(s);
    /* without the row the first fold finds them */
    test_problem(&t, N, N, A, rl, ru, cl, cu, c);
    s = presolved(&t.p, false);
    CHECK(s != NULL && stat(s, "folding.steps") == 1);
    CHECK(spruce_reduced(s)->n == 0);
    spruce_free(s);
    /* and what it changes itself is no reason to look again */
    s = presolved(&t.p, true);
    CHECK(s != NULL && stat(s, "folding.steps") == 1);
    CHECK(stat(s, "folding_late.calls") == 0 && spruce_reduced(s)->n == 1);
    spruce_free(s);
    /* a time limit that is over leaves the opening out as well */
    s = presolved_with(&t.p, true, "time_limit", 0.0);
    CHECK(s != NULL && stat(s, "folding.calls") == 0 && spruce_reduced(s)->n == N);
    spruce_free(s);
    return 0;
}

/* Presolves of planted problems under every option, solved by hand where nothing is
 * left, are the same on every pool. */
static int same_on_pools(void)
{
    static Planted t;
    for (uint64_t seed = 0; seed < 96; ++seed)
    {
        int32_t rows, cols;
        plant(&t, seed + 9000, (int) (seed % 16), &rows, &cols);
        double records = -1.0, nonzeros = -1.0;
        for (int threads = 1; threads <= 4; ++threads)
        {
            SpruceOptions *o = spruce_options_create(
                seed % 2 ? SPRUCE_PRESET_IPM : SPRUCE_PRESET_FIRST_ORDER);
            CHECK(spruce_options_set(o, "threads", threads) == SPRUCE_OK);
            CHECK(spruce_options_set(o, "parallel_min_nonzeros", 0) == SPRUCE_OK);
            SprucePresolver *s = NULL;
            CHECK(spruce_create(&t.p, o, &s) == SPRUCE_OK);
            spruce_options_free(o);
            CHECK(spruce_presolve(s) == SPRUCE_OK);
            if (threads == 1)
            {
                records = stat(s, "records");
                nonzeros = stat(s, "reduced_nonzeros");
            }
            CHECK(stat(s, "records") == records &&
                  stat(s, "reduced_nonzeros") == nonzeros);
            spruce_free(s);
        }
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(modular, failures);
    RUN(partitions, failures);
    RUN(long_chain, failures);
    RUN(folds, failures);
    RUN(refused, failures);
    RUN(refused_cones, failures);
    RUN(not_convex, failures);
    RUN(certificates, failures);
    RUN(faces, failures);
    RUN(late, failures);
    RUN(same_on_pools, failures);
    return failures ? 1 : 0;
}
