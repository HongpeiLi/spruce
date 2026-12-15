/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Dependent equality rows (v1's dependent-row stage), for interior-point solvers,
 * whose normal equations are singular when equality rows are linearly dependent.
 * A row that is a combination of other equality rows goes, with the combination as
 * the proof that drop_row checks:
 *
 *     drop_row(d, DEPENDENT, {(k, w_k)})        row d = sum_k w_k row k
 *
 * Peeling. A row holding a column that no other equality row holds has weight zero
 * in every combination of the rows that vanishes: it is neither dependent nor part
 * of a proof. Such rows are peeled, which may give other rows a private column,
 * until none is left. Each column keeps the number of remaining rows that hold it
 * and the exclusive or of their indices, so that when its count falls to 1 the
 * exclusive or is the row left: peeling reads the entries of the equality rows and
 * nothing else. The two arrays are allocated zeroed and never swept, so a model pays
 * for the columns its equality rows hold, not for all its columns (maxG60: 7,000
 * entries among 24.5M columns). The rows peeling leaves are found dependent exactly
 * as they would be with the peeled rows present. Of the 50 smoke and regression
 * models with equality rows at the end of the presolve, 37 keep none, and the rule
 * stops there; 16% of the rows remain overall.
 *
 * What remains. The rows peeling leaves are copied, in model order and with their
 * entries in the workspace's order, into a matrix of their own, whose columns keep
 * the workspace's order (a radix sort of the columns they hold). Everything the
 * elimination keeps per row or per column is sized by that matrix.
 *
 * Components. Rows that share no column, directly or through other rows, cannot
 * depend on each other: the remaining rows split into components, by a union-find
 * over the columns of the copy, and each component is reduced on its own, in the
 * order of its first row, with budgets of its own.
 *
 * Elimination. The rows of a component are reduced in model order against the rows
 * kept so far, a basis in echelon form: basis row b has coefficient 1 in its pivot
 * column and is zero in the pivot columns of the basis rows before it, so that
 * eliminating the pivots a row holds in the order of their basis rows (a heap)
 * never brings back one already eliminated. A row whose remainder is at most
 * nm.dependency times its largest coefficient is dependent; otherwise its remainder
 * joins the basis. A later row that holds the pivot column takes the basis row's
 * entries when it eliminates it, so the pivot is the column in the fewest rows of
 * the component, among those within PIVOT_THRESHOLD of the largest remaining
 * coefficient (threshold partial pivoting); ties go to the larger coefficient, then
 * to the lower column, so that the choice depends on the problem, not on the order
 * of the entries. Counting only the rows still to come fills more on networks
 * (tbfp-network: 14 times the work).
 *
 * Weights. Basis row b is (row source_b - sum_q f_q basis_{t_q}) / pivot_b and
 * keeps its eliminations (t_q, f_q): a sparse triangular factor, one entry per
 * elimination. A dependent row is the sum of its own eliminations f basis_t, and a
 * backward solve through the factor, from the last basis row to the first, turns
 * them into weights on the source rows. Keeping each basis row's weights instead
 * fills quadratically along chains (a path of flow-conservation rows, the stages of
 * a dynamic system), where every row inherits the weights of the one before.
 *
 * Model order. Of a dependent set, the row that comes last goes. v1 tried short
 * rows first: on SOS models that kept nearly dependent short rows, and the removed
 * rows then needed weights in the hundreds, which amplify the solver's residuals in
 * recovery. drop_row refuses weights beyond nm.weight.
 *
 * Budgets. A component may spend WORK_PER_NONZERO times its nonzeros in work (the
 * entries the elimination touches, the factor entries the solves read, the rows of
 * the proofs, which drop_row reads again) and hold FILL_PER_NONZERO times its
 * nonzeros in basis and factor entries. When either runs out, its remaining rows
 * stay. Work runs at about four times the fill. On the regression models, one
 * component needs more than a third of either: ns1456591, whose 39 dependent rows
 * take 99 times its nonzeros in work and 17.5 in fill (half the budgets find 8).
 *
 * The rule proposes every dependent row it finds. drop_row keeps those whose
 * right-hand side disagrees with that of the combination, or whose weights are too
 * large, and the rule's statistics count them as rejected. Dependence is a property
 * of all the equality rows together, so the rule reads them all, whatever its
 * candidates; FINAL runs it once. */

#include "schedule/rule.h"

#include <stdlib.h>

#define PIVOT_THRESHOLD 0.1
#define WORK_PER_NONZERO 128
#define FILL_PER_NONZERO 32

enum
{
    TOUCHED = 1, /* the column holds a term of the row being reduced */
    QUEUED = 2   /* the column's basis row is in the heap */
};

/* What the rule keeps per column of the copy, together because one term of a
 * reduction reads and writes all of it: the row being reduced there and the
 * magnitude of its terms, the basis row whose pivot the column is (-1: none), the
 * remaining rows that hold the column, and the state. */
typedef struct
{
    double value, magnitude;
    int32_t pivot_of, rows;
    uint8_t state;
} Column;

/* The equality rows that peeling leaves, copied: row r is row row[r] of the
 * workspace, the rows in model order, and has its entries at [start[r],
 * start[r + 1]) of col and val, in the workspace's order; column c is column
 * column[c] of the workspace, the columns in the workspace's order. */
typedef struct
{
    int32_t m, n;
    int32_t *row, *column;
    int64_t *start;
    int32_t *col;
    double *val;
} Remaining;

/* The basis of a component: basis row b comes from row source[b], has coefficient
 * 1 in column pivot[b] and its other entries at [entry[b], entry[b + 1]) of col and
 * val, and is (row source[b] - sum_q factor[q] basis by[q]) * scale[b] over q in
 * [step[b], step[b + 1]). The eliminations of the row being reduced follow those of
 * the last basis row. Rows and columns are those of the copy. */
typedef struct
{
    int32_t count;
    int32_t *source, *pivot;
    double *scale;
    int64_t *entry, *step;
    PfIntVec col, by;
    PfDblVec val, factor;
} Basis;

typedef struct
{
    const PfWorkspace *ws;
    const Remaining *s;
    PfPlans *plans;
    Column *column;
    int32_t *touched; /* the columns TOUCHED */
    int64_t n_touched;
    Basis basis;
    /* Per basis row, for the backward solve: the coefficient of the row and the
     * magnitude of its terms. */
    double *g, *g_magnitude;
    uint8_t *in_solve;
    /* A binary min-heap of basis rows; the solve enters row t as ~t, last first. */
    int32_t *heap;
    int64_t n_heap;
    PfIntVec proof_row;
    PfDblVec proof_weight;
    int64_t work, work_limit, fill_limit;
    bool failed;
} Elimination;

static void heap_push(Elimination *e, int32_t key)
{
    int64_t k = e->n_heap++;
    for (; k > 0 && e->heap[(k - 1) / 2] > key; k = (k - 1) / 2)
        e->heap[k] = e->heap[(k - 1) / 2];
    e->heap[k] = key;
}

static int32_t heap_pop(Elimination *e)
{
    const int32_t top = e->heap[0], last = e->heap[--e->n_heap];
    int64_t k = 0;
    for (int64_t child = 1; child < e->n_heap; child = 2 * k + 1)
    {
        if (child + 1 < e->n_heap && e->heap[child + 1] < e->heap[child]) ++child;
        if (last <= e->heap[child]) break;
        e->heap[k] = e->heap[child];
        k = child;
    }
    e->heap[k] = last;
    return top;
}

static void *zeros(int64_t count, size_t size)
{
    return calloc((size_t) (count > 0 ? count : 1), size);
}

/* ---- What remains -------------------------------------------------------- */

static bool equality(const PfWorkspace *ws, int32_t i)
{
    return pf_ws_row_live(ws, i) && (ws->row_tag[i] & PF_ROW_EQ) &&
           pf_finite(ws->row_lo[i]) && pf_ws_row_len(ws, i) > 0;
}

/* Whether row i holds a column that no other remaining equality row holds. */
static bool private_column(const PfWorkspace *ws, const int32_t *count, int32_t i)
{
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
        if (count[cols[k]] == 1) return true;
    return false;
}

/* Peels the equality rows row[0, rows), in model order, that hold a column of no
 * other remaining equality row. Such a row has weight zero in every combination of
 * the rows that vanishes, so it is neither dependent nor part of a proof, and
 * peeling it may leave another row with a private column. count[j] and held[j] are
 * the number of remaining rows in column j and the exclusive or of their indices:
 * when a count falls to 1, held is the row left, so peeling costs the entries of the
 * equality rows. A sweep in model order peels the rows it finds with a private
 * column; a row that peeling leaves with one waits for the sweep when it lies ahead,
 * and is peeled at once, from a stack, when the sweep has passed it. What remains
 * does not depend on the order: it is the largest set of the rows in which no row
 * holds a column alone. Returns the number of rows that remain, listed in model
 * order at the front of row. */
static int32_t peel(const PfWorkspace *ws, int32_t *row, int32_t rows,
                    int32_t *count, int32_t *held, uint8_t *peeled, int32_t *stack)
{
    for (int32_t q = 0; q < rows; ++q)
    {
        const int32_t i = row[q];
        if (peeled[i] || !private_column(ws, count, i)) continue;
        peeled[i] = 1;
        int32_t top = 0;
        stack[top++] = i;
        while (top > 0)
        {
            const int32_t r = stack[--top];
            const int32_t *cols = pf_matrix_cols(&ws->A, r);
            for (int64_t k = 0; k < pf_ws_row_len(ws, r); ++k)
            {
                const int32_t j = cols[k];
                held[j] ^= r;
                if (--count[j] != 1) continue;
                const int32_t h = held[j];
                if (h > i || peeled[h]) continue; /* the sweep comes to h */
                peeled[h] = 1;
                stack[top++] = h;
            }
        }
    }
    int32_t kept = 0;
    for (int32_t q = 0; q < rows; ++q)
        if (!peeled[row[q]]) row[kept++] = row[q];
    return kept;
}

/* Sorts the columns a[0, count), with scratch of the same size: three passes of 11
 * bits, in O(count). */
static void sort_columns(int32_t *a, int32_t *scratch, int32_t count)
{
    int32_t *from = a, *to = scratch;
    for (int shift = 0; shift < 33; shift += 11)
    {
        int64_t bucket[2049] = {0};
        for (int32_t k = 0; k < count; ++k) ++bucket[(from[k] >> shift & 2047) + 1];
        for (int b = 0; b < 2048; ++b) bucket[b + 1] += bucket[b];
        for (int32_t k = 0; k < count; ++k)
            to[bucket[from[k] >> shift & 2047]++] = from[k];
        int32_t *swap = from;
        from = to;
        to = swap;
    }
    for (int32_t k = 0; k < count; ++k) a[k] = from[k];
}

/* Copies the rows row[0, rows) into s, their columns numbered in the workspace's
 * order; *column gets the state of each, with its count of rows. Numbered as the
 * rows first hold them instead, the columns of db-plate-yield-line's elimination lie
 * farther apart in memory, and it takes 11% longer. */
static bool copy(const PfWorkspace *ws, const int32_t *row, int32_t rows,
                 const int32_t *count, int32_t *held, Remaining *s, Column **column)
{
    int64_t entries = 0;
    for (int32_t r = 0; r < rows; ++r) entries += pf_ws_row_len(ws, row[r]);
    s->m = rows;
    s->start = malloc(sizeof(int64_t) * (size_t) (rows + 1));
    s->col = malloc(sizeof(int32_t) * (size_t) entries);
    s->val = malloc(sizeof(double) * (size_t) entries);
    s->column = malloc(sizeof(int32_t) * (size_t) entries);
    if (!s->start || !s->col || !s->val || !s->column) return false;
    /* The columns the rows hold, once each: held[j] < s->n and s->column[held[j]] =
     * j tell a column listed, held[j] being then its place in the list. */
    for (int32_t r = 0; r < rows; ++r)
    {
        const int32_t *cols = pf_matrix_cols(&ws->A, row[r]);
        for (int64_t k = 0; k < pf_ws_row_len(ws, row[r]); ++k)
        {
            const int32_t j = cols[k];
            if (held[j] < s->n && s->column[held[j]] == j) continue;
            s->column[s->n] = j;
            held[j] = s->n++;
        }
    }
    sort_columns(s->column, s->col, s->n);
    *column = zeros(s->n, sizeof(Column));
    if (!*column) return false;
    for (int32_t c = 0; c < s->n; ++c)
    {
        held[s->column[c]] = c;
        (*column)[c].rows = count[s->column[c]];
        (*column)[c].pivot_of = -1;
    }
    int64_t q = 0;
    s->start[0] = 0;
    for (int32_t r = 0; r < rows; ++r)
    {
        const int32_t *cols = pf_matrix_cols(&ws->A, row[r]);
        const double *vals = pf_matrix_vals(&ws->A, row[r]);
        for (int64_t k = 0; k < pf_ws_row_len(ws, row[r]); ++k)
        {
            s->col[q] = held[cols[k]];
            s->val[q++] = vals[k];
        }
        s->start[r + 1] = q;
    }
    return true;
}

/* Peels the equality rows and copies those that remain into s, with the state of
 * their columns in *column; s->m = 0 when none remains. Returns false when out of
 * memory. */
static bool remaining(const PfWorkspace *ws, Remaining *s, Column **column)
{
    /* Zeroed and never swept: only the pages of the columns the rows hold are
     * touched. */
    int32_t *count = zeros(ws->n, sizeof(int32_t));
    int32_t *held = zeros(ws->n, sizeof(int32_t));
    uint8_t *peeled = zeros(ws->m, sizeof(uint8_t));
    s->row = malloc(sizeof(int32_t) * (size_t) (ws->m > 0 ? ws->m : 1));
    bool ok = count && held && peeled && s->row;
    int32_t rows = 0;
    for (int32_t i = 0; ok && i < ws->m; ++i)
    {
        if (!equality(ws, i)) continue;
        s->row[rows++] = i;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        for (int64_t k = 0; k < pf_ws_row_len(ws, i); ++k)
        {
            ++count[cols[k]];
            held[cols[k]] ^= i;
        }
    }
    int32_t *stack = ok ? zeros(rows, sizeof(int32_t)) : NULL;
    ok = ok && stack;
    if (ok) rows = peel(ws, s->row, rows, count, held, peeled, stack);
    if (ok && rows > 0) ok = copy(ws, s->row, rows, count, held, s, column);
    free(count);
    free(held);
    free(peeled);
    free(stack);
    return ok;
}

static int32_t root_of(int32_t *parent, int32_t r)
{
    while (parent[r] != r)
    {
        parent[r] = parent[parent[r]];
        r = parent[r];
    }
    return r;
}

/* Splits the rows of s into components. The root of a component is its first row,
 * the only one with parent[r] = r, from which next[] links its other rows in model
 * order. column[c].pivot_of, -1 on entry, maps the columns to their first row
 * meanwhile and is -1 again on return. */
static void split(const Remaining *s, int32_t *parent, int32_t *next, Column *column)
{
    for (int32_t r = 0; r < s->m; ++r)
    {
        parent[r] = r;
        next[r] = -1;
        for (int64_t q = s->start[r]; q < s->start[r + 1]; ++q)
        {
            int32_t *first = &column[s->col[q]].pivot_of;
            if (*first < 0) *first = r;
            const int32_t a = root_of(parent, *first), b = root_of(parent, r);
            if (a < b) parent[b] = a;
            if (b < a) parent[a] = b;
        }
    }
    for (int32_t c = 0; c < s->n; ++c) column[c].pivot_of = -1;
    for (int32_t r = s->m - 1; r >= 0; --r)
    {
        const int32_t root = root_of(parent, r);
        if (root == r) continue;
        next[r] = next[root];
        next[root] = r;
    }
}

/* ---- Elimination --------------------------------------------------------- */

/* Adds a term to column j of the row being reduced; a pivot column queues its
 * basis row. */
static void add(Elimination *e, int32_t j, double term)
{
    Column *c = &e->column[j];
    if (!(c->state & TOUCHED))
    {
        c->state = TOUCHED;
        e->touched[e->n_touched++] = j;
    }
    c->value += term;
    c->magnitude += fabs(term);
    if (c->pivot_of >= 0 && !(c->state & QUEUED))
    {
        c->state |= QUEUED;
        heap_push(e, c->pivot_of);
    }
}

/* Reduces row r against the basis, recording its eliminations after those of the
 * basis. Returns the largest remaining coefficient; *largest is the largest
 * coefficient of the row. */
static double reduce(Elimination *e, int32_t r, double *largest)
{
    const Remaining *s = e->s;
    const double cancellation = e->ws->nm.cancellation;
    Basis *b = &e->basis;
    *largest = 0.0;
    for (int64_t q = s->start[r]; q < s->start[r + 1]; ++q)
    {
        add(e, s->col[q], s->val[q]);
        *largest = pf_max(*largest, fabs(s->val[q]));
    }
    e->work += s->start[r + 1] - s->start[r];
    while (e->n_heap > 0 && !e->failed)
    {
        const int32_t t = heap_pop(e);
        Column *p = &e->column[b->pivot[t]];
        const double f = p->value;
        p->state &= (uint8_t) ~QUEUED;
        p->value = 0.0;
        if (fabs(f) <= cancellation * p->magnitude) continue;
        if (pf_int_push(&b->by, t) != PF_OK || pf_dbl_push(&b->factor, f) != PF_OK)
            e->failed = true;
        for (int64_t q = b->entry[t]; q < b->entry[t + 1]; ++q)
            add(e, b->col.data[q], -f * b->val.data[q]);
        e->work += b->entry[t + 1] - b->entry[t] + 1;
    }
    double remainder = 0.0;
    for (int64_t k = 0; k < e->n_touched; ++k)
    {
        Column *c = &e->column[e->touched[k]];
        if (fabs(c->value) <= cancellation * c->magnitude) c->value = 0.0;
        remainder = pf_max(remainder, fabs(c->value));
    }
    e->work += e->n_touched;
    return remainder;
}

/* Basis row t enters the backward solve with coefficient v. */
static void seed(Elimination *e, int32_t t, double v)
{
    e->g[t] += v;
    e->g_magnitude[t] += fabs(v);
    if (e->in_solve[t]) return;
    e->in_solve[t] = 1;
    heap_push(e, ~t);
}

/* Row r is dependent: the sum of f basis_t over its eliminations. The backward
 * solve writes each basis row with a coefficient in terms of its source row and
 * the basis rows before it, last row first, and proposes the drop. */
static void propose(Elimination *e, int32_t r)
{
    const Remaining *s = e->s;
    const Basis *b = &e->basis;
    for (int64_t q = b->step[b->count]; q < b->by.count; ++q)
        seed(e, b->by.data[q], b->factor.data[q]);
    e->proof_row.count = e->proof_weight.count = 0;
    while (e->n_heap > 0)
    {
        const int32_t t = ~heap_pop(e);
        const double g = e->g[t], magnitude = e->g_magnitude[t];
        e->g[t] = e->g_magnitude[t] = 0.0;
        e->in_solve[t] = 0;
        if (fabs(g) <= e->ws->nm.cancellation * magnitude) continue;
        const double w = g * b->scale[t];
        const int32_t source = b->source[t];
        if (pf_int_push(&e->proof_row, s->row[source]) != PF_OK ||
            pf_dbl_push(&e->proof_weight, w) != PF_OK)
            e->failed = true;
        for (int64_t q = b->step[t]; q < b->step[t + 1]; ++q)
            seed(e, b->by.data[q], -w * b->factor.data[q]);
        e->work +=
            b->step[t + 1] - b->step[t] + s->start[source + 1] - s->start[source];
    }
    if (e->failed) return;
    const PfCombination proof = {(int32_t) e->proof_row.count, e->proof_row.data,
                                 e->proof_weight.data};
    pf_plan_drop_row(e->plans, s->row[r], PF_DROP_DEPENDENT, &proof);
}

/* Whether column j makes a better pivot than column p (-1: none). */
static bool better(const Elimination *e, int32_t j, int32_t p)
{
    if (p < 0) return true;
    const Column *a = &e->column[j], *c = &e->column[p];
    if (a->rows != c->rows) return a->rows < c->rows;
    const double x = fabs(a->value), y = fabs(c->value);
    return x > y || (!(x < y) && j < p);
}

/* Row r is independent: its remainder joins the basis, scaled to a pivot of 1.
 * Returns false when the basis would outgrow its budget. */
static bool keep(Elimination *e, int32_t r, double remainder)
{
    Basis *b = &e->basis;
    int32_t p = -1;
    int64_t entries = 0;
    for (int64_t k = 0; k < e->n_touched; ++k)
    {
        const int32_t j = e->touched[k];
        const double v = fabs(e->column[j].value);
        if (v == 0.0) continue; /* eliminated, or cleared by reduce */
        ++entries;
        if (v >= PIVOT_THRESHOLD * remainder && better(e, j, p)) p = j;
    }
    const int64_t fill = b->col.count + entries - 1 + b->by.count;
    if (fill > e->fill_limit) return false;
    if (pf_int_reserve(&b->col, b->col.count + entries) != PF_OK ||
        pf_dbl_reserve(&b->val, b->val.count + entries) != PF_OK)
    {
        e->failed = true;
        return false;
    }
    const double scale = 1.0 / e->column[p].value;
    for (int64_t k = 0; k < e->n_touched; ++k)
    {
        const int32_t j = e->touched[k];
        if (e->column[j].value == 0.0 || j == p) continue;
        b->col.data[b->col.count++] = j;
        b->val.data[b->val.count++] = e->column[j].value * scale;
    }
    const int32_t t = b->count++;
    b->source[t] = r;
    b->pivot[t] = p;
    b->scale[t] = scale;
    b->entry[t + 1] = b->col.count;
    b->step[t + 1] = b->by.count;
    e->column[p].pivot_of = t;
    e->work += e->n_touched;
    return true;
}

/* Clears the row being reduced, and drops its eliminations unless it joined the
 * basis. */
static void clear(Elimination *e)
{
    for (int64_t k = 0; k < e->n_touched; ++k)
    {
        Column *c = &e->column[e->touched[k]];
        c->value = c->magnitude = 0.0;
        c->state = 0;
    }
    e->n_touched = e->n_heap = 0;
    e->basis.by.count = e->basis.factor.count = e->basis.step[e->basis.count];
}

/* Reduces the component whose rows are first, next[first], ... */
static void component(Elimination *e, int32_t first, const int32_t *next)
{
    const Remaining *s = e->s;
    Basis *b = &e->basis;
    int64_t nonzeros = 0;
    for (int32_t r = first; r >= 0; r = next[r])
        nonzeros += s->start[r + 1] - s->start[r];
    e->work = 0;
    e->work_limit = WORK_PER_NONZERO * nonzeros;
    e->fill_limit = FILL_PER_NONZERO * nonzeros;
    b->count = 0;
    b->col.count = b->val.count = b->by.count = b->factor.count = 0;
    for (int32_t r = first; r >= 0 && e->work <= e->work_limit && !e->failed;
         r = next[r])
    {
        double largest;
        const double remainder = reduce(e, r, &largest);
        bool more = !e->failed;
        if (more && remainder <= e->ws->nm.dependency * largest)
            propose(e, r);
        else if (more)
            more = keep(e, r, remainder);
        clear(e);
        if (!more) break;
    }
    for (int32_t t = 0; t < b->count; ++t) e->column[b->pivot[t]].pivot_of = -1;
}

/* ---- The rule ------------------------------------------------------------ */

static bool enabled(const PfOptions *o)
{
    return o->remove_dependent_rows != 0.0;
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    Remaining s = {0};
    Elimination e = {.ws = ws, .s = &s, .plans = ctx->plans};
    Basis *b = &e.basis;
    int32_t *parent = NULL, *next = NULL;
    e.failed = !remaining(ws, &s, &e.column);
    if (!e.failed && s.m > 0)
    {
        parent = zeros(s.m, sizeof(int32_t));
        next = zeros(s.m, sizeof(int32_t));
        e.touched = zeros(s.n, sizeof(int32_t));
        b->source = zeros(s.m, sizeof(int32_t));
        b->pivot = zeros(s.m, sizeof(int32_t));
        b->scale = zeros(s.m, sizeof(double));
        b->entry = zeros(s.m + 1, sizeof(int64_t));
        b->step = zeros(s.m + 1, sizeof(int64_t));
        e.g = zeros(s.m, sizeof(double));
        e.g_magnitude = zeros(s.m, sizeof(double));
        e.in_solve = zeros(s.m, sizeof(uint8_t));
        e.heap = zeros(s.m, sizeof(int32_t));
        e.failed = !parent || !next || !e.touched || !b->source || !b->pivot ||
                   !b->scale || !b->entry || !b->step || !e.g || !e.g_magnitude ||
                   !e.in_solve || !e.heap;
        if (!e.failed) split(&s, parent, next, e.column);
        for (int32_t r = 0; !e.failed && r < s.m; ++r)
            if (parent[r] == r && next[r] >= 0) component(&e, r, next);
    }
    if (e.failed) ctx->plans->failed = true;
    free(s.row);
    free(s.column);
    free(s.start);
    free(s.col);
    free(s.val);
    free(parent);
    free(next);
    free(e.column);
    free(e.touched);
    free(b->source);
    free(b->pivot);
    free(b->scale);
    free(b->entry);
    free(b->step);
    pf_int_free(&b->col);
    pf_int_free(&b->by);
    pf_dbl_free(&b->val);
    pf_dbl_free(&b->factor);
    free(e.g);
    free(e.g_magnitude);
    free(e.in_solve);
    free(e.heap);
    pf_int_free(&e.proof_row);
    pf_dbl_free(&e.proof_weight);
}

const PfRule pf_rule_dependent_rows = {
    "dependent_rows", PF_FINAL, PF_CHANGE(PF_ROW_COEFS) | PF_CHANGE(PF_ROW_SIDES),
    enabled, find};
