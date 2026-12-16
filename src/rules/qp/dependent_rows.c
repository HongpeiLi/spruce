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
 * What remains. The rows peeling leaves are copied, in model order, into a matrix of
 * their own, with the rows of each column listed beside it. Everything the rule
 * keeps per row or per column from here on is sized by that matrix.
 *
 * Components. Rows that share no column, directly or through other rows, cannot
 * depend on each other: they form components, each reduced on its own, in the order
 * of their first rows, with budgets of its own.
 *
 * Elimination. The rows of a component are taken in model order, each reduced
 * against the rows kept so far, a basis in echelon form: basis row b has coefficient
 * 1 in its pivot column and is zero in the pivot columns of the basis rows before
 * it, so that eliminating the pivots a row holds in the order of their basis rows
 * never brings back one already eliminated. A row whose remainder is at most
 * nm.dependency times its largest coefficient is dependent; otherwise its remainder
 * joins the basis. Of a dependent set, the row that comes last in the model goes.
 *
 * Model order. Models tend to list near each other the rows that couple, and the
 * fill then stays low: QPLIB 8785 shows all its 2,290 dependent rows within the
 * budgets, and QPLIB 8602 12,606 of 16,241. The price is that what is found depends
 * on the numbering: with their rows shuffled the two show 838 and 641 (means of ten
 * shuffles). Listing a component breadth first and taking it last row first, as
 * reverse Cuthill-McKee does, shows 2,013 and 12,506 of them shuffled, but no more
 * than model order as they stand (2,083 and 12,468), and it drops other rows of the
 * dependent sets, which left nursesched-sprint02 a third more nonzeros (design §17).
 *
 * Pivots. A row still to come that holds the pivot column takes the basis row's
 * entries when it eliminates it; a basis row that holds it passes them on only to
 * the rows that eliminate that basis row. The pivot is therefore the column that the
 * fewest rows hold, a row to come counting LATER_WEIGHT and a basis row
 * BASIS_WEIGHT, among those within PIVOT_THRESHOLD of the largest remaining
 * coefficient (threshold partial pivoting); ties go to the larger coefficient, then
 * to the lower column of the workspace, so that the choice depends on the problem,
 * not on the order of the entries. Counting the rows to come alone lets pivots chain
 * through the basis: QPLIB 8785 then shows 480 dependent rows within the budgets.
 * Counting both alike fills networks: a grid of 200 by 200 nodes, numbered line by
 * line, that all conserve flow then shows its one dependent row for 38 times its
 * nonzeros in work, against 7. Ratios between 2 and 3 do about equally well on both.
 *
 * Weights. Basis row b is (row source_b - sum_q f_q basis_{t_q}) / pivot_b and
 * keeps its eliminations (t_q, f_q): a sparse triangular factor, one entry per
 * elimination. A dependent row is the sum of its own eliminations f basis_t, and a
 * backward solve through the factor, from the last basis row to the first, turns
 * them into weights on the source rows. Keeping each basis row's weights instead
 * fills quadratically along chains (a path of flow-conservation rows, the stages of
 * a dynamic system), where every row inherits the weights of the one before.
 *
 * Both walks need the next basis row among those pending, the first or the last, and
 * take it from a bitmap with summaries (Set), which costs a word per level where a
 * heap costs a path of comparisons. That pays where many are pending (QPLIB 8602's
 * backward solves: 11 ms against 16); where few are, a heap is a little faster
 * (nql180's elimination: 25 ms against 28).
 *
 * v1 tried short rows first: on SOS models that kept nearly dependent short rows,
 * and the removed rows then needed weights in the hundreds, which amplify the
 * solver's residuals in recovery. drop_row refuses weights beyond nm.weight; in
 * model order the largest in a proof it accepts is 6 on the corpora.
 *
 * Budgets, in units of the nonzeros of the component. Work counts the entries the
 * elimination touches, the factor entries the solves read and the rows of the
 * proofs, which drop_row reads again. An elimination stops, and its remaining rows
 * stay, when
 *  - it has spent IDLE_PER_NONZERO since the last dependent row it found, or since
 *    the start: what finds nothing soon rarely finds anything. The widest gap before
 *    a find is 47 on the corpora (neos-525149), and 37 on networks of 2,000 to
 *    40,000 nodes (grids, planar and random graphs, periods) whose one dependent
 *    row comes last. nql180 and db-plate-yield-line, where the rule spends most
 *    without a find, show none within 1,000;
 *  - it has spent WORK_PER_NONZERO in all, which bounds the rule on a model that
 *    keeps finding rows (QPLIB 8602);
 *  - the basis and factor would hold more than FILL_PER_NONZERO entries, which
 *    bounds the memory. On the corpora they reach 21.
 * The idle limit has a price: the elimination of a dense block of k rows costs about
 * k / 3 times its nonzeros, so that a block of more than 185 rows whose only
 * dependent row comes last stops before it (WORK_PER_NONZERO alone: 377).
 *
 * The rule proposes every dependent row it finds. drop_row keeps those whose
 * right-hand side disagrees with that of the combination, or whose weights are too
 * large, and the rule's statistics count them as rejected. Dependence is a property
 * of all the equality rows together, so the rule reads them all, whatever its
 * candidates; FINAL runs it once. */

#include "schedule/rule.h"

#include <stdlib.h>

#define PIVOT_THRESHOLD 0.1
#define LATER_WEIGHT 7
#define BASIS_WEIGHT 3
#define WORK_PER_NONZERO 128
#define IDLE_PER_NONZERO 64
#define FILL_PER_NONZERO 32

static void *zeros(int64_t count, size_t size)
{
    return calloc((size_t) (count > 0 ? count : 1), size);
}

/* ---- A set of integers --------------------------------------------------- */

/* A subset of [0, size), size <= 2^31, that gives up its members in increasing
 * order: bit k of level 0 says whether k is in it, bit w of level l + 1 whether word
 * w of level l has a bit. The last level is one word, so that inserting a member,
 * or finding and removing the first, reads one word per level, at most 6. */
typedef struct
{
    uint64_t *level[6];
    int levels;
} Set;

static bool set_create(Set *s, int32_t size)
{
    int64_t words = size;
    do
    {
        words = (words + 63) / 64;
        s->level[s->levels] = zeros(words, sizeof(uint64_t));
        if (!s->level[s->levels++]) return false;
    } while (words > 1);
    return true;
}

static void set_free(Set *s)
{
    for (int l = 0; l < s->levels; ++l) free(s->level[l]);
}

static inline void set_insert(Set *s, int32_t k)
{
    for (int l = 0; l < s->levels; ++l, k >>= 6)
    {
        uint64_t *word = &s->level[l][k >> 6];
        const uint64_t before = *word;
        *word = before | (uint64_t) 1 << (k & 63);
        if (before) return; /* the levels above have it */
    }
}

/* The place of the lowest bit of a word that has one: its isolated bit times a de
 * Bruijn sequence has a different six leading bits for each place. */
static inline int32_t lowest_bit(uint64_t word)
{
    static const uint8_t place[64] = {
        0,  1,  2,  53, 3,  7,  54, 27, 4,  38, 41, 8,  34, 55, 48, 28,
        62, 5,  39, 46, 44, 42, 22, 9,  24, 35, 59, 56, 49, 18, 29, 11,
        63, 52, 6,  26, 37, 40, 33, 47, 61, 45, 43, 21, 23, 58, 17, 10,
        51, 25, 36, 32, 60, 20, 57, 16, 50, 31, 19, 15, 30, 14, 13, 12};
    return place[(word & (~word + 1)) * 0x022FDD63CC95386Dull >> 58];
}

static inline bool set_empty(const Set *s)
{
    return s->level[s->levels - 1][0] == 0;
}

/* Removes the first member of a set that has one. */
static inline int32_t set_pop(Set *s)
{
    int32_t k = 0;
    for (int l = s->levels - 1; l >= 0; --l) k = k << 6 | lowest_bit(s->level[l][k]);
    for (int32_t l = 0, w = k; l < s->levels; ++l, w >>= 6)
        if (s->level[l][w >> 6] &= ~((uint64_t) 1 << (w & 63))) break;
    return k;
}

/* ---- What remains -------------------------------------------------------- */

/* The equality rows that peeling leaves, copied: row r is row row[r] of the
 * workspace, the rows in model order, and has its entries at [start[r],
 * start[r + 1]) of col and val, in the workspace's order; column c is column
 * column[c] of the workspace, numbered as the rows first hold them, and has its
 * rows, in increasing order, at [held[c], held[c + 1]) of holder. */
typedef struct
{
    int32_t m, n;
    int32_t *row, *column;
    int64_t *start;
    int32_t *col;
    double *val;
    int64_t *held;
    int32_t *holder;
} Remaining;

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

/* Copies the rows row[0, rows), whose columns hold count[j] of them, into s; place,
 * one nonnegative entry per column of the workspace, is scratch. */
static bool copy(const PfWorkspace *ws, const int32_t *row, int32_t rows,
                 const int32_t *count, int32_t *place, Remaining *s)
{
    int64_t entries = 0;
    for (int32_t r = 0; r < rows; ++r) entries += pf_ws_row_len(ws, row[r]);
    s->m = rows;
    s->start = malloc(sizeof(int64_t) * (size_t) (rows + 1));
    s->col = malloc(sizeof(int32_t) * (size_t) entries);
    s->val = malloc(sizeof(double) * (size_t) entries);
    s->column = malloc(sizeof(int32_t) * (size_t) entries);
    s->holder = malloc(sizeof(int32_t) * (size_t) entries);
    if (!s->start || !s->col || !s->val || !s->column || !s->holder) return false;
    int64_t q = 0;
    s->start[0] = 0;
    for (int32_t r = 0; r < rows; ++r)
    {
        const int32_t *cols = pf_matrix_cols(&ws->A, row[r]);
        const double *vals = pf_matrix_vals(&ws->A, row[r]);
        for (int64_t k = 0; k < pf_ws_row_len(ws, row[r]); ++k, ++q)
        {
            /* place[j] is the number of column j once column[place[j]] is j. */
            const int32_t j = cols[k];
            if (place[j] >= s->n || s->column[place[j]] != j)
            {
                place[j] = s->n;
                s->column[s->n++] = j;
            }
            s->col[q] = place[j];
            s->val[q] = vals[k];
        }
        s->start[r + 1] = q;
    }
    /* held[c + 1] goes from the first place of column c to the end of its rows. */
    s->held = malloc(sizeof(int64_t) * (size_t) (s->n + 1));
    if (!s->held) return false;
    s->held[0] = 0;
    int64_t first = 0;
    for (int32_t c = 0; c < s->n; first += count[s->column[c++]])
        s->held[c + 1] = first;
    for (int32_t r = 0; r < rows; ++r)
        for (q = s->start[r]; q < s->start[r + 1]; ++q)
            s->holder[s->held[s->col[q] + 1]++] = r;
    return true;
}

/* Peels the equality rows and copies those that remain into s; s->m = 0 when none
 * remains. Returns false when out of memory. */
static bool remaining(const PfWorkspace *ws, Remaining *s)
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
    if (ok && rows > 0) ok = copy(ws, s->row, rows, count, held, s);
    free(count);
    free(held);
    free(peeled);
    free(stack);
    return ok;
}

static void remaining_free(Remaining *s)
{
    free(s->row);
    free(s->column);
    free(s->start);
    free(s->col);
    free(s->val);
    free(s->held);
    free(s->holder);
}

/* ---- Components ---------------------------------------------------------- */

/* Component k has the rows row[start[k], start[k + 1]) of the copy, in model
 * order. */
typedef struct
{
    int32_t count;
    int32_t *row, *start;
} Components;

/* Splits the rows of s into components, numbered in the order of their first rows.
 * A sweep from the first row of each, through the rows of the columns it reaches,
 * labels its rows, with g->row as the queue; a pass over the labels then lists them
 * in model order. Each column hands over its rows once, so this takes time linear in
 * the entries of s. */
static bool split(const Remaining *s, Components *g)
{
    int32_t *label = malloc(sizeof(int32_t) * (size_t) s->m);
    bool *seen = zeros(s->n, sizeof(bool));
    g->row = malloc(sizeof(int32_t) * (size_t) s->m);
    g->start = malloc(sizeof(int32_t) * (size_t) (s->m + 1));
    const bool ok = label && seen && g->row && g->start;
    for (int32_t r = 0; ok && r < s->m; ++r) label[r] = -1;
    int32_t reached = 0;
    /* start[k + 1] is the first place of component k until the last pass takes it to
     * the end. */
    if (ok) g->start[0] = 0;
    for (int32_t r = 0; ok && r < s->m; ++r)
    {
        if (label[r] >= 0) continue;
        const int32_t k = g->count++;
        g->start[k + 1] = reached;
        label[r] = k;
        g->row[reached] = r;
        for (int32_t next = reached++; next < reached; ++next)
        {
            const int32_t i = g->row[next];
            for (int64_t q = s->start[i]; q < s->start[i + 1]; ++q)
            {
                const int32_t c = s->col[q];
                if (seen[c]) continue;
                seen[c] = true;
                for (int64_t h = s->held[c]; h < s->held[c + 1]; ++h)
                {
                    const int32_t t = s->holder[h];
                    if (label[t] >= 0) continue;
                    label[t] = k;
                    g->row[reached++] = t;
                }
            }
        }
    }
    for (int32_t r = 0; ok && r < s->m; ++r) g->row[g->start[label[r] + 1]++] = r;
    free(label);
    free(seen);
    return ok;
}

static void components_free(Components *g)
{
    free(g->row);
    free(g->start);
}

/* ---- Elimination --------------------------------------------------------- */

/* What the rule keeps per column of the copy, together because one term of a
 * reduction reads and writes all of it: the row being reduced there and the
 * magnitude of its terms, the rows that hold the column, LATER_WEIGHT for each row
 * still to come and BASIS_WEIGHT for each basis row, the basis row whose pivot the
 * column is (-1: none), and whether the row being reduced has touched it. */
typedef struct
{
    double value, magnitude;
    int64_t rows;
    int32_t pivot_of;
    bool touched;
} Column;

/* The coefficient of a basis row in the backward solve, and the magnitude of its
 * terms. */
typedef struct
{
    double value, magnitude;
} Coefficient;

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
    int32_t *touched; /* the columns touched */
    int64_t n_touched;
    Basis basis;
    Coefficient *g; /* per basis row */
    /* The basis rows to come: those whose pivot the row being reduced holds, first
     * one next, or, in the backward solve, those with a coefficient, last one next:
     * basis row b is member s->m - 1 - b. */
    Set pending;
    PfIntVec proof_row;
    PfDblVec proof_weight;
    int64_t work;
    bool failed;
} Elimination;

static bool elimination_create(Elimination *e)
{
    const Remaining *s = e->s;
    Basis *b = &e->basis;
    e->column = malloc(sizeof(Column) * (size_t) s->n);
    e->touched = malloc(sizeof(int32_t) * (size_t) s->n);
    b->source = malloc(sizeof(int32_t) * (size_t) s->m);
    b->pivot = malloc(sizeof(int32_t) * (size_t) s->m);
    b->scale = malloc(sizeof(double) * (size_t) s->m);
    b->entry = zeros((int64_t) s->m + 1, sizeof(int64_t));
    b->step = zeros((int64_t) s->m + 1, sizeof(int64_t));
    e->g = zeros(s->m, sizeof(Coefficient));
    if (!e->column || !e->touched || !b->source || !b->pivot || !b->scale ||
        !b->entry || !b->step || !e->g || !set_create(&e->pending, s->m))
        return false;
    for (int32_t c = 0; c < s->n; ++c)
        e->column[c] = (Column){.rows = LATER_WEIGHT * (s->held[c + 1] - s->held[c]),
                                .pivot_of = -1};
    return true;
}

static void elimination_free(Elimination *e)
{
    Basis *b = &e->basis;
    free(e->column);
    free(e->touched);
    free(b->source);
    free(b->pivot);
    free(b->scale);
    free(b->entry);
    free(b->step);
    pf_int_free(&b->col);
    pf_int_free(&b->by);
    pf_dbl_free(&b->val);
    pf_dbl_free(&b->factor);
    free(e->g);
    set_free(&e->pending);
    pf_int_free(&e->proof_row);
    pf_dbl_free(&e->proof_weight);
}

/* Adds a term to column c of the row being reduced; the basis row of a pivot column
 * becomes pending. */
static inline void add(Elimination *e, int32_t c, double term)
{
    Column *p = &e->column[c];
    if (!p->touched)
    {
        p->touched = true;
        e->touched[e->n_touched++] = c;
        if (p->pivot_of >= 0) set_insert(&e->pending, p->pivot_of);
    }
    p->value += term;
    p->magnitude += fabs(term);
}

static inline void clear(Elimination *e, int32_t c)
{
    e->column[c].value = e->column[c].magnitude = 0.0;
    e->column[c].touched = false;
}

/* Reduces row r, which no longer counts as a row to come, against the basis,
 * recording its eliminations after those of the basis, and leaves the remainder in
 * the columns touched. Returns the largest coefficient of the remainder; *largest
 * is that of the row. */
static double reduce(Elimination *e, int32_t r, double *largest)
{
    const Remaining *s = e->s;
    const double cancellation = e->ws->nm.cancellation;
    Basis *b = &e->basis;
    *largest = 0.0;
    for (int64_t q = s->start[r]; q < s->start[r + 1]; ++q)
    {
        e->column[s->col[q]].rows -= LATER_WEIGHT;
        add(e, s->col[q], s->val[q]);
        *largest = pf_max(*largest, fabs(s->val[q]));
    }
    e->work += s->start[r + 1] - s->start[r];
    while (!set_empty(&e->pending))
    {
        const int32_t t = set_pop(&e->pending);
        Column *p = &e->column[b->pivot[t]];
        const double f = p->value;
        p->value = 0.0;
        if (fabs(f) <= cancellation * p->magnitude) continue;
        if (pf_int_push(&b->by, t) != PF_OK || pf_dbl_push(&b->factor, f) != PF_OK)
            e->failed = true;
        for (int64_t q = b->entry[t]; q < b->entry[t + 1]; ++q)
            add(e, b->col.data[q], -f * b->val.data[q]);
        e->work += b->entry[t + 1] - b->entry[t] + 1;
    }
    double remainder = 0.0;
    int64_t left = 0;
    for (int64_t k = 0; k < e->n_touched; ++k)
    {
        const int32_t c = e->touched[k];
        const double v = fabs(e->column[c].value);
        if (v <= cancellation * e->column[c].magnitude)
            clear(e, c);
        else
        {
            remainder = pf_max(remainder, v);
            e->touched[left++] = c;
        }
    }
    e->work += e->n_touched;
    e->n_touched = left;
    return remainder;
}

/* Basis row t enters the backward solve with coefficient v. */
static inline void seed(Elimination *e, int32_t t, double v)
{
    e->g[t].value += v;
    e->g[t].magnitude += fabs(v);
    set_insert(&e->pending, e->s->m - 1 - t);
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
    while (!set_empty(&e->pending))
    {
        const int32_t t = s->m - 1 - set_pop(&e->pending);
        const Coefficient g = e->g[t];
        e->g[t] = (Coefficient){0.0, 0.0};
        if (fabs(g.value) <= e->ws->nm.cancellation * g.magnitude) continue;
        const double w = g.value * b->scale[t];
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

/* Whether column c makes a better pivot than column p (-1: none). */
static bool better(const Elimination *e, int32_t c, int32_t p)
{
    if (p < 0) return true;
    const Column *a = &e->column[c], *b = &e->column[p];
    if (a->rows != b->rows) return a->rows < b->rows;
    const double x = fabs(a->value), y = fabs(b->value);
    return x > y || (!(x < y) && e->s->column[c] < e->s->column[p]);
}

/* Row r is independent: its remainder joins the basis, scaled to a pivot of 1.
 * Returns false when the basis would hold more than limit entries and factors. */
static bool keep(Elimination *e, int32_t r, double remainder, int64_t limit)
{
    Basis *b = &e->basis;
    const int64_t entries = b->col.count + e->n_touched - 1;
    if (entries + b->by.count > limit) return false;
    int32_t p = -1;
    for (int64_t k = 0; k < e->n_touched; ++k)
    {
        const int32_t c = e->touched[k];
        if (fabs(e->column[c].value) >= PIVOT_THRESHOLD * remainder &&
            better(e, c, p))
            p = c;
    }
    if (pf_int_reserve(&b->col, entries) != PF_OK ||
        pf_dbl_reserve(&b->val, entries) != PF_OK)
    {
        e->failed = true;
        return false;
    }
    const double scale = 1.0 / e->column[p].value;
    for (int64_t k = 0; k < e->n_touched; ++k)
    {
        const int32_t c = e->touched[k];
        if (c == p) continue;
        b->col.data[b->col.count++] = c;
        b->val.data[b->val.count++] = e->column[c].value * scale;
        e->column[c].rows += BASIS_WEIGHT;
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

/* Reduces the rows row[0, count) of a component, in this order, until a budget runs
 * out. */
static void component(Elimination *e, const int32_t *row, int32_t count)
{
    const Remaining *s = e->s;
    Basis *b = &e->basis;
    int64_t nonzeros = 0;
    for (int32_t k = 0; k < count; ++k)
        nonzeros += s->start[row[k] + 1] - s->start[row[k]];
    int64_t found_at = 0; /* the work when the last dependent row was found */
    e->work = 0;
    b->count = 0;
    b->col.count = b->val.count = b->by.count = b->factor.count = 0;
    for (int32_t k = 0; k < count && e->work <= WORK_PER_NONZERO * nonzeros &&
                        e->work - found_at <= IDLE_PER_NONZERO * nonzeros;
         ++k)
    {
        double largest;
        const double remainder = reduce(e, row[k], &largest);
        bool more = !e->failed;
        if (more && remainder <= e->ws->nm.dependency * largest)
        {
            propose(e, row[k]);
            found_at = e->work;
        }
        else if (more)
            more = keep(e, row[k], remainder, FILL_PER_NONZERO * nonzeros);
        for (int64_t q = 0; q < e->n_touched; ++q) clear(e, e->touched[q]);
        e->n_touched = 0;
        /* The eliminations of a row that did not join the basis. */
        b->by.count = b->factor.count = b->step[b->count];
        if (!more || e->failed) break;
    }
}

/* ---- The rule ------------------------------------------------------------ */

static bool enabled(const PfOptions *o)
{
    return o->remove_dependent_rows != 0.0;
}

static void find(const PfContext *ctx)
{
    Remaining s = {0};
    bool ok = remaining(ctx->ws, &s);
    if (ok && s.m > 0)
    {
        Components g = {0};
        Elimination e = {.ws = ctx->ws, .s = &s, .plans = ctx->plans};
        ok = split(&s, &g) && elimination_create(&e);
        for (int32_t k = 0; ok && k < g.count; ++k)
        {
            component(&e, g.row + g.start[k], g.start[k + 1] - g.start[k]);
            ok = !e.failed;
        }
        components_free(&g);
        elimination_free(&e);
    }
    if (!ok) ctx->plans->failed = true;
    remaining_free(&s);
}

const PfRule pf_rule_dependent_rows = {
    "dependent_rows", PF_FINAL, PF_CHANGE(PF_ROW_COEFS) | PF_CHANGE(PF_ROW_SIDES),
    enabled, find};
