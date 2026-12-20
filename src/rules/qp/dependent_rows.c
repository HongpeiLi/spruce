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

/* A subset of [0, size), 1 <= size <= 2^31, that gives up its members in
 * increasing order: bit k of level 0 says whether k is in it, bit w of level l + 1
 * whether word w of level l has a bit. The last level is one word, so that inserting
 * a member, or finding and removing the first, reads one word per level, at most 6.
 * The levels lie one after another in `word`, level 0 first, and level l has
 * ceil(size / 64^(l + 1)) words: a walk computes their places from the size, and a
 * set copied into a loop's locals is four registers (the hot loops, below). */
typedef struct
{
    uint64_t *word;
    int64_t top; /* the place of the last level's word */
    int32_t size, levels;
} Set;

static inline int64_t level_words(int32_t size, int32_t l)
{
    return (((int64_t) size - 1) >> (6 * (l + 1))) + 1;
}

static bool set_create(Set *s, int32_t size)
{
    s->size = size > 0 ? size : 1;
    s->levels = 0;
    int64_t total = 0, words;
    do
    {
        words = level_words(s->size, s->levels++);
        total += words;
    } while (words > 1);
    s->top = total - 1;
    s->word = zeros(total, sizeof(uint64_t));
    return s->word != NULL;
}

static void set_free(Set *s)
{
    free(s->word);
}

static inline void set_insert(Set *s, int32_t k)
{
    uint64_t *level = s->word;
    for (int32_t l = 0; l < s->levels; ++l, k >>= 6)
    {
        uint64_t *word = &level[k >> 6];
        const uint64_t before = *word;
        *word = before | (uint64_t) 1 << (k & 63);
        if (before) return; /* the levels above have it */
        level += level_words(s->size, l);
    }
}

/* The place of the lowest bit of a word that has one: a count of trailing zeros,
 * or, without one, its isolated bit times a de Bruijn sequence, which has a
 * different six leading bits for each place. */
static inline int32_t lowest_bit(uint64_t word)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(word);
#else
    static const uint8_t place[64] = {
        0,  1,  2,  53, 3,  7,  54, 27, 4,  38, 41, 8,  34, 55, 48, 28,
        62, 5,  39, 46, 44, 42, 22, 9,  24, 35, 59, 56, 49, 18, 29, 11,
        63, 52, 6,  26, 37, 40, 33, 47, 61, 45, 43, 21, 23, 58, 17, 10,
        51, 25, 36, 32, 60, 20, 57, 16, 50, 31, 19, 15, 30, 14, 13, 12};
    return place[(word & (~word + 1)) * 0x022FDD63CC95386Dull >> 58];
#endif
}

static inline bool set_empty(const Set *s)
{
    return s->word[s->top] == 0;
}

/* Removes the first member of a set that has one: down the levels from the last,
 * then up from level 0, clearing bits while their words empty. */
static inline int32_t set_pop(Set *s)
{
    int32_t k = 0;
    int64_t at = s->top;
    for (int32_t l = s->levels - 1;; --l)
    {
        k = k << 6 | lowest_bit(s->word[at + k]);
        if (l == 0) break;
        at -= level_words(s->size, l - 1);
    }
    uint64_t *level = s->word;
    for (int32_t l = 0, w = k; l < s->levels; ++l, w >>= 6)
    {
        if (level[w >> 6] &= ~((uint64_t) 1 << (w & 63))) break;
        level += level_words(s->size, l);
    }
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

/* Per column of the workspace, the remaining equality rows that hold it: their
 * number, and the exclusive or of their indices. Together, so that a term reads and
 * writes one line. */
typedef struct
{
    int32_t count, held;
} Tally;

/* Whether row i holds a column that no other remaining equality row holds. */
static bool private_column(const PfWorkspace *ws, const Tally *tally, int32_t i)
{
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const int64_t len = pf_ws_row_len(ws, i);
    for (int64_t k = 0; k < len; ++k)
        if (tally[cols[k]].count == 1) return true;
    return false;
}

/* Peels the equality rows row[0, rows), in model order, that hold a column of no
 * other remaining equality row. Such a row has weight zero in every combination of
 * the rows that vanishes, so it is neither dependent nor part of a proof, and
 * peeling it may leave another row with a private column. When the count of a
 * column's tally falls to 1, its held is the row left, so peeling costs the entries
 * of the equality rows. A sweep in model order peels the rows it finds with a
 * private column; a row that peeling leaves with one waits for the sweep when it
 * lies ahead, and is peeled at once, from a stack, when the sweep has passed it.
 * What remains does not depend on the order: it is the largest set of the rows in
 * which no row holds a column alone. Returns the number of rows that remain, listed
 * in model order at the front of row. */
static int32_t peel(const PfWorkspace *ws, int32_t *row, int32_t rows, Tally *tally,
                    uint8_t *peeled, int32_t *stack)
{
    for (int32_t q = 0; q < rows; ++q)
    {
        const int32_t i = row[q];
        if (peeled[i] || !private_column(ws, tally, i)) continue;
        peeled[i] = 1;
        int32_t top = 0;
        stack[top++] = i;
        while (top > 0)
        {
            const int32_t r = stack[--top];
            const int32_t *cols = pf_matrix_cols(&ws->A, r);
            const int64_t len = pf_ws_row_len(ws, r);
            for (int64_t k = 0; k < len; ++k)
            {
                Tally *t = &tally[cols[k]];
                t->held ^= r;
                if (--t->count != 1) continue;
                const int32_t h = t->held;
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

/* Copies the rows row[0, rows), whose columns hold tally[j].count of them, into s;
 * the tallies' held, nonnegative, are scratch. */
static bool copy(const PfWorkspace *ws, const int32_t *row, int32_t rows,
                 Tally *tally, Remaining *s)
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
    int32_t n = 0;
    int32_t *const column = s->column, *const col = s->col;
    double *const val = s->val;
    s->start[0] = 0;
    for (int32_t r = 0; r < rows; ++r)
    {
        const int32_t *cols = pf_matrix_cols(&ws->A, row[r]);
        const double *vals = pf_matrix_vals(&ws->A, row[r]);
        const int64_t len = pf_ws_row_len(ws, row[r]);
        for (int64_t k = 0; k < len; ++k, ++q)
        {
            /* place is the number of column j once column[place] is j. */
            const int32_t j = cols[k];
            int32_t *place = &tally[j].held;
            if (*place >= n || column[*place] != j)
            {
                *place = n;
                column[n++] = j;
            }
            col[q] = *place;
            val[q] = vals[k];
        }
        s->start[r + 1] = q;
    }
    s->n = n;
    /* held[c + 1] goes from the first place of column c to the end of its rows. */
    s->held = malloc(sizeof(int64_t) * (size_t) (s->n + 1));
    if (!s->held) return false;
    int64_t *const held = s->held;
    const int64_t *const start = s->start;
    int32_t *const holder = s->holder;
    held[0] = 0;
    int64_t first = 0;
    for (int32_t c = 0; c < n; first += tally[column[c++]].count)
        held[c + 1] = first;
    for (int32_t r = 0; r < rows; ++r)
        for (q = start[r]; q < start[r + 1]; ++q) holder[held[col[q] + 1]++] = r;
    return true;
}

/* Peels the equality rows and copies those that remain into s; s->m = 0 when none
 * remains. Returns false when out of memory. */
static bool remaining(const PfWorkspace *ws, Remaining *s)
{
    /* Zeroed and never swept: only the pages of the columns the rows hold are
     * touched. */
    Tally *tally = zeros(ws->n, sizeof(Tally));
    uint8_t *peeled = zeros(ws->m, sizeof(uint8_t));
    s->row = malloc(sizeof(int32_t) * (size_t) (ws->m > 0 ? ws->m : 1));
    bool ok = tally && peeled && s->row;
    int32_t rows = 0;
    int32_t *const row = s->row;
    const int32_t m = ok ? ws->m : 0;
    for (int32_t i = 0; i < m; ++i)
    {
        if (!equality(ws, i)) continue;
        row[rows++] = i;
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        const int64_t len = pf_ws_row_len(ws, i);
        for (int64_t k = 0; k < len; ++k)
        {
            Tally *t = &tally[cols[k]];
            ++t->count;
            t->held ^= i;
        }
    }
    int32_t *stack = ok ? zeros(rows, sizeof(int32_t)) : NULL;
    ok = ok && stack;
    if (ok) rows = peel(ws, s->row, rows, tally, peeled, stack);
    if (ok && rows > 0) ok = copy(ws, s->row, rows, tally, s);
    free(tally);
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

/* The hot loops. A loop over terms that kept a counter, a pointer or a size in
 * memory, in a struct reached through a pointer or spilled to the stack, would read
 * it back after each store, since a store of a term may alias it in C (a bool, or an
 * int64_t beside a uint64_t); and the compiler reads two such words with one pair
 * access, which in some placements of the stack straddles a page boundary (design
 * §12.8): ns1456591 then ran this rule 5.7 times slower (§17 M5 acceptance). The
 * loops below therefore copy what they keep into locals, whose addresses are not
 * taken, and write them back after; a vector they fill is reserved first, for the
 * most it can take. */

/* Adds a term to column c of the row being reduced; the basis row of a pivot column
 * becomes pending. */
static inline void add(Column *column, int32_t *touched, int64_t *n_touched,
                       Set *pending, int32_t c, double term)
{
    Column *p = &column[c];
    if (!p->touched)
    {
        p->touched = true;
        touched[(*n_touched)++] = c;
        if (p->pivot_of >= 0) set_insert(pending, p->pivot_of);
    }
    p->value += term;
    p->magnitude += fabs(term);
}

static inline void clear(Column *column, int32_t c)
{
    column[c].value = column[c].magnitude = 0.0;
    column[c].touched = false;
}

/* Reduces row r, which no longer counts as a row to come, against the basis,
 * recording its eliminations after those of the basis, and leaves the remainder in
 * the columns touched. Returns the largest coefficient of the remainder; *largest
 * is that of the row. Each basis row eliminates at most once: its pivot column is
 * touched once. */
static double reduce(Elimination *e, int32_t r, double *largest)
{
    const Remaining *s = e->s;
    Basis *b = &e->basis;
    *largest = 0.0;
    if (pf_int_reserve(&b->by, b->by.count + b->count) != PF_OK ||
        pf_dbl_reserve(&b->factor, b->factor.count + b->count) != PF_OK)
    {
        e->failed = true;
        return 0.0;
    }
    const double cancellation = e->ws->nm.cancellation;
    Column *const column = e->column;
    int32_t *const touched = e->touched;
    const int64_t *const start = s->start;
    const int32_t *const col = s->col;
    const double *const val = s->val;
    const int32_t *const pivot = b->pivot;
    const int64_t *const entry = b->entry;
    const int32_t *const basis_col = b->col.data;
    const double *const basis_val = b->val.data;
    int32_t *const by = b->by.data;
    double *const factor = b->factor.data;
    Set pending = e->pending;
    int64_t n_touched = e->n_touched, eliminations = b->by.count, work = e->work;
    double most = 0.0;
    for (int64_t q = start[r]; q < start[r + 1]; ++q)
    {
        column[col[q]].rows -= LATER_WEIGHT;
        add(column, touched, &n_touched, &pending, col[q], val[q]);
        most = pf_max(most, fabs(val[q]));
    }
    work += start[r + 1] - start[r];
    while (!set_empty(&pending))
    {
        const int32_t t = set_pop(&pending);
        Column *p = &column[pivot[t]];
        const double f = p->value;
        p->value = 0.0;
        if (fabs(f) <= cancellation * p->magnitude) continue;
        by[eliminations] = t;
        factor[eliminations++] = f;
        for (int64_t q = entry[t]; q < entry[t + 1]; ++q)
            add(column, touched, &n_touched, &pending, basis_col[q],
                -f * basis_val[q]);
        work += entry[t + 1] - entry[t] + 1;
    }
    double remainder = 0.0;
    int64_t left = 0;
    for (int64_t k = 0; k < n_touched; ++k)
    {
        const int32_t c = touched[k];
        const double v = fabs(column[c].value);
        if (v <= cancellation * column[c].magnitude)
            clear(column, c);
        else
        {
            remainder = pf_max(remainder, v);
            touched[left++] = c;
        }
    }
    e->work = work + n_touched;
    e->n_touched = left;
    b->by.count = b->factor.count = eliminations;
    *largest = most;
    return remainder;
}

/* Basis row t enters the backward solve with coefficient v. */
static inline void seed(Coefficient *g, Set *pending, int32_t m, int32_t t, double v)
{
    g[t].value += v;
    g[t].magnitude += fabs(v);
    set_insert(pending, m - 1 - t);
}

/* Row r is dependent: the sum of f basis_t over its eliminations. The backward
 * solve writes each basis row with a coefficient in terms of its source row and
 * the basis rows before it, last row first, and proposes the drop. A basis row is
 * seeded only by later ones, so each is taken once: the proof has at most as many
 * rows as the basis. */
static void propose(Elimination *e, int32_t r)
{
    const Remaining *s = e->s;
    const Basis *b = &e->basis;
    if (pf_int_reserve(&e->proof_row, b->count) != PF_OK ||
        pf_dbl_reserve(&e->proof_weight, b->count) != PF_OK)
    {
        e->failed = true;
        return;
    }
    const double cancellation = e->ws->nm.cancellation;
    const int32_t m = s->m;
    const int32_t *const row = s->row;
    const int64_t *const start = s->start;
    const int32_t *const source = b->source;
    const double *const scale = b->scale;
    const int64_t *const step = b->step;
    const int32_t *const by = b->by.data;
    const double *const factor = b->factor.data;
    Coefficient *const g = e->g;
    int32_t *const proof_row = e->proof_row.data;
    double *const proof_weight = e->proof_weight.data;
    Set pending = e->pending;
    int64_t proofs = 0, work = e->work;
    for (int64_t q = step[b->count]; q < b->by.count; ++q)
        seed(g, &pending, m, by[q], factor[q]);
    while (!set_empty(&pending))
    {
        const int32_t t = m - 1 - set_pop(&pending);
        const Coefficient c = g[t];
        g[t] = (Coefficient){0.0, 0.0};
        if (fabs(c.value) <= cancellation * c.magnitude) continue;
        const double w = c.value * scale[t];
        const int32_t from = source[t];
        proof_row[proofs] = row[from];
        proof_weight[proofs++] = w;
        for (int64_t q = step[t]; q < step[t + 1]; ++q)
            seed(g, &pending, m, by[q], -w * factor[q]);
        work += step[t + 1] - step[t] + start[from + 1] - start[from];
    }
    e->work = work;
    e->proof_row.count = e->proof_weight.count = proofs;
    const PfCombination proof = {(int32_t) proofs, proof_row, proof_weight};
    pf_plan_drop_row(e->plans, row[r], PF_DROP_DEPENDENT, &proof);
}

/* Whether column c makes a better pivot than column p (-1: none); number gives
 * the workspace's column of each. */
static inline bool better(const Column *column, const int32_t *number, int32_t c,
                          int32_t p)
{
    if (p < 0) return true;
    const Column *a = &column[c], *b = &column[p];
    if (a->rows != b->rows) return a->rows < b->rows;
    const double x = fabs(a->value), y = fabs(b->value);
    return x > y || (!(x < y) && number[c] < number[p]);
}

/* Row r is independent: its remainder joins the basis, scaled to a pivot of 1.
 * Returns false when the basis would hold more than limit entries and factors. */
static bool keep(Elimination *e, int32_t r, double remainder, int64_t limit)
{
    Basis *b = &e->basis;
    Column *const column = e->column;
    const int32_t *const touched = e->touched;
    const int32_t *const number = e->s->column;
    const int64_t n_touched = e->n_touched;
    const int64_t entries = b->col.count + n_touched - 1;
    if (entries + b->by.count > limit) return false;
    int32_t p = -1;
    for (int64_t k = 0; k < n_touched; ++k)
    {
        const int32_t c = touched[k];
        if (fabs(column[c].value) >= PIVOT_THRESHOLD * remainder &&
            better(column, number, c, p))
            p = c;
    }
    if (pf_int_reserve(&b->col, entries) != PF_OK ||
        pf_dbl_reserve(&b->val, entries) != PF_OK)
    {
        e->failed = true;
        return false;
    }
    int32_t *const basis_col = b->col.data;
    double *const basis_val = b->val.data;
    int64_t at = b->col.count;
    const double scale = 1.0 / column[p].value;
    for (int64_t k = 0; k < n_touched; ++k)
    {
        const int32_t c = touched[k];
        if (c == p) continue;
        basis_col[at] = c;
        basis_val[at++] = column[c].value * scale;
        column[c].rows += BASIS_WEIGHT;
    }
    b->col.count = b->val.count = at;
    const int32_t t = b->count++;
    b->source[t] = r;
    b->pivot[t] = p;
    b->scale[t] = scale;
    b->entry[t + 1] = at;
    b->step[t + 1] = b->by.count;
    column[p].pivot_of = t;
    e->work += n_touched;
    return true;
}

/* Reduces the rows row[0, count) of a component, in this order, until a budget runs
 * out. */
static void component(Elimination *e, const int32_t *row, int32_t count)
{
    const Remaining *s = e->s;
    Basis *b = &e->basis;
    const int64_t *const start = s->start;
    int64_t nonzeros = 0;
    for (int32_t k = 0; k < count; ++k)
        nonzeros += start[row[k] + 1] - start[row[k]];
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
        Column *const column = e->column;
        const int32_t *const touched = e->touched;
        for (int64_t q = 0, n = e->n_touched; q < n; ++q) clear(column, touched[q]);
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
