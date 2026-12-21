/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Elimination (design §8, EXHAUSTIVE): proposes sp_eliminate(j, i, 0) for pairs of
 * an equality row i and a substitutable column x_j of it whose substitution does
 * not grow nnz(A) + nnz(Q) + nnz(G). When x_j is implied free (sp_implied_free) the
 * row goes; otherwise the bounds that its rows do not imply stay as sides of what
 * is left of the row, a bound row, which the count keeps. The pivot passes the
 * shared test of sp_substitution_pivot against the row (size, growth, the Hessian)
 * and reaches nm.pivot of the largest entry of column j. The primitive checks all
 * of it again at commit, with the exact fill. The rows of G that hold x_j receive
 * the row as its other rows of A do (design §7): they count in the fill, the tiny
 * entries and the footprint.
 *
 * With fill (design §8, *Elimination with fill*): the interior-point preset runs
 * the rule a second time, at STALLED, after block elimination, as
 * elimination_with_fill, with elimination's candidates, memo and state
 * (sp_rule_shares). There a pair whose row goes, of a column free as the solver
 * would see it (no finite bound in the input, in no cone and no row of G), may grow
 * the problem by up to elimination_fill times the entries of the row, as long as
 * the problem stays within 1 + elimination_fill_budget times the input's nnz(A) +
 * nnz(Q) + nnz(G), and writes no entry below elimination_fill_tiny (1e-2) of its
 * row's largest instead of nm.tiny. Its plan carries the growth it counted as its
 * fill limit; the budget left in a run is the room less the growth of its choices
 * so far. A refusal for the budget alone is, like one through Q, not remembered.
 *
 * One state for both rates. A run screens a column once for both: the pairs of an
 * implied-free column that earns the allowance are kept for the run with fill
 * (keep_filling) with the column's generation, and elimination's count of such a
 * pair also tests the smaller entries the allowance refuses and keeps its fill with
 * the pair (counted_fill). The run with fill screens its own candidates and
 * proposes elimination's free pivots first; when there are none, it takes the
 * pairs kept since it last ran whose column was not screened again since, in the
 * order of a pass (fill_pairs), and counts only those no run has counted. The memo
 * keeps elimination's refusals (MEMO_REFUSED, MEMO_BOUNDED) and the one with the
 * allowance (MEMO_FILL) apart. While pairs are kept, the state names STALLED as a
 * level with work (SpRuleState.work): the schedule runs the rule with fill there
 * without candidates, elimination's run at EXHAUSTIVE having taken the changes.
 * Bound rows are left to elimination's runs.
 *
 * What a pair depends on. Its count of fill in A and G and its test of tiny entries
 * depend on the coefficients of row i and of the other rows of x_j, in A and in G,
 * and on |Q_j|: they change only when one of these lines changes its entries or Q_j
 * its length (`alters`: sizes, coefficients and sides of rows, coefficients of
 * rows of G, sizes and locks of columns).
 * The credit of the row, removed or kept, depends on implied freeness, that is on
 * the activities of the rows of x_j and on the bounds of x_j. The rule keeps, per
 * column, a memo of what the coefficients alone settle (design §2, principle 6):
 * MEMO_REFUSED, no row passes the pivot test, or its pairs grow the problem even
 * with the row removed or write a tiny entry; MEMO_BOUNDED, they grow it with the
 * row kept but not removed. A run first clears the memo of the columns of the
 * altered lines. A refused column is then skipped until its lines change; a bounded
 * one is counted again only once it is implied free. Activities that move, which
 * propagation makes everywhere, cost a look at each candidate column and nothing
 * more. The fill in Q depends on the entries of Q in the columns of row i, which
 * are not lines of the column: a pair refused there is not remembered.
 *
 * Candidates are the columns that changed and the columns of the rows that
 * changed, screened in index order: a column of two entries or more in an equality
 * row of three or more, with each row whose pivot passes. Rows of two entries and
 * columns of one belong to the doubleton and singleton rules (FAST), but for a
 * column of one entry whose pivot only sp_unreceived_pivot admits and that has a
 * bound (sp_clipped_singleton): its pair, a bound row, waits as the others do,
 * since one of the columns that hold the row's weight may pivot on the equality
 * first, and comes after every other pair of its run, since it saves its entry
 * and no more, the least any pair saves. A column enters
 * its best SP_ELIMINATION_TRIES pairs. When dependent equality rows are removed
 * (the interior-point preset), a bound row is made only of a row that the
 * dependent-row rule peels, one with a column in no other equality row: such a row
 * is in no vanishing combination of equalities, while another could be one and, as
 * a bound row, would no longer go (nursesched-sprint02 grew by 2,560 nonzeros that
 * way). Either way the other rows keep their dependences: they absorb multiples
 * of the row, and the coefficient of x_j vanishes in any combination of them.
 *
 * Bound rows wait. The pairs of an implied-free column are proposed in the run
 * that screens them; those of another column wait, in the rule's state, for a run
 * that proposes no free pivot, and are proposed then if their column was not
 * screened again since. A row kept now could be removed later by a column that the
 * eliminations around it make implied free (QSCAGR7 grew by 2 nonzeros that way),
 * and a bound row takes only rows and columns that no removed row wants
 * (interleaved by count, CONT-300 lost 296 nonzeros).
 *
 * Order. Markowitz: (|row i| - 1)(|col j| - 1 + |G_j|) + (|row i| - 1) |Q_j|, the
 * rows of G of x_j counted with its other rows; then the columns outside Q and R,
 * then the larger pivot relative to its row (order_key);
 * then the lower column, and the order of the rows within it. A stable radix sort
 * of the keys gives it.
 *
 * Loose pivots. A pivot of a column of the Hessian whose spread squared exceeds
 * nm.growth is loose: only nm.hessian_growth, a bound of the preset (400 for the
 * interior point), admits it. A column enters its best pairs among the others; its
 * loose ones follow one by one, each at its place in the order, once every pair of
 * the column that entered is refused, and a column is remembered refused only once
 * they are too. Ranked with the others, loose pivots took a column's places from
 * the pair that does (QSEBA: five rows whose pivot is a ninth of their largest entry
 * came first by count, and the one row that does came sixth; 599 nonzeros became
 * 682). Letting every pair of a column follow so, loose or not, changed the order
 * on models without loose pivots and grew some (QSCFXM2, first order, by 53).
 *
 * Selection. In that order, a row is tried at most SP_ELIMINATION_TRIES times per
 * run, and a row or a column pivots once at most. A pair is counted as
 * the primitive counts it: entry by entry through sp_combine in A, less the entries
 * of Q_j and the credit of its row, then the update of Q by the primitive's own
 * walk (sp_quad_fill). A pair that fails is passed over, and its row and column
 * stay free for their next pairs. A pair that passes and ties with its column's
 * next pair (the same key) is compared with it by count, when no other pair of the
 * pass wants either row (select_pivots). The footprint of a plan, the lines its
 * commit writes, is the rows of x_j (in A and in G), the columns of row i and of Q_j
 * (their lines of A', G' and Q, costs and locks) and the rows of R that hold x_j. A
 * plan's batch is
 * one more than the latest batch of any line of its footprint (level scheduling,
 * design §12.6); plans go out batch by batch. A plan of a later batch was counted
 * on rows an earlier batch may rewrite, and rejects itself at commit if it no
 * longer holds: half do on grid models (CONT-300, QPLIB_8500), at the cost of one
 * count each, and none elsewhere. Holding them back instead, with or without their
 * lines, lost reductions (design §8).
 *
 * On a pool (design §12.7). A run that screens many columns screens them in parts
 * (screen_on), and a pass of many pairs has its pairs counted ahead, a window at a
 * time, by the workers (measure_ahead); the selection then takes each count from
 * its measure, in its order, and decides as it would without a pool, so that the
 * plans are the same, in the same order, for every number of threads. The parts
 * read rows that read_rows read for all of them, and write only what is their
 * columns' or their own; each worker counts with its own scratch. The pairs are
 * sorted in parts (sp_pool_sort). Below the size gate there is no pool, and the
 * run is serial as before.
 *
 * Work. A run costs what it reads, not the size of the problem: its scratch is kept
 * from run to run, and it clears what it set. Counting a pair reads row i and
 * either the rows of x_j or the columns of row i, whichever reads less (by_columns):
 * read by rows, a row of length L is read once for each of its L columns that is
 * counted, which on PushT NON 100, after elimination with fill, read 328 million
 * entries where the columns read 61 million (the count is the same). Committing it
 * costs about |row i| + |row r| for each other row r of x_j, in A and in G, and, in
 * Q, (|row i| - 1)(|row i| - 1 + |Q_j|). A run spends up to elimination_work times
 * nnz(A) + nnz(Q) + nnz(G) on both, the count reckoned as read by rows, and a pass
 * ends sooner once its counts stop finding pivots (select_pivots); the pairs beyond
 * wait until they change again. */

#include "schedule/rule.h"

#include <assert.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* Pairs kept per column, and tried per row and per column, in one run. */
#define SP_ELIMINATION_TRIES 2

/* A pass of the selection ends once it has made, since its last choice or its
 * start, more counts than this, and more than it made up to that choice (dry). */
#define SP_ELIMINATION_DRY 65536

enum
{
    MEMO_REFUSED = 1, /* grows the problem, or writes a tiny entry, row removed */
    MEMO_BOUNDED = 2, /* grows the problem with the row kept, not removed */
    MEMO_PLAIN = 3,   /* the bits of the two above: elimination's own */
    MEMO_FILL = 4     /* refused with the allowance too (design §8, with fill) */
};

enum
{
    SEEN = 1,         /* a candidate column, or a row read, in this run */
    USED = 2,         /* a row or column that is the pivot of a plan */
    ONE_EQUALITY = 4, /* a column in one equality row or none */
    EQUALITIES = 8,   /* a column in two equality rows or more */
    PEEL_KNOWN = 4,   /* a row whose peelable() is known */
    PEELS = 8,        /* a row that the dependent-row rule peels */
    TRY = 16,         /* bits 4 and 5 count the pairs of a row tried */
    WANTED = 64,      /* bits 6 and 7 count the pairs of the pass on a row, to 2 */
    REFUSING = 16     /* a column with a refused pair, whose count tidy clears */
};

/* A column's pairs refused in this run; whether one was refused through the update
 * of Q or for the budget, which the memo does not follow; whether one was refused
 * only because its row stays. */
#define REFUSED_COUNT 0x3f
#define REFUSED_UNSETTLED 0x40
#define REFUSED_BOUNDED 0x80

static int32_t later(int32_t a, int32_t b)
{
    return a > b ? a : b;
}

static bool enabled(const SpOptions *o)
{
    return o->rule_elimination != 0.0;
}

/* A candidate pair. `key` orders the pairs (order_key); pairs are made column by
 * column in increasing order, so that a stable sort by key breaks the remaining
 * ties by column, then by the rank of the row within its column. */
typedef struct
{
    uint32_t key;
    int32_t row, col;
    uint8_t free;    /* x_j implied free: the row goes */
    uint8_t pairs;   /* pairs the column may enter in a run, at most 255 */
    uint8_t loose;   /* a pivot that only nm.hessian_growth admits (rank_pairs) */
    uint8_t follows; /* the column has loose pivots: its entered pairs are noted */
} Pair;

typedef struct
{
    int64_t order;
    int32_t row, col, batch, limit;
} Choice;

/* A pair of a column that is not implied free, which waits for the free pivots to
 * run out, and the generation of its column when it was screened. */
typedef struct
{
    Pair pair;
    uint32_t generation;
} Waiting;

/* A pair of a column that earns the allowance, for the run with fill, as its
 * column was screened in generation `generation`, and its count, once a run has
 * made it: its fill (fill_of), or that it writes an entry below the smallest the
 * allowance admits. */
enum
{
    UNCOUNTED = 0,
    COUNTED = 1,
    COUNTED_TINY = 2
};

typedef struct Filling
{
    Pair pair;
    uint32_t generation;
    uint8_t counted;
    int64_t fill;
} Filling;

/* What row r has in common with row i of a pair (i, j) when it takes `scale`
 * times row i: the entries of row i other than x_j that it holds, those of them
 * that cancel, the smallest and the largest |entry| the others become, the latter
 * with the largest of row r itself. */
typedef struct
{
    int64_t shared, zeros;
    double smallest, largest, scale;
} Meet;

/* The entries of the lines that cross a line, the columns of a row or the rows of a
 * column, as of run `run`: the workspace does not change within a run. */
typedef struct
{
    int64_t entries;
    uint32_t run;
} Reach;

/* The scratch of a count (fill_of, quad_fill), zero between counts: position maps
 * over the columns, which hold row i while it is marked, and over the rows, which
 * hold the other rows of x_j while their meetings are gathered through the columns
 * of row i; the meetings, by place in column j; the map of the count of Q, all -1,
 * made when a count first walks Q. The rule has its own; with a pool each worker
 * has one more (Scan.workers), which it alone uses while it measures (design
 * §12.7). */
typedef struct
{
    int32_t *at_col;    /* per column: 1 + its offset in row i, 0 when not in it */
    int32_t *at_row;    /* per row: 1 + its place in column j, 0 when not gathered */
    int64_t cols, rows; /* covered */
    const double *vals; /* the entries of the row marked */
    double pivot;       /* its entry in column j */
    Meet *meet;         /* per place in column j: its row's meeting with row i */
    int64_t meet_capacity;
    int32_t *map;         /* per column, -1: the position map of the count of Q */
    int64_t map_capacity; /* made when a count first walks Q (quad_fill) */
    SpQuadScratch quad;
    bool cached; /* the rule's own: it reads rows as it goes (read_row) and caches
                    reaches per run (by_columns); a worker's rows are read */
} Counter;

/* A pair's counts as count_pair takes them (measure): made ahead of the selection
 * by a worker (measure_ahead), or by the rule when the selection reaches the pair.
 * fill_of's count under the thresholds of the pass, and quad_fill's under the
 * largest credit the pair can have. */
enum
{
    FILL_MADE = 1,
    QUAD_MADE = 2
};

typedef struct
{
    int64_t fill, quadratic;
    double work, quad_work; /* what each adds to the work of the run */
    int64_t len, most;      /* |row i|, and the allowance of the pair */
    struct Filling *kept;   /* the pair kept for the run with fill, or NULL */
    uint8_t made;           /* FILL_MADE, QUAD_MADE */
    uint8_t lowered;        /* the count wrote an entry below fill_tiny */
} Measure;

/* What a part of a parallel screen proposes, in the order a serial screen would:
 * its pairs, its waiting pairs and its pairs for the run with fill (screen_on). */
typedef struct
{
    Pair *pairs;
    Waiting *waiting;
    Filling *fills;
    int64_t n_pairs, n_waiting, n_fills;
    int64_t pair_capacity, waiting_capacity, fill_capacity;
    bool failed;
} Part;

/* The scratch of the rule, kept from run to run (SpRuleState) so that a run costs
 * what it reads: rows up to row_capacity >= ws->m, columns up to col_capacity >=
 * ws->n. Between runs the flags, the counts of refusals and the levels are clear
 * and the counter's maps are zero (its map of Q all -1); a run clears what it set
 * (tidy): the lines it flagged and the footprints of its choices. largest[i] and
 * sum[i] hold once row i has SEEN in the run, or for every row once read_rows read
 * them all (rows_read). */
typedef struct
{
    SpRuleState base;
    const SpWorkspace *ws;
    SpPool *pool;  /* the workspace's, or NULL */
    uint8_t *memo; /* the rule's, per column, from run to run */
    bool peel;     /* bound rows only through rows that dependent rows peel */
    bool rows_read; /* largest and sum hold for every row in this run */
    uint8_t *peels; /* per row, once read_peels read them: PEELS or 0 */
    int64_t peel_capacity;
    bool peels_read; /* peels holds for every equality row in this run */
    int64_t row_capacity, col_capacity, factor_capacity, affine_capacity;
    uint8_t *row_flag, *col_flag, *refused;
    int32_t *flagged_rows, *flagged_cols; /* the lines flagged in this run */
    int64_t n_flagged_rows, n_flagged_cols;
    double *largest, *sum; /* per row: its largest |entry| and its sum of them */
    int32_t *row_level, *col_level, *factor_level, *affine_level; /* latest batch */
    Counter own;                  /* the rule's counter */
    Reach *row_reach, *col_reach; /* per line, for by_columns of the own counter */
    Counter *workers;             /* [n_workers]: worker k's */
    int32_t n_workers;
    Part *parts; /* of a parallel screen */
    int32_t n_parts;
    Measure *measures; /* the pairs [ahead_from, ahead_to) of the pass, measured */
    int64_t measure_capacity, ahead_from, ahead_to;
    /* The window of the next measures ahead, and of the last one the pairs
     * measured and those the selection counted from their measures. */
    int64_t ahead_window, ahead_made, ahead_used;
    int32_t *list;        /* the candidate columns */
    uint32_t *generation; /* per column: how often it was screened */
    Waiting *waiting;     /* the bound rows that wait, from run to run */
    int64_t n_waiting, waiting_capacity;
    double work;         /* spent in this run */
    int64_t order;       /* the choices made in this run */
    uint32_t run;        /* this run, from 1 */
    uint32_t *tried_run; /* per column: the run that `tried` and `last` hold */
    uint8_t *tried;      /* per column: its pairs entered in this run */
    Pair *last;          /* per column: the last of them in order */
    /* With fill (design §8): the nonzeros a removed row of a column that earns the
     * allowance may add per entry, 0 when the run with fill is off and no column
     * earns it; the smallest entry a pair counted with the allowance may write,
     * relative to the largest of its row; whether the pass counts with it; what
     * this run has left of the budget. */
    double rate, fill_tiny, room;
    bool allow;
    Filling *fills; /* the pairs for the run with fill, from run to run */
    int64_t n_fills, fill_capacity;
    int32_t *fill_at; /* per column that earns: its first pair in `fills` */
    int64_t fill_at_capacity;
    Pair *pairs; /* the pairs of a pass, in order */
    int64_t n_pairs, pair_capacity;
    Pair *sorted; /* the other array of their sort (sort_pairs_by) */
    int64_t sorted_capacity;
    Pair *next; /* a heap of the further pairs of columns whose pairs were refused */
    int64_t n_next, next_capacity;
    Choice *choices;
    int64_t n_choices, choice_capacity;
} Scan;

static void counter_free(Counter *c)
{
    free(c->at_col);
    free(c->at_row);
    free(c->meet);
    free(c->map);
    sp_quad_scratch_free(&c->quad);
}

static void release(SpRuleState *state)
{
    Scan *s = (Scan *) state;
    free(s->row_flag);
    free(s->col_flag);
    free(s->refused);
    free(s->flagged_rows);
    free(s->flagged_cols);
    free(s->largest);
    free(s->sum);
    free(s->row_level);
    free(s->col_level);
    free(s->factor_level);
    free(s->affine_level);
    counter_free(&s->own);
    for (int32_t k = 0; k < s->n_workers; ++k) counter_free(&s->workers[k]);
    free(s->workers);
    for (int32_t k = 0; k < s->n_parts; ++k)
    {
        free(s->parts[k].pairs);
        free(s->parts[k].waiting);
        free(s->parts[k].fills);
    }
    free(s->parts);
    free(s->measures);
    free(s->peels);
    free(s->row_reach);
    free(s->col_reach);
    free(s->list);
    free(s->tried_run);
    free(s->tried);
    free(s->last);
    free(s->generation);
    free(s->waiting);
    free(s->fills);
    free(s->fill_at);
    free(s->pairs);
    free(s->sorted);
    free(s->next);
    free(s->choices);
    free(s);
}

/* Widens an array of `count` elements of `size` bytes to `wider`, the new bytes set
 * to `fill`, or left as they come with a negative `fill`. A new array of zeros
 * comes from calloc, whose pages the system zeroes when they are first touched:
 * the scratch that a run does not touch costs nothing. */
static bool widen(void **array, int64_t count, int64_t wider, size_t size, int fill)
{
    if (!*array && fill == 0)
    {
        *array = calloc((size_t) wider, size);
        return *array != NULL;
    }
    char *p = realloc(*array, (size_t) wider * size);
    if (!p) return false;
    if (fill >= 0)
        memset(p + (size_t) count * size, fill, (size_t) (wider - count) * size);
    *array = p;
    return true;
}

/* Widens a counter's position maps to the lines of the workspace. */
static bool counter_fit(Counter *c, const SpWorkspace *ws)
{
    const int64_t m = ws->m > 0 ? ws->m : 1, n = ws->n > 0 ? ws->n : 1;
    if (m > c->rows)
    {
        if (!widen((void **) &c->at_row, c->rows, m, sizeof(int32_t), 0))
            return false;
        c->rows = m;
    }
    if (n > c->cols)
    {
        if (!widen((void **) &c->at_col, c->cols, n, sizeof(int32_t), 0))
            return false;
        c->cols = n;
    }
    return true;
}

/* Widens the scratch to the lines of the workspace. */
static bool fit(Scan *s, const SpWorkspace *ws)
{
    const int64_t m = ws->m > 0 ? ws->m : 1, n = ws->n > 0 ? ws->n : 1;
    const int64_t r = ws->R.rows > 0 ? ws->R.rows : 1, rows = s->row_capacity;
    s->own.cached = true;
    if (!counter_fit(&s->own, ws)) return false;
    if (m > rows)
    {
        if (!widen((void **) &s->row_flag, rows, m, 1, 0) ||
            !widen((void **) &s->flagged_rows, rows, m, sizeof(int32_t), -1) ||
            !widen((void **) &s->largest, rows, m, sizeof(double), -1) ||
            !widen((void **) &s->sum, rows, m, sizeof(double), -1) ||
            !widen((void **) &s->row_level, rows, m, sizeof(int32_t), 0) ||
            !widen((void **) &s->row_reach, rows, m, sizeof(Reach), 0))
            return false;
        s->row_capacity = m;
    }
    const int64_t cols = s->col_capacity;
    if (n > cols)
    {
        if (!widen((void **) &s->col_flag, cols, n, 1, 0) ||
            !widen((void **) &s->refused, cols, n, 1, 0) ||
            !widen((void **) &s->flagged_cols, cols, n, sizeof(int32_t), -1) ||
            !widen((void **) &s->col_level, cols, n, sizeof(int32_t), 0) ||
            !widen((void **) &s->list, cols, n, sizeof(int32_t), -1) ||
            !widen((void **) &s->generation, cols, n, sizeof(uint32_t), 0) ||
            !widen((void **) &s->tried_run, cols, n, sizeof(uint32_t), 0) ||
            !widen((void **) &s->col_reach, cols, n, sizeof(Reach), 0) ||
            !widen((void **) &s->tried, cols, n, 1, 0) ||
            !widen((void **) &s->last, cols, n, sizeof(Pair), -1))
            return false;
        s->col_capacity = n;
    }
    if (s->rate > 0.0 && n > s->fill_at_capacity)
    {
        if (!widen((void **) &s->fill_at, s->fill_at_capacity, n, sizeof(int32_t),
                   -1))
            return false;
        s->fill_at_capacity = n;
    }
    if (r > s->factor_capacity)
    {
        if (!widen((void **) &s->factor_level, s->factor_capacity, r,
                   sizeof(int32_t), 0))
            return false;
        s->factor_capacity = r;
    }
    const int64_t g = ws->G.rows > 0 ? ws->G.rows : 1;
    if (g > s->affine_capacity)
    {
        if (!widen((void **) &s->affine_level, s->affine_capacity, g,
                   sizeof(int32_t), 0))
            return false;
        s->affine_capacity = g;
    }
    return true;
}

/* nnz(A) + nnz(Q) + nnz(G) of the input, with both triangles of Q, as the
 * workspace keeps them. */
static double input_size(const SpModel *in)
{
    int64_t q = 2 * in->Q.nnz;
    for (int32_t r = 0; r < in->Q.rows; ++r)
        for (int64_t k = in->Q.row_start[r]; k < in->Q.row_start[r + 1]; ++k)
            q -= in->Q.col[k] == r;
    return (double) (in->A.nnz + q + in->G.nnz);
}

static bool enabled_with_fill(const SpOptions *o);
extern const SpRule sp_rule_elimination_with_fill;

/* Starts a pass of the run: the stamps of `tried` and of the reaches move on. */
static void next_pass(Scan *s)
{
    if (++s->run == 0) /* the stamps wrap */
    {
        memset(s->tried_run, 0, (size_t) s->col_capacity * sizeof(uint32_t));
        memset(s->row_reach, 0, (size_t) s->row_capacity * sizeof(Reach));
        memset(s->col_reach, 0, (size_t) s->col_capacity * sizeof(Reach));
        s->run = 1;
    }
}

/* The rule's scratch for this run, the one kept or a new one, for the run with
 * fill or not; NULL when memory runs out. The rate is the preset's whenever the
 * run with fill is on, so that every run screens for it. */
static Scan *open_scan(const SpContext *ctx, bool with_fill)
{
    Scan *s = ctx->state ? (Scan *) *ctx->state : NULL;
    if (!s)
    {
        s = calloc(1, sizeof(Scan));
        if (!s) return NULL;
        s->base.release = release;
        if (ctx->state) *ctx->state = &s->base;
    }
    const SpOptions *o = ctx->options;
    s->rate = enabled_with_fill(o) ? o->elimination_fill : 0.0;
    if (!fit(s, ctx->ws) || !(s->memo = sp_rule_memo(ctx))) return NULL;
    s->ws = ctx->ws;
    s->pool = ctx->ws->pool;
    s->rows_read = s->peels_read = false;
    s->peel = o->remove_dependent_rows != 0.0;
    s->fill_tiny = sp_max(ctx->ws->nm.tiny, o->elimination_fill_tiny);
    s->room = with_fill
                  ? (1.0 + o->elimination_fill_budget) * input_size(ctx->ws->input) -
                        (double) (ctx->ws->A.nnz + ctx->ws->Q.nnz + ctx->ws->G.nnz)
                  : 0.0;
    s->allow = false;
    s->n_pairs = s->n_choices = 0;
    s->work = 0.0;
    s->order = 0;
    next_pass(s);
    return s;
}

/* Sets the flag of row i or column j, listing the line when its flag was clear. */
static void set_row(Scan *s, int32_t i, unsigned flag)
{
    if (!s->row_flag[i]) s->flagged_rows[s->n_flagged_rows++] = i;
    s->row_flag[i] = (uint8_t) flag;
}

static void set_col(Scan *s, int32_t j, unsigned flag)
{
    if (!s->col_flag[j]) s->flagged_cols[s->n_flagged_cols++] = j;
    s->col_flag[j] = (uint8_t) flag;
}

/* Counts a try of row i; false once it has had its tries. */
static bool try_row(Scan *s, int32_t i)
{
    if (((s->row_flag[i] / TRY) & 3) >= SP_ELIMINATION_TRIES) return false;
    set_row(s, i, s->row_flag[i] + TRY);
    return true;
}

/* Clears the memo of the altered columns and of the columns of the altered rows,
 * of A and of G: what their coefficients settled may no longer hold. A memo not
 * made yet holds nothing. */
static void forget(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    uint8_t *memo = ctx->memo ? *ctx->memo : NULL;
    if (!memo) return;
    for (int64_t k = 0; k < ctx->n_altered_cols; ++k) memo[ctx->altered_cols[k]] = 0;
    for (int64_t k = 0; k < ctx->n_altered_rows; ++k)
    {
        const int32_t i = ctx->altered_rows[k];
        if (!sp_ws_row_live(ws, i)) continue;
        const int32_t *cols = sp_matrix_cols(&ws->A, i);
        for (int64_t q = 0; q < sp_ws_row_len(ws, i); ++q) memo[cols[q]] = 0;
    }
    for (int64_t k = 0; k < ctx->n_altered_affine_rows; ++k)
    {
        const int32_t t = ctx->altered_affine_rows[k];
        if (!sp_ws_affine_live(ws, t)) continue;
        const int32_t *cols = sp_matrix_cols(&ws->G, t);
        for (int64_t q = 0; q < sp_ws_affine_len(ws, t); ++q) memo[cols[q]] = 0;
    }
}

/* Row i's largest |entry| and the sum of them, in the order sp_substitute's own
 * pivot test sums them. */
static inline void row_extremes(const Scan *s, int32_t i)
{
    const double *vals = sp_matrix_vals(&s->ws->A, i);
    double largest = 0.0, sum = 0.0;
    for (int64_t k = 0; k < sp_ws_row_len(s->ws, i); ++k)
    {
        largest = sp_max(largest, fabs(vals[k]));
        sum += fabs(vals[k]);
    }
    s->largest[i] = largest;
    s->sum[i] = sum;
}

/* Reads row i once per run (row_extremes). The parts of a run on the pool do not
 * call it: read_rows read every row for them. */
static inline void read_row(Scan *s, int32_t i)
{
    if (s->row_flag[i] & SEEN) return;
    set_row(s, i, s->row_flag[i] | SEEN);
    row_extremes(s, i);
}

static void read_range(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Scan *s = context;
    for (int64_t i = begin; i < end; ++i) row_extremes(s, (int32_t) i);
}

/* Whether column k is in two equality rows or more. */
static bool in_equalities(const SpWorkspace *ws, int32_t k)
{
    const int32_t *rows = sp_matrix_cols(&ws->AT, k);
    int64_t count = 0;
    for (int64_t p = 0; p < sp_ws_col_len(ws, k) && count < 2; ++p)
        count += (ws->row_tag[rows[p]] & SP_ROW_EQ) != 0;
    return count > 1;
}

/* Whether one of row i's columns is in no other equality row (in_equalities). */
static bool peels_row(const SpWorkspace *ws, int32_t i)
{
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    bool peels = false;
    for (int64_t q = 0; q < sp_ws_row_len(ws, i) && !peels; ++q)
        peels = !in_equalities(ws, cols[q]);
    return peels;
}

static void peel_range(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Scan *s = context;
    for (int64_t i = begin; i < end; ++i)
        s->peels[i] =
            (s->ws->row_tag[i] & SP_ROW_EQ) && peels_row(s->ws, (int32_t) i) ? PEELS
                                                                             : 0;
}

/* Rows weigh as much as about four entries (read_rows). */
static int64_t row_weight(const void *data, int64_t i)
{
    (void) data;
    return 4 * i;
}

/* Reads every row on the pool, each part its own rows, for the parts of a run that
 * read rows (screen_on, measure_ahead), once per run. A row read again later, by
 * read_row, is read the same. */
static void read_rows(Scan *s)
{
    if (s->rows_read) return;
    SpRanges ranges;
    sp_pool_ranges(s->pool, &ranges, s->ws->m, row_weight, NULL, 0);
    sp_pool_for(s->pool, &ranges, read_range, s);
    s->rows_read = true;
}

/* Finds on the pool, each part for its own rows, which equality rows the
 * dependent-row rule peels (peels_row), for the parts of a parallel screen, once
 * per run; false when memory runs out. */
static bool read_peels(Scan *s)
{
    if (s->peels_read) return true;
    const int64_t m = s->ws->m > 0 ? s->ws->m : 1;
    if (m > s->peel_capacity)
    {
        uint8_t *grown = realloc(s->peels, (size_t) m);
        if (!grown) return false;
        s->peels = grown;
        s->peel_capacity = m;
    }
    SpRanges ranges;
    sp_pool_ranges(s->pool, &ranges, s->ws->m, row_weight, NULL, 0);
    sp_pool_for(s->pool, &ranges, peel_range, s);
    s->peels_read = true;
    return true;
}

/* in_equalities, counted once per run. */
static bool shared_column(Scan *s, int32_t k)
{
    if (s->col_flag[k] & (ONE_EQUALITY | EQUALITIES))
        return (s->col_flag[k] & EQUALITIES) != 0;
    const bool shared = in_equalities(s->ws, k);
    set_col(s, k, s->col_flag[k] | (shared ? EQUALITIES : ONE_EQUALITY));
    return shared;
}

/* Whether the dependent-row rule peels row i, an equality: one of its columns is in
 * no other equality row, so row i is in no vanishing combination of equalities.
 * Known once per run; for a part of a parallel screen (`part`), which writes no
 * flag, from read_peels. */
static bool peelable(Scan *s, const Part *part, int32_t i)
{
    if (part) return s->peels[i] != 0;
    if (s->row_flag[i] & PEEL_KNOWN) return (s->row_flag[i] & PEELS) != 0;
    bool peels = false;
    const int32_t *cols = sp_matrix_cols(&s->ws->A, i);
    for (int64_t q = 0; q < sp_ws_row_len(s->ws, i) && !peels; ++q)
        peels = !shared_column(s, cols[q]);
    set_row(s, i, s->row_flag[i] | PEEL_KNOWN | (peels ? PEELS : 0));
    return peels;
}

/* Counts a pair of the pass on row i, up to two (tied_pair). */
static inline void want(Scan *s, int32_t i)
{
    if (s->row_flag[i] / WANTED < 2) set_row(s, i, s->row_flag[i] + WANTED);
}

/* Lists a pair of the pass: in the pass, or in its part of a parallel screen, whose
 * rows are counted once the parts are put together (screen_on). */
static bool push_pair(Scan *s, Part *part, Pair pair)
{
    if (part)
    {
        if (sp_grow((void **) &part->pairs, &part->pair_capacity, part->n_pairs + 1,
                    sizeof(Pair)) != SP_OK)
            return false;
        part->pairs[part->n_pairs++] = pair;
        return true;
    }
    if (sp_grow((void **) &s->pairs, &s->pair_capacity, s->n_pairs + 1,
                sizeof(Pair)) != SP_OK)
        return false;
    s->pairs[s->n_pairs++] = pair;
    want(s, pair.row);
    return true;
}

/* Whether a waiting pair still holds as it was screened: its column was not screened
 * again since, which every change of its lines, its activities or its bounds
 * brings about. */
static bool current(const Scan *s, const Waiting *w)
{
    return s->generation[w->pair.col] == w->generation;
}

/* Puts a pair of a column that is not implied free in the waiting list, which keeps
 * the current pairs only once it outgrows twice the pairs a column may keep; or in
 * the waiting pairs of a part of a parallel screen, which the list takes as they
 * are (screen_on). Which pairs it drops changes no pass: it keeps the order of the
 * others, and a pair no longer current stays so. */
static bool postpone(Scan *s, Part *part, Pair pair)
{
    if (part)
    {
        if (sp_grow((void **) &part->waiting, &part->waiting_capacity,
                    part->n_waiting + 1, sizeof(Waiting)) != SP_OK)
            return false;
        part->waiting[part->n_waiting++] = (Waiting){pair, s->generation[pair.col]};
        return true;
    }
    if (s->n_waiting >= 2 * SP_ELIMINATION_TRIES * s->col_capacity)
    {
        int64_t kept = 0;
        for (int64_t k = 0; k < s->n_waiting; ++k)
            if (current(s, &s->waiting[k])) s->waiting[kept++] = s->waiting[k];
        s->n_waiting = kept;
    }
    if (sp_grow((void **) &s->waiting, &s->waiting_capacity, s->n_waiting + 1,
                sizeof(Waiting)) != SP_OK)
        return false;
    s->waiting[s->n_waiting++] = (Waiting){pair, s->generation[pair.col]};
    return true;
}

/* Whether sp_eliminate would accept x_j, with coefficient a, and row i, the fill
 * aside: an equality of three entries or more whose pivot test x_j passes, against
 * the row and against `largest`, the largest entry of column j. Of a column of two
 * entries or more, another row receives row i (sp_received_pivot); `single` says
 * which, once per column. */
static bool acceptable(Scan *s, const Part *part, int32_t i, int32_t j, double a,
                       double largest, bool single)
{
    const SpWorkspace *ws = s->ws;
    if (!(ws->row_tag[i] & SP_ROW_EQ) || !sp_finite(ws->row_lo[i]) ||
        sp_ws_row_len(ws, i) < 3 || fabs(a) < ws->nm.pivot * largest)
        return false;
    if (!part) read_row(s, i);
    const double others = s->sum[i] - fabs(a);
    return single ? sp_substitution_pivot(ws, j, a, s->largest[i], others)
                  : sp_received_pivot(ws, j, a, s->largest[i], others);
}

/* The order of the pairs as one key: the Markowitz count (|row i| - 1)(|col j| -
 * 1) + (|row i| - 1) |Q_j|, then the columns outside Q and R, then the larger pivot
 * relative to its row, in 8 bits. Counts beyond 2^23 compare as equal. */
static uint32_t order_key(int64_t count, bool quadratic, double ratio)
{
    const int64_t limit = ((int64_t) 1 << 23) - 1;
    const uint32_t capped = (uint32_t) (count < limit ? count : limit);
    const uint32_t steps = (uint32_t) (sp_min(ratio, 1.0) * 255.0);
    return capped << 9 | (uint32_t) quadratic << 8 | (255 - steps);
}

/* Whether pair x comes before pair y within a column: the pivots that keep the
 * Hessian within nm.growth first, then by key, then row. */
static bool before(const Pair *x, const Pair *y)
{
    if (x->loose != y->loose) return y->loose;
    return x->key < y->key || (x->key == y->key && x->row < y->row);
}

/* Puts `pair` among the `*kept` best pairs of a column so far, in order of key, of
 * which it keeps SP_ELIMINATION_TRIES. A tie of keys goes by the row of the pair
 * put in, also for a kept pair it moves down: that one passes a pair of its key
 * whose row is higher than the new pair's, whatever its own row. Ranked by their
 * own rows, CONT-101, 201 and 300 end 30, 64 and 97 nonzeros larger. */
static void keep_best(Pair *best, int *kept, Pair pair)
{
    const int32_t row = pair.row;
    for (int t = 0; t < *kept; ++t)
        if (pair.key < best[t].key || (pair.key == best[t].key && row < best[t].row))
        {
            const Pair next = best[t];
            best[t] = pair;
            pair = next;
        }
    if (*kept < SP_ELIMINATION_TRIES) best[(*kept)++] = pair;
}

/* The pairs of column j: the rows that pass the pivot test and, when x_j is not
 * implied free and bound rows must be peeled, that the dependent-row rule peels
 * (*unpeeled tells that a row was passed over so); *free, -1 when not looked at yet,
 * is looked at once a row passes the pivot test. A pivot of a column of the Hessian
 * whose spread squared exceeds nm.growth is loose: only nm.hessian_growth, a bound
 * of the preset, admits it. With `after` NULL, the best SP_ELIMINATION_TRIES pairs
 * that are not loose, or, without such a pair, the best loose ones, into `best`,
 * their number as the result; with `after`, the best loose pair after it. Each gets
 * the number of pairs the column may enter in a run: the first ones, and the loose
 * ones after them, which come one by one as those are refused (follow). One pass
 * over the rows ranks both kinds: the loose pairs are kept while no other is found,
 * and only counted once one is, as a pass over the others and then over the loose
 * ones would. */
static int rank_pairs(Scan *s, const Part *part, int32_t j, int *free,
                      const Pair *after, Pair *best, bool *unpeeled)
{
    const SpWorkspace *ws = s->ws;
    const int64_t len = sp_ws_col_len(ws, j);
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *a = sp_matrix_vals(&ws->AT, j);
    double largest = 0.0;
    for (int64_t p = 0; p < len; ++p) largest = sp_max(largest, fabs(a[p]));
    const int64_t in_q = ws->Q.rows > 0 ? sp_matrix_len(&ws->Q, j) : 0;
    /* the lines that receive row i: the other rows of x_j, in A and in G, and Q_j */
    const int64_t receiving = len - 1 + sp_ws_col_affine_len(ws, j) + in_q;
    const bool quadratic = sp_col_quadratic(ws->col_tag[j]);
    Pair ranked[2][SP_ELIMINATION_TRIES]; /* the best tight pairs, and loose ones */
    int kept[2] = {0, 0};
    int64_t found[2] = {0, 0}; /* the pairs found, tight and loose */
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t i = rows[p];
        if (!acceptable(s, part, i, j, a[p], largest, len == 1)) continue;
        if (*free < 0) *free = sp_implied_free(ws, j);
        if (!*free && s->peel && !peelable(s, part, i))
        {
            *unpeeled = true;
            continue;
        }
        const double pivot = fabs(a[p]);
        int loose = 0;
        if (quadratic)
        {
            const double spread = 1.0 + s->largest[i] / pivot;
            loose = spread * spread > ws->nm.growth;
        }
        ++found[loose];
        if (after ? !loose : (loose && found[0] > 0)) continue; /* counted only */
        const int64_t others = sp_ws_row_len(ws, i) - 1;
        /* a column of one entry saves its entry and no more, the least any pair
         * saves, and takes the row's equality: it comes last */
        const Pair pair = {len == 1 ? UINT32_MAX
                                    : order_key(others * receiving, quadratic,
                                                pivot / s->largest[i]),
                           i,
                           j,
                           (uint8_t) *free,
                           0,
                           (uint8_t) loose,
                           0};
        if (!after)
            keep_best(ranked[loose], &kept[loose], pair);
        else if (before(after, &pair) &&
                 (kept[1] == 0 || before(&pair, &ranked[1][0])))
        {
            ranked[1][0] = pair;
            kept[1] = 1;
        }
    }
    const int loose = after || found[0] == 0; /* which pairs the column enters */
    const int64_t first =
        found[0] < SP_ELIMINATION_TRIES ? found[0] : SP_ELIMINATION_TRIES;
    const int64_t total = first + found[1];
    for (int t = 0; t < kept[loose]; ++t)
    {
        best[t] = ranked[loose][t];
        best[t].pairs = (uint8_t) (total < 255 ? total : 255);
        best[t].follows = found[1] > 0;
    }
    return kept[loose];
}

/* Notes that the pairs of column j up to `pair` are entered in this run. */
static void enter(Scan *s, int32_t j, const Pair *pair)
{
    if (s->tried_run[j] != s->run)
    {
        s->tried_run[j] = s->run;
        s->tried[j] = 0;
    }
    if (s->tried[j] < UINT8_MAX) ++s->tried[j];
    if (s->tried[j] == 1 || before(&s->last[j], pair)) s->last[j] = *pair;
}

/* Whether column j, of one entry, is elimination's rather than the singleton
 * rules': its pivot is one that only sp_unreceived_pivot admits, and it has a bound
 * to keep (sp_clipped_singleton), so its pair is a bound row, which waits. */
static bool clipped_singleton(Scan *s, const Part *part, int32_t j)
{
    const SpWorkspace *ws = s->ws;
    const int32_t i = sp_matrix_cols(&ws->AT, j)[0];
    if (!(ws->row_tag[i] & SP_ROW_EQ) || !sp_unreceived_singleton(ws, j) ||
        (!sp_finite(ws->col_lo[j]) && !sp_finite(ws->col_hi[j])))
        return false; /* the row is read only for a column that may be one */
    if (!part) read_row(s, i);
    return sp_clipped_singleton(ws, j, sp_matrix_vals(&ws->AT, j)[0], s->largest[i]);
}

/* Whether column j earns the allowance of the run with fill: x_j is free as the
 * solver would see it, without bounds in the input and in no cone, direct or
 * through G. The run with fill counts no other column with the allowance: their
 * pairs are elimination's. */
static bool earns_allowance(const SpWorkspace *ws, double rate, int32_t j)
{
    const SpModel *in = ws->input;
    return rate > 0.0 && !sp_finite(in->col_lo[j]) && !sp_finite(in->col_hi[j]) &&
           !(ws->col_tag[j] & (SP_COL_IN_CONE | SP_COL_IN_G));
}

/* Whether column j passes the tests of screen that read its structure alone: it may
 * be screened further. */
static bool screenable(const SpWorkspace *ws, int32_t j)
{
    return sp_ws_col_live(ws, j) && sp_col_substitutable(ws->col_tag[j]) &&
           sp_ws_col_len(ws, j) >= 1;
}

/* Keeps a pair of a column that earns the allowance for the run with fill, with
 * the column's generation: the pairs of one screen come together, in order, from
 * fill_at[j]. Drops the pairs no longer current once the list outgrows twice the
 * pairs the columns may keep. A part of a parallel screen keeps them in its own
 * list, and fill_at is set when the parts are put together (screen_on). */
static bool keep_filling(Scan *s, Part *part, Pair pair, bool first)
{
    if (part)
    {
        if (sp_grow((void **) &part->fills, &part->fill_capacity, part->n_fills + 1,
                    sizeof(Filling)) != SP_OK)
            return false;
        part->fills[part->n_fills++] =
            (Filling){pair, s->generation[pair.col], UNCOUNTED, 0};
        return true;
    }
    if (first && s->n_fills >= 2 * SP_ELIMINATION_TRIES * s->col_capacity)
    {
        int64_t kept = 0;
        for (int64_t k = 0; k < s->n_fills; ++k)
        {
            const Filling *f = &s->fills[k];
            if (s->generation[f->pair.col] != f->generation) continue;
            if (kept == 0 || s->fills[kept - 1].pair.col != f->pair.col)
                s->fill_at[f->pair.col] = (int32_t) kept;
            s->fills[kept++] = *f;
        }
        s->n_fills = kept;
    }
    if (sp_grow((void **) &s->fills, &s->fill_capacity, s->n_fills + 1,
                sizeof(Filling)) != SP_OK)
        return false;
    if (first) s->fill_at[pair.col] = (int32_t) s->n_fills;
    s->fills[s->n_fills++] = (Filling){pair, s->generation[pair.col], UNCOUNTED, 0};
    s->base.work = SP_LEVEL_BIT(sp_rule_elimination_with_fill.level);
    return true;
}

/* The pair of the run with fill that pair (i, j) is, while its column was not
 * screened since; NULL otherwise. */
static Filling *filling(Scan *s, int32_t i, int32_t j)
{
    if (s->rate <= 0.0) return NULL;
    for (int64_t k = s->fill_at[j]; k >= 0 && k < s->n_fills; ++k)
    {
        Filling *f = &s->fills[k];
        if (f->pair.col != j || f->generation != s->generation[j]) return NULL;
        if (f->pair.row == i) return f;
    }
    return NULL;
}

/* Screens column j with each of its rows and keeps its best SP_ELIMINATION_TRIES
 * pairs, unless its memo settles it: for this run if x_j is implied free, in the
 * waiting list if not; false when memory runs out. Implied freeness is looked at
 * once a row passes the pivot test (first, for a column the memo bounds), the
 * peeling of a row only for a bound row. A column with no row that passes the pivot
 * test is refused in the memo. Its further pairs are ranked when these are refused
 * (follow). The pairs of an implied-free column that earns the allowance are kept
 * for the run with fill as well, unless the memo refuses them with it; when the
 * memo refuses the column without the allowance, they are kept for that run
 * alone. A part of a parallel screen (`part`) writes what is the column's own
 * (generation, memo, entered pairs) and its own lists, and reads the rows through
 * read_rows (screen_on). */
static bool screen(Scan *s, Part *part, int32_t j)
{
    const SpWorkspace *ws = s->ws;
    const int64_t len = sp_ws_col_len(ws, j);
    ++s->generation[j];
    const uint8_t memo = s->memo[j];
    const bool plain = (memo & MEMO_PLAIN) != MEMO_REFUSED;
    const bool earns = earns_allowance(ws, s->rate, j);
    const bool fill = earns && !(memo & MEMO_FILL);
    if ((!plain && !fill) || !screenable(ws, j) ||
        (len == 1 && !clipped_singleton(s, part, j)))
        return true;
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    bool equality = false;
    for (int64_t p = 0; p < len && !equality; ++p)
        equality =
            (ws->row_tag[rows[p]] & SP_ROW_EQ) && sp_ws_row_len(ws, rows[p]) >= 3;
    if (!equality) return true;
    int free = -1; /* not looked at yet */
    if ((memo & MEMO_PLAIN) == MEMO_BOUNDED && !(free = sp_implied_free(ws, j)))
        return true;
    Pair best[SP_ELIMINATION_TRIES];
    bool unpeeled = false;
    const int kept = rank_pairs(s, part, j, &free, NULL, best, &unpeeled);
    if (kept == 0 && !unpeeled)
        s->memo[j] = (uint8_t) (MEMO_REFUSED | (earns ? MEMO_FILL : 0));
    for (int t = 0; t < kept; ++t)
    {
        if (plain && free && best[t].follows) enter(s, j, &best[t]);
        if (plain &&
            !(free ? push_pair(s, part, best[t]) : postpone(s, part, best[t])))
            return false;
        if (fill && free && !keep_filling(s, part, best[t], t == 0)) return false;
    }
    return true;
}

/* The value a sort of the pairs orders by: the key, or the column. */
static inline uint32_t sort_value(const Pair *pair, bool by_column)
{
    return by_column ? (uint32_t) pair->col : pair->key;
}

/* Stable sort of the pairs by key, or by column: an LSD radix sort over digits of 8
 * bits, or of 16 for many pairs, between the pairs and a second array kept from run
 * to run, which trade places when the sorted pairs end in the second. The first
 * pass over the values also finds the bits in which they differ, and a digit that
 * every value shares costs no pass. */
static bool sort_pairs_by(Scan *s, bool by_column)
{
    const int64_t n = s->n_pairs;
    if (n < 2) return true;
    const int bits = n > (1 << 16) ? 16 : 8;
    const uint32_t mask = (1u << bits) - 1u;
    int64_t *count = malloc(((size_t) mask + 1) * sizeof(int64_t));
    if (!count ||
        sp_grow((void **) &s->sorted, &s->sorted_capacity, n, sizeof(Pair)) != SP_OK)
    {
        free(count);
        return false;
    }
    const uint32_t first = sort_value(&s->pairs[0], by_column);
    uint32_t differ = 0; /* the bits in which the values differ from the first */
    Pair *from = s->pairs, *to = s->sorted;
    for (int shift = 0; shift < 32; shift += bits)
    {
        if (shift > 0 && ((differ >> shift) & mask) == 0) continue;
        memset(count, 0, ((size_t) mask + 1) * sizeof(int64_t));
        for (int64_t k = 0; k < n; ++k)
        {
            const uint32_t value = sort_value(&from[k], by_column);
            ++count[(value >> shift) & mask];
            differ |= value ^ first;
        }
        if (((differ >> shift) & mask) == 0) continue;
        int64_t sum = 0;
        for (uint32_t d = 0; d <= mask; ++d)
        {
            const int64_t c = count[d];
            count[d] = sum;
            sum += c;
        }
        for (int64_t k = 0; k < n; ++k)
            to[count[(sort_value(&from[k], by_column) >> shift) & mask]++] = from[k];
        Pair *swap = from;
        from = to;
        to = swap;
    }
    free(count);
    if (from != s->pairs)
    {
        const int64_t capacity = s->pair_capacity;
        s->sorted = s->pairs;
        s->pairs = from;
        s->pair_capacity = s->sorted_capacity;
        s->sorted_capacity = capacity;
    }
    return true;
}

/* The pairs by key (sort_pairs_by); many on a pool, in parts (sp_pool_sort), which
 * gives the same stable order. */
static bool sort_pairs(Scan *s)
{
    if (!s->pool) return sort_pairs_by(s, false);
    SpRanges ranges;
    sp_pool_ranges(s->pool, &ranges, s->n_pairs, NULL, NULL, 0);
    if (ranges.parts < 2) return sort_pairs_by(s, false);
    if (sp_grow((void **) &s->sorted, &s->sorted_capacity, s->n_pairs,
                sizeof(Pair)) != SP_OK)
        return false;
    Pair *sorted = sp_pool_sort(s->pool, s->pairs, s->sorted, s->n_pairs,
                                sizeof(Pair), offsetof(Pair, key));
    if (!sorted) return false;
    if (sorted != s->pairs)
    {
        const int64_t capacity = s->pair_capacity;
        s->sorted = s->pairs;
        s->pairs = sorted;
        s->pair_capacity = s->sorted_capacity;
        s->sorted_capacity = capacity;
    }
    return true;
}

static int by_index(const void *x, const void *y)
{
    const int32_t a = *(const int32_t *) x, b = *(const int32_t *) y;
    return (a > b) - (a < b);
}

/* Marks column j a candidate and lists it, once, when it is screenable: another is
 * screened here, as screen would, by moving its generation on (cone coordinates,
 * most of the columns of the rows of a conic problem, cost no more). */
static void add_candidate(Scan *s, int32_t j, int64_t *count)
{
    if (s->col_flag[j] & SEEN) return;
    if (!screenable(s->ws, j))
    {
        ++s->generation[j];
        return;
    }
    set_col(s, j, s->col_flag[j] | SEEN);
    s->list[(*count)++] = j;
}

/* Whether every live column that can act is a candidate already, and the columns
 * of the rows that changed need not be: on the first run (design §9), or when every
 * live column changed. */
static bool every_column(const SpContext *ctx)
{
    if (ctx->first) return true;
    int64_t live = 0;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
        live += sp_ws_col_live(ctx->ws, ctx->cols[k]);
    return live >= ctx->ws->live_cols;
}

/* Whether a candidate is screenable, among the columns, and unless `every` those of
 * the rows, of A and of G. */
static bool any_screenable(const SpContext *ctx, bool every)
{
    const SpWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
        if (screenable(ws, ctx->cols[k])) return true;
    for (int64_t k = 0; k < ctx->n_rows && !every; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!sp_ws_row_live(ws, i)) continue;
        const int32_t *cols = sp_matrix_cols(&ws->A, i);
        for (int64_t q = 0; q < sp_ws_row_len(ws, i); ++q)
            if (screenable(ws, cols[q])) return true;
    }
    for (int64_t k = 0; k < ctx->n_affine_rows && !every; ++k)
    {
        const int32_t t = ctx->affine_rows[k];
        if (!sp_ws_affine_live(ws, t)) continue;
        const int32_t *cols = sp_matrix_cols(&ws->G, t);
        for (int64_t q = 0; q < sp_ws_affine_len(ws, t); ++q)
            if (screenable(ws, cols[q])) return true;
    }
    return false;
}

/* ---- The screen on a pool (design §12.7) -------------------------------- */

/* A column weighs as much as about four entries (screen_on). */
static int64_t column_weight(const void *data, int64_t k)
{
    (void) data;
    return 4 * k;
}

/* The parts of a parallel screen, cleared. */
static bool parts_for(Scan *s, int32_t parts)
{
    if (parts > s->n_parts)
    {
        Part *grown = realloc(s->parts, (size_t) parts * sizeof(Part));
        if (!grown) return false;
        memset(grown + s->n_parts, 0, (size_t) (parts - s->n_parts) * sizeof(Part));
        s->parts = grown;
        s->n_parts = parts;
    }
    for (int32_t k = 0; k < parts; ++k)
    {
        s->parts[k].n_pairs = s->parts[k].n_waiting = s->parts[k].n_fills = 0;
        s->parts[k].failed = false;
    }
    return true;
}

typedef struct
{
    Scan *s;
    const int32_t *cols; /* the columns to screen, or NULL: those of [begin, end)
                            that are marked SEEN */
    /* per part: where its pairs, waiting pairs and pairs with fill go */
    int64_t pairs[SP_POOL_MOST_PARTS], waiting[SP_POOL_MOST_PARTS],
        fills[SP_POOL_MOST_PARTS];
} ScreenRun;

static void screen_part(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    const ScreenRun *run = context;
    Scan *s = run->s;
    Part *out = &s->parts[part];
    for (int64_t k = begin; k < end && !out->failed; ++k)
    {
        const int32_t j = run->cols ? run->cols[k] : (int32_t) k;
        if (!run->cols && !(s->col_flag[j] & SEEN)) continue;
        out->failed = !screen(s, out, j);
    }
}

/* A part's lists to their places, after the lists of the parts before it, and the
 * first place of each of its columns' pairs with fill. */
static void join_part(void *context, int32_t part, int32_t worker)
{
    (void) worker;
    const ScreenRun *run = context;
    Scan *s = run->s;
    const Part *p = &s->parts[part];
    memcpy(s->pairs + run->pairs[part], p->pairs,
           (size_t) p->n_pairs * sizeof(Pair));
    memcpy(s->waiting + run->waiting[part], p->waiting,
           (size_t) p->n_waiting * sizeof(Waiting));
    memcpy(s->fills + run->fills[part], p->fills,
           (size_t) p->n_fills * sizeof(Filling));
    for (int64_t k = 0; k < p->n_fills; ++k)
        if (k == 0 || p->fills[k - 1].pair.col != p->fills[k].pair.col)
            s->fill_at[p->fills[k].pair.col] = (int32_t) (run->fills[part] + k);
}

/* Drops the waiting pairs, and the pairs with fill, that are no longer current
 * (postpone, keep_filling), before a parallel screen adds `more`. */
static void compact(Scan *s, int64_t more_waiting, int64_t more_fills)
{
    const int64_t limit = 2 * SP_ELIMINATION_TRIES * s->col_capacity;
    if (s->n_waiting + more_waiting > limit)
    {
        int64_t kept = 0;
        for (int64_t k = 0; k < s->n_waiting; ++k)
            if (current(s, &s->waiting[k])) s->waiting[kept++] = s->waiting[k];
        s->n_waiting = kept;
    }
    if (s->n_fills + more_fills > limit)
    {
        int64_t kept = 0;
        for (int64_t k = 0; k < s->n_fills; ++k)
        {
            const Filling *f = &s->fills[k];
            if (s->generation[f->pair.col] != f->generation) continue;
            if (kept == 0 || s->fills[kept - 1].pair.col != f->pair.col)
                s->fill_at[f->pair.col] = (int32_t) kept;
            s->fills[kept++] = *f;
        }
        s->n_fills = kept;
    }
}

/* Screens columns on the pool: cols[0 .. count), or, with cols NULL, the columns
 * marked SEEN among [0, count). Each part screens its columns in order into lists of
 * its own, reading the rows that read_rows read for every part (and which rows
 * peel, read_peels, when bound rows must peel), and writing of the
 * rule's scratch only what is its columns' own; the lists, put together in the
 * order of the parts, are the serial screen's. Their rows are then counted (want),
 * as push_pair counts them. Which waiting pairs and pairs with fill are dropped when
 * the lists outgrow their limit differs from the serial screen's, which drops them
 * as it goes: only pairs that are no longer current, which no pass takes, and the
 * others in their order. False when memory runs out. */
static bool screen_on(Scan *s, const SpRanges *ranges, const int32_t *cols)
{
    read_rows(s);
    if ((s->peel && !read_peels(s)) || !parts_for(s, ranges->parts)) return false;
    ScreenRun *run = malloc(sizeof(ScreenRun));
    if (!run) return false;
    run->s = s;
    run->cols = cols;
    sp_pool_for(s->pool, ranges, screen_part, run);
    bool ok = true, filled = false;
    for (int32_t k = 0; k < ranges->parts; ++k)
    {
        const Part *p = &s->parts[k];
        ok = ok && !p->failed;
        run->pairs[k] = p->n_pairs;
        run->waiting[k] = p->n_waiting;
        run->fills[k] = p->n_fills;
        filled = filled || p->n_fills > 0;
    }
    const int64_t pairs = sp_pool_offsets(run->pairs, ranges->parts),
                  waiting = sp_pool_offsets(run->waiting, ranges->parts),
                  fills = sp_pool_offsets(run->fills, ranges->parts);
    if (ok) compact(s, waiting, fills);
    ok = ok &&
         sp_grow((void **) &s->pairs, &s->pair_capacity, s->n_pairs + pairs,
                 sizeof(Pair)) == SP_OK &&
         sp_grow((void **) &s->waiting, &s->waiting_capacity, s->n_waiting + waiting,
                 sizeof(Waiting)) == SP_OK &&
         sp_grow((void **) &s->fills, &s->fill_capacity, s->n_fills + fills,
                 sizeof(Filling)) == SP_OK;
    if (ok)
    {
        for (int32_t k = 0; k < ranges->parts; ++k)
        {
            run->pairs[k] += s->n_pairs;
            run->waiting[k] += s->n_waiting;
            run->fills[k] += s->n_fills;
        }
        sp_pool_run(s->pool, ranges->parts, join_part, run);
        for (int64_t k = s->n_pairs; k < s->n_pairs + pairs; ++k)
            want(s, s->pairs[k].row);
        s->n_pairs += pairs;
        s->n_waiting += waiting;
        s->n_fills += fills;
        if (filled) s->base.work = SP_LEVEL_BIT(sp_rule_elimination_with_fill.level);
    }
    free(run);
    return ok;
}

/* The ranges of a parallel screen of `count` columns (or of the marks among
 * [0, count)) of which `candidates` are candidates, when it is worth one: a pool,
 * no direct cones (implied freeness reads their supports, whose cache it fills),
 * more than one part, and candidates enough to pay for reading every row first, an
 * eighth of the live columns. */
static bool screen_ranges(const Scan *s, int64_t count, int64_t candidates,
                          SpRanges *ranges)
{
    if (!s->pool || s->ws->support || 8 * candidates < s->ws->live_cols)
        return false;
    sp_pool_ranges(s->pool, ranges, count, column_weight, NULL, 0);
    return ranges->parts > 1;
}

/* The columns that changed and those of the rows that changed, of A and of G, each
 * once and in increasing order: on the first run the columns as handed, which are
 * so; otherwise the list sorted, or, when it holds more than a sixteenth of the
 * columns (as when every live column changed, and the rows' columns are skipped),
 * the marks scanned. Many on a pool, they are screened in parts (screen_on). */
static bool screen_candidates(Scan *s, const SpContext *ctx, bool every)
{
    const SpWorkspace *ws = ctx->ws;
    bool ok = true;
    SpRanges ranges;
    if (ctx->first)
    {
        if (screen_ranges(s, ctx->n_cols, ctx->n_cols, &ranges))
            ok = screen_on(s, &ranges, ctx->cols);
        else
            for (int64_t k = 0; k < ctx->n_cols && ok; ++k)
                ok = screen(s, NULL, ctx->cols[k]);
        return ok && sort_pairs(s);
    }
    int64_t count = 0;
    for (int64_t k = 0; k < ctx->n_cols; ++k) add_candidate(s, ctx->cols[k], &count);
    for (int64_t k = 0; k < ctx->n_rows && !every; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!sp_ws_row_live(ws, i)) continue;
        const int32_t *cols = sp_matrix_cols(&ws->A, i);
        for (int64_t q = 0; q < sp_ws_row_len(ws, i); ++q)
            add_candidate(s, cols[q], &count);
    }
    for (int64_t k = 0; k < ctx->n_affine_rows && !every; ++k)
    {
        const int32_t t = ctx->affine_rows[k];
        if (!sp_ws_affine_live(ws, t)) continue;
        const int32_t *cols = sp_matrix_cols(&ws->G, t);
        for (int64_t q = 0; q < sp_ws_affine_len(ws, t); ++q)
            add_candidate(s, cols[q], &count);
    }
    if (16 * count > ws->n)
    {
        if (screen_ranges(s, ws->n, count, &ranges))
            ok = screen_on(s, &ranges, NULL);
        else
            for (int32_t j = 0; j < ws->n && ok; ++j)
                ok = !(s->col_flag[j] & SEEN) || screen(s, NULL, j);
    }
    else
    {
        qsort(s->list, (size_t) count, sizeof(int32_t), by_index);
        if (screen_ranges(s, count, count, &ranges))
            ok = screen_on(s, &ranges, s->list);
        else
            for (int64_t k = 0; k < count && ok; ++k)
                ok = screen(s, NULL, s->list[k]);
    }
    return ok && sort_pairs(s);
}

/* Lets every row be tried again in this run, by pairs not yet listed. */
static void reset_tries(Scan *s)
{
    for (int64_t k = 0; k < s->n_flagged_rows; ++k)
        s->row_flag[s->flagged_rows[k]] &= (uint8_t) ~(3 * TRY | 3 * WANTED);
}

/* The bound rows, once no implied-free pivot is left and work is: the waiting pairs
 * that still hold, whose row the dependent-row rule still peels if it must, in the
 * order they came. They leave the list; the lines tried in the run may be tried
 * again. */
static bool bound_rows(Scan *s)
{
    reset_tries(s);
    s->n_pairs = 0;
    bool ok = true;
    for (int64_t k = 0; k < s->n_waiting && ok; ++k)
    {
        const Waiting *w = &s->waiting[k];
        const int32_t j = w->pair.col;
        if (current(s, w) && sp_ws_col_live(s->ws, j) && s->memo[j] == 0 &&
            (!s->peel || peelable(s, NULL, w->pair.row)))
        {
            if (w->pair.follows) enter(s, j, &w->pair);
            ok = push_pair(s, NULL, w->pair);
        }
    }
    s->n_waiting = 0;
    return ok && sort_pairs(s);
}

/* The latest batch among the lines that `line` of `matrix` names in `level`, or,
 * with `batch` > 0, puts them in that batch, or, with CLEAR, clears them. */
#define CLEAR (-1)
static int32_t levels(int32_t *level, const SpMatrix *matrix, int32_t line,
                      int32_t batch)
{
    const int32_t *ids = sp_matrix_cols(matrix, line);
    int32_t latest = 0;
    for (int64_t p = 0; p < sp_matrix_len(matrix, line); ++p)
        if (batch != 0)
            level[ids[p]] = batch > 0 ? batch : 0;
        else if (level[ids[p]] > latest)
            latest = level[ids[p]];
    return latest;
}

/* The latest batch of the lines in the footprint of pivot (i, j), and, with
 * `batch` > 0, puts them in that batch, or, with CLEAR, clears them. */
static int32_t footprint(Scan *s, int32_t i, int32_t j, int32_t batch)
{
    const SpWorkspace *ws = s->ws;
    int32_t latest = levels(s->row_level, &ws->AT, j, batch);
    latest = later(latest, levels(s->col_level, &ws->A, i, batch));
    if (ws->Q.rows > 0)
        latest = later(latest, levels(s->col_level, &ws->Q, j, batch));
    if (ws->R.rows > 0)
        latest = later(latest, levels(s->factor_level, &ws->RT, j, batch));
    if (ws->G.rows > 0)
        latest = later(latest, levels(s->affine_level, &ws->GT, j, batch));
    return latest;
}

/* Marks row i in counter c: each column's offset in it, its entries, and its entry
 * in column j, the pivot; gives its smallest and largest |entry| other than x_j. */
static void mark_row(Counter *c, const SpWorkspace *ws, int32_t i, int32_t j,
                     double *low, double *high)
{
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    c->vals = vals;
    *low = SP_INF;
    *high = 0.0;
    for (int64_t k = 0; k < sp_ws_row_len(ws, i); ++k)
    {
        c->at_col[cols[k]] = (int32_t) k + 1;
        if (cols[k] == j)
        {
            c->pivot = vals[k];
            continue;
        }
        *low = sp_min(*low, fabs(vals[k]));
        *high = sp_max(*high, fabs(vals[k]));
    }
}

/* Clears what mark_row marked. */
static void unmark_row(Counter *c, const SpWorkspace *ws, int32_t i)
{
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    for (int64_t k = 0; k < sp_ws_row_len(ws, i); ++k) c->at_col[cols[k]] = 0;
}

/* The smallest and largest |scale a_ik| over the entries of row i, other than x_j,
 * that row r of M (A, or G, with its transpose T) lacks: one pass over row i, each
 * looked up in row r. */
static void gained_extremes(const SpWorkspace *ws, const SpMatrix *M,
                            const SpMatrix *T, int32_t r, int32_t i, int32_t j,
                            double scale, double *low, double *high)
{
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    *low = SP_INF;
    *high = 0.0;
    for (int64_t k = 0; k < sp_ws_row_len(ws, i); ++k)
        if (cols[k] != j && sp_matrix_find(M, T, r, cols[k]) < 0)
        {
            *low = sp_min(*low, fabs(scale * vals[k]));
            *high = sp_max(*high, fabs(scale * vals[k]));
        }
}

/* The meeting of row r of M (A or G) with row i, which counter c marks, when it
 * takes `scale` times row i: one pass over row r, each entry looked up in the
 * mark, each shared one combined through sp_combine. */
static inline Meet meet_by_row(const Counter *c, const SpWorkspace *ws,
                               const SpMatrix *M, int32_t r, int32_t j, double scale)
{
    const int32_t *at = sp_matrix_cols(M, r);
    const double *v = sp_matrix_vals(M, r);
    Meet m = {0, 0, SP_INF, 0.0, scale};
    for (int64_t k = 0; k < sp_matrix_len(M, r); ++k)
    {
        m.largest = sp_max(m.largest, fabs(v[k]));
        const int32_t offset = c->at_col[at[k]];
        if (at[k] == j || offset == 0) continue;
        ++m.shared;
        const double value = sp_combine(v[k], scale, c->vals[offset - 1], &ws->nm);
        if (value == 0.0)
            ++m.zeros;
        else if (value != v[k])
        {
            m.smallest = sp_min(m.smallest, fabs(value));
            m.largest = sp_max(m.largest, fabs(value));
        }
    }
    return m;
}

/* Room in counter c for the meetings of column j's rows; false when memory runs out,
 * and the meetings are then gathered through the rows. */
static bool room_to_meet(Counter *c, int64_t rows)
{
    return sp_grow((void **) &c->meet, &c->meet_capacity, rows, sizeof(Meet)) ==
           SP_OK;
}

/* The meetings of row i, which counter c marks, with every other row of x_j in A
 * at once, in c->meet by their place in column j: one pass over the columns of row
 * i, each entry of a row of x_j met there combined through sp_combine as
 * meet_by_row combines it, and the largest entry of each row from read_row, which
 * reads it once per run (or read_rows, for a worker). Leaves those rows marked in
 * c->at_row (unmeet). */
static void meet_by_columns(Scan *s, Counter *c, int32_t i, int32_t j)
{
    const SpWorkspace *ws = s->ws;
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *a = sp_matrix_vals(&ws->AT, j);
    for (int64_t p = 0; p < sp_ws_col_len(ws, j); ++p)
    {
        const int32_t r = rows[p];
        if (r == i) continue;
        if (c->cached) read_row(s, r); /* a worker's rows are read */
        c->at_row[r] = (int32_t) p + 1;
        c->meet[p] = (Meet){0, 0, SP_INF, s->largest[r], -a[p] / c->pivot};
    }
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    for (int64_t q = 0; q < sp_ws_row_len(ws, i); ++q)
    {
        if (cols[q] == j) continue;
        const int32_t *in = sp_matrix_cols(&ws->AT, cols[q]);
        const double *v = sp_matrix_vals(&ws->AT, cols[q]);
        for (int64_t t = 0; t < sp_ws_col_len(ws, cols[q]); ++t)
        {
            const int32_t place = c->at_row[in[t]];
            if (place == 0) continue;
            Meet *m = &c->meet[place - 1];
            ++m->shared;
            const double value = sp_combine(v[t], m->scale, vals[q], &ws->nm);
            if (value == 0.0)
                ++m->zeros;
            else if (value != v[t])
            {
                m->smallest = sp_min(m->smallest, fabs(value));
                m->largest = sp_max(m->largest, fabs(value));
            }
        }
    }
}

/* Clears what meet_by_columns marked. */
static void unmeet(Counter *c, const SpWorkspace *ws, int32_t j)
{
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    for (int64_t p = 0; p < sp_ws_col_len(ws, j); ++p) c->at_row[rows[p]] = 0;
}

/* The entries of the lines that cross line k of M (A or its transpose), whose
 * lines the lengths of T give, counted once per run in `cache`, or each time
 * without one. */
static int64_t reach(Reach *cache, uint32_t run, const SpMatrix *M,
                     const SpMatrix *T, int32_t k)
{
    if (!cache || cache[k].run != run)
    {
        const int32_t *at = sp_matrix_cols(M, k);
        int64_t entries = 0;
        for (int64_t p = 0; p < sp_matrix_len(M, k); ++p)
            entries += sp_matrix_len(T, at[p]);
        if (!cache) return entries;
        cache[k] = (Reach){entries, run};
    }
    return cache[k].entries;
}

/* Whether meet_by_columns, through the columns of row i, reads less than half of
 * what a pass over each other row of x_j in A reads. An entry met through the
 * columns costs about twice one met through the rows (its meeting is looked up,
 * not kept in registers), so near a tie the rows go. Both sides are counted once
 * per line and run by the rule's own counter, each time by a worker's. Either way
 * the meetings are the same. */
static bool by_columns(const Scan *s, const Counter *c, int32_t i, int32_t j)
{
    const SpWorkspace *ws = s->ws;
    const int64_t through_rows =
        reach(c->cached ? s->col_reach : NULL, s->run, &ws->AT, &ws->A, j) -
        sp_ws_row_len(ws, i);
    const int64_t through_cols =
        reach(c->cached ? s->row_reach : NULL, s->run, &ws->A, &ws->AT, i) -
        sp_ws_col_len(ws, j);
    return 2 * through_cols < through_rows;
}

/* The thresholds of a count: the smallest entry a combination may write, relative
 * to the largest of its row, and, for a pair counted for the run with fill as
 * well, the larger one of the allowance, whose test the count carries on past.
 * `bar` is the threshold in force: fill_tiny, when larger, until a combination
 * writes an entry below it, then tiny. */
typedef struct
{
    double tiny, fill_tiny, bar;
} Thresholds;

/* combination's test of row r, once the bounds on its entries afterwards, least
 * and most, leave it open at t->bar: the entries the row keeps settle a failure,
 * and those it gains are looked at one by one (gained_extremes), once, only when
 * they do not. */
static bool settle(const SpWorkspace *ws, const SpMatrix *M, const SpMatrix *T,
                   int32_t r, int32_t i, int32_t j, const Meet *m, double least,
                   double most, Thresholds *t)
{
    const double smallest = m->smallest, largest = m->largest;
    if (smallest < t->tiny * largest) return false;
    if (t->bar > t->tiny && smallest < t->bar * largest)
    {
        t->bar = t->tiny;
        if (least >= t->tiny * most) return true;
    }
    double low, high;
    gained_extremes(ws, M, T, r, i, j, m->scale, &low, &high);
    least = sp_min(smallest, low);
    most = sp_max(largest, high);
    if (t->bar > t->tiny && least < t->bar * most) t->bar = t->tiny;
    return least >= t->tiny * most;
}

/* The change of nnz(A), or of nnz(G), that row r of M (A or G, with its transpose
 * T) undergoes when it takes m->scale times row i and loses x_j, counted from their
 * meeting as sp_ws_plan_rows and sp_ws_affine_fill count it, entry by entry
 * through sp_combine; false, with the count, when it would write an entry below
 * t->tiny times the largest entry of row r afterwards, which sp_eliminate refuses,
 * and t->bar lowered to t->tiny when one below t->fill_tiny times it. The entries
 * row r gains, |scale a_ik|, lie within |scale| [low, high], the extremes of row
 * i; these bounds settle most tests, and settle the others. */
static inline bool combination(const SpWorkspace *ws, const SpMatrix *M,
                               const SpMatrix *T, int32_t r, int32_t i, int32_t j,
                               const Meet *m, double low, double high, Thresholds *t,
                               int64_t *fill)
{
    const int64_t added = sp_ws_row_len(ws, i) - 1 - m->shared;
    *fill += added - 1 - m->zeros; /* the entries row r lacks join it, those that
                                      cancel and x_j leave */
    double least = m->smallest, most = m->largest; /* bounds on row r afterwards */
    if (added > 0)
    {
        const double a = fabs(m->scale);
        least = sp_min(least, a * low);
        most = sp_max(most, a * high);
    }
    return least >= t->bar * most || settle(ws, M, T, r, i, j, m, least, most, t);
}

/* The fill in A and G of eliminating x_j through row i, counted with counter c: the
 * change of nnz(A) + nnz(G) the combinations make, less the entries of Q_j, before
 * the credit of the row. INT64_MAX when a combination writes an entry below t->tiny
 * of its row's largest (combination). The meetings with the rows of A are gathered
 * through the rows or through the columns of row i, whichever reads less
 * (by_columns); those with the rows of G through the rows. A row read through the
 * rows goes to *work, as do the rows of x_j up to the one that writes a tiny entry,
 * however gathered: the work bounds what a count reads. c->pivot holds a_ij
 * afterwards, and c's maps are clear again. */
static int64_t fill_of(Scan *s, Counter *c, int32_t i, int32_t j, Thresholds *t,
                       double *work)
{
    const SpWorkspace *ws = s->ws;
    double low, high;
    mark_row(c, ws, i, j, &low, &high);
    const double pivot = c->pivot;
    int64_t fill = -(ws->Q.rows > 0 ? sp_matrix_len(&ws->Q, j) : 0);
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *a = sp_matrix_vals(&ws->AT, j);
    const bool gathered =
        by_columns(s, c, i, j) && room_to_meet(c, sp_ws_col_len(ws, j));
    if (gathered) meet_by_columns(s, c, i, j);
    *work += (double) sp_ws_row_len(ws, i);
    for (int64_t p = 0; p < sp_ws_col_len(ws, j) && fill != INT64_MAX; ++p)
    {
        if (rows[p] == i) continue;
        *work += (double) sp_ws_row_len(ws, rows[p]);
        const Meet m = gathered
                           ? c->meet[p]
                           : meet_by_row(c, ws, &ws->A, rows[p], j, -a[p] / pivot);
        if (!combination(ws, &ws->A, &ws->AT, rows[p], i, j, &m, low, high, t,
                         &fill))
            fill = INT64_MAX;
    }
    for (int64_t p = 0; p < sp_ws_col_affine_len(ws, j) && fill != INT64_MAX; ++p)
    {
        const int32_t *in_g = sp_matrix_cols(&ws->GT, j);
        const double *g = sp_matrix_vals(&ws->GT, j);
        *work += (double) sp_ws_affine_len(ws, in_g[p]);
        const Meet m = meet_by_row(c, ws, &ws->G, in_g[p], j, -g[p] / pivot);
        if (!combination(ws, &ws->G, &ws->GT, in_g[p], i, j, &m, low, high, t,
                         &fill))
            fill = INT64_MAX;
    }
    if (gathered) unmeet(c, ws, j);
    unmark_row(c, ws, i);
    return fill;
}

/* The fill of the update of Q when x_j goes through row i, whose entry in column j
 * is `pivot`, counted with counter c by the primitive's own walk (sp_quad_fill)
 * until it is sure to exceed `budget`; the pairs it may walk go to *work. False
 * when memory runs out. The walk's position map is made, all -1, when a count
 * first walks Q, and widened with the columns. */
static bool quad_fill(const SpWorkspace *ws, Counter *c, int32_t i, int32_t j,
                      double pivot, int64_t budget, double *work, int64_t *fill)
{
    *fill = 0;
    if (ws->Q.rows == 0 || sp_matrix_len(&ws->Q, j) == 0) return true;
    if (c->map_capacity < c->cols)
    {
        if (!widen((void **) &c->map, c->map_capacity, c->cols, sizeof(int32_t),
                   0xff)) /* -1 */
            return false;
        c->map_capacity = c->cols;
    }
    SpSubstitution u = {0};
    u.j = j;
    u.pivot = pivot;
    u.ne = sp_ws_row_len(ws, i);
    u.col_e = sp_matrix_cols(&ws->A, i);
    u.a = sp_matrix_vals(&ws->A, i);
    u.qjj = sp_ws_quad(ws, j, j);
    u.nq = sp_matrix_len(&ws->Q, j);
    u.col_q = sp_matrix_cols(&ws->Q, j);
    u.q = sp_matrix_vals(&ws->Q, j);
    *work += (double) (u.ne - 1) * (double) (u.ne - 1 + u.nq);
    return sp_quad_fill(ws, c->map, &c->quad, &u, budget, fill) == SP_OK;
}

/* The work of committing pivot (i, j), or of finding that its fill is refused. */
static int64_t work_of(const SpWorkspace *ws, int32_t i, int32_t j)
{
    const int64_t len = sp_ws_row_len(ws, i);
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    int64_t work = 0;
    for (int64_t p = 0; p < sp_ws_col_len(ws, j); ++p)
        if (rows[p] != i) work += len + sp_ws_row_len(ws, rows[p]);
    for (int64_t p = 0; p < sp_ws_col_affine_len(ws, j); ++p)
        work += len + sp_ws_affine_len(ws, sp_matrix_cols(&ws->GT, j)[p]);
    const int64_t in_q = ws->Q.rows > 0 ? sp_matrix_len(&ws->Q, j) : 0;
    return work + (in_q > 0 ? (len - 1) * (len - 1 + in_q) : 0);
}

/* Records a refused pair, `why` REFUSED_UNSETTLED, REFUSED_BOUNDED or neither (it
 * grows A beyond its allowance with the row removed, or writes a tiny entry). Once
 * every pair of its column is refused, the memo keeps why, without the allowance or
 * with it, unless the update of Q or the budget refused one: the entries of Q in
 * the columns of row i are not lines the memo follows, and the budget is not a fact
 * about coefficients. */
static void refuse(Scan *s, const Pair *pair, uint8_t why)
{
    if (!(s->col_flag[pair->col] & REFUSING))
        set_col(s, pair->col, s->col_flag[pair->col] | REFUSING);
    uint8_t *r = &s->refused[pair->col];
    const uint8_t reasons = (uint8_t) ((*r | why) & ~REFUSED_COUNT);
    const int count = (*r & REFUSED_COUNT) + ((*r & REFUSED_COUNT) < REFUSED_COUNT);
    *r = (uint8_t) (count | reasons);
    if (count != pair->pairs || (reasons & REFUSED_UNSETTLED)) return;
    uint8_t *memo = &s->memo[pair->col];
    *memo =
        s->allow
            ? (uint8_t) (*memo | MEMO_FILL)
            : (uint8_t) ((*memo & ~MEMO_PLAIN) |
                         (reasons & REFUSED_BOUNDED ? MEMO_BOUNDED : MEMO_REFUSED));
}

static int by_batch(const void *x, const void *y)
{
    const Choice *a = x, *b = y;
    if (a->batch != b->batch) return a->batch < b->batch ? -1 : 1;
    return (a->order > b->order) - (a->order < b->order);
}

/* Whether pair x comes before pair y in the order of a pass: by key, then column,
 * then row, as the sorted pairs come. */
static bool earlier(const Pair *x, const Pair *y)
{
    if (x->key != y->key) return x->key < y->key;
    return x->col != y->col ? x->col < y->col : x->row < y->row;
}

static bool push_next(Scan *s, Pair pair)
{
    if (sp_grow((void **) &s->next, &s->next_capacity, s->n_next + 1,
                sizeof(Pair)) != SP_OK)
        return false;
    int64_t at = s->n_next++;
    while (at > 0 && earlier(&pair, &s->next[(at - 1) / 2]))
    {
        s->next[at] = s->next[(at - 1) / 2];
        at = (at - 1) / 2;
    }
    s->next[at] = pair;
    return true;
}

static Pair pop_next(Scan *s)
{
    const Pair top = s->next[0], last = s->next[--s->n_next];
    int64_t at = 0;
    for (;;)
    {
        int64_t child = 2 * at + 1;
        if (child >= s->n_next) break;
        if (child + 1 < s->n_next && earlier(&s->next[child + 1], &s->next[child]))
            ++child;
        if (!earlier(&s->next[child], &last)) break;
        s->next[at] = s->next[child];
        at = child;
    }
    if (s->n_next > 0) s->next[at] = last;
    return top;
}

/* After pair `refused` of column j is refused: when every pair of the column that
 * entered in this run is refused and it has a loose pair left, the next loose pair
 * enters the pass, at its place in the order; false when memory runs out. */
static bool follow(Scan *s, const Pair *refused)
{
    const int32_t j = refused->col;
    if (!refused->follows || s->tried_run[j] != s->run ||
        (s->refused[j] & REFUSED_COUNT) != s->tried[j] ||
        s->tried[j] >= refused->pairs)
        return true;
    int free = refused->free;
    Pair best[SP_ELIMINATION_TRIES];
    bool unpeeled = false;
    if (rank_pairs(s, NULL, j, &free, &s->last[j], best, &unpeeled) == 0)
        return true;
    best[0].pairs = refused->pairs;
    enter(s, j, &best[0]);
    return push_next(s, best[0]);
}

/* The nonzeros pair (i, j) may add when its row goes (design §8, *Elimination
 * with fill*): in the pass of the run with fill, `rate` per entry of the row, of a
 * column that earns it. */
static int64_t allowance(const Scan *s, int32_t j, int64_t len)
{
    return s->allow && earns_allowance(s->ws, s->rate, j)
               ? (int64_t) (s->rate * (double) len)
               : 0;
}

/* The thresholds of the count of a pair in this pass: elimination's tiny and, for
 * a pair kept for the run with fill (f), the allowance's, which its count tests as
 * well; in the pass with the allowance, the allowance's. */
static Thresholds thresholds_of(const Scan *s, const Filling *f)
{
    const double tiny = s->allow ? s->fill_tiny : s->ws->nm.tiny;
    const double fill_tiny = f && !s->allow ? s->fill_tiny : 0.0;
    return (Thresholds){tiny, fill_tiny, sp_max(tiny, fill_tiny)};
}

/* Whether the pass with the allowance takes the count of pair f, kept for it, from
 * the pass that made it. */
static bool kept_count(const Scan *s, const Filling *f)
{
    return s->allow && f && f->counted != UNCOUNTED;
}

/* Measures pair `pair` with counter c, into *m, as the pass counts it (count_pair):
 * fill_of under the pass's thresholds, unless the pass takes the count kept from an
 * earlier one (kept_count), and quad_fill under the largest credit the pair can
 * have, the allowance whole, when the fill leaves room for it. A pair kept for the
 * run with fill is counted once for both: elimination's count tests the smaller
 * entries the allowance refuses too, and count_pair keeps the count with the pair,
 * which holds while its column is not screened again; the pass with the allowance
 * takes it from there. The rule measures with its own counter, as it counts; a
 * worker with its own (measure_ahead), reading the workspace and the rule's lists,
 * which no one writes then, and writing its counter and *m. The one place that
 * counts, so that the counts stay inlined. False when memory runs out. */
static bool measure(Scan *s, Counter *c, const Pair *pair, Measure *m)
{
    const int32_t i = pair->row, j = pair->col;
    Filling *f = pair->free ? filling(s, i, j) : NULL;
    const int64_t len = sp_ws_row_len(s->ws, i), most = allowance(s, j, len);
    const int64_t credit = pair->free ? len + most : 1;
    int64_t fill;
    double pivot;
    m->len = len;
    m->most = most;
    m->kept = f;
    m->made = 0;
    if (kept_count(s, f))
    {
        fill = f->counted == COUNTED_TINY ? INT64_MAX : f->fill;
        pivot = sp_ws_coef(s->ws, i, j);
    }
    else
    {
        Thresholds t = thresholds_of(s, f);
        m->work = 0.0;
        fill = m->fill = fill_of(s, c, i, j, &t, &m->work);
        m->lowered = t.bar < t.fill_tiny;
        m->made = FILL_MADE;
        pivot = c->pivot;
    }
    if (fill > credit) return true;
    m->quad_work = 0.0;
    if (!quad_fill(s->ws, c, i, j, pivot, credit - fill, &m->quad_work,
                   &m->quadratic))
        return false;
    m->made |= QUAD_MADE;
    return true;
}

/* Counts pair (i, j) as the primitive counts it: 1 when its change of nnz(A) +
 * nnz(Q) + nnz(G), less the credit of row i, is not positive, the change less what
 * the row saves (all of it when the row goes, x_j's entry when it stays) in *net;
 * 0 when it is refused, why in *why (refuse); -1 when memory runs out. The credit
 * is what the row saves and, when it goes, its allowance, as much of it as the
 * budget left in the run holds. The counts are the measure's, a worker's (`m`) or
 * the rule's own: its count of Q, made under the largest credit the pair can have,
 * is exact up to that credit and exceeds it otherwise, and so decides as a count
 * under this credit would, which the count of fill does not depend on. A count of
 * fill made for the run with fill is kept with its pair (measure). */
static int count_pair(Scan *s, const Pair *pair, const Measure *m, double *work,
                      int64_t *net, uint8_t *why)
{
    Measure own;
    if (!m)
    {
        if (!measure(s, &s->own, pair, &own)) return -1;
        m = &own;
    }
    const int64_t len = m->len, most = m->most;
    const int64_t held = s->room >= (double) most ? most
                         : s->room > 0.0          ? (int64_t) s->room
                                                  : 0;
    const int64_t saved = pair->free ? len : 1, credit = pair->free ? len + held : 1;
    Filling *f = m->kept;
    int64_t fill;
    if (kept_count(s, f))
        fill = f->counted == COUNTED_TINY ? INT64_MAX : f->fill;
    else
    {
        /* not kept when measured either: a kept count stays kept in a pass */
        assert(m->made & FILL_MADE);
        fill = m->fill;
        *work += m->work;
        if (f)
        {
            f->counted = fill == INT64_MAX || m->lowered ? COUNTED_TINY : COUNTED;
            f->fill = fill;
        }
    }
    if (fill > credit)
    {
        *why = fill > len + most ? 0
               : pair->free      ? REFUSED_UNSETTLED
                                 : REFUSED_BOUNDED;
        return 0;
    }
    assert(m->made & QUAD_MADE);
    const int64_t quadratic = m->quadratic;
    *work += m->quad_work;
    if (fill + quadratic > credit)
    {
        *why = REFUSED_UNSETTLED;
        return 0;
    }
    *net = fill + quadratic - saved;
    return 1;
}

/* Whether the pair after pair k - 1 of the pass is the next pair of the same column
 * with the same key, the rows of both wanted by no other pair of the pass, and its
 * row may be tried. */
static bool tied_pair(Scan *s, int64_t k, const Pair *pair)
{
    if (k >= s->n_pairs) return false;
    const Pair *next = &s->pairs[k];
    return next->col == pair->col && next->key == pair->key &&
           s->row_flag[pair->row] / WANTED == 1 &&
           s->row_flag[next->row] / WANTED == 1 &&
           !(s->row_flag[next->row] & USED) && try_row(s, next->row);
}

/* ---- Counts made ahead on a pool (design §12.7) ------------------------- */

/* Whether the selection passes over a pair of its list without counting it: its
 * row or column pivots already, or its row has had its tries. Once so, so for the
 * rest of the pass. */
static bool passed_over(const Scan *s, const Pair *pair)
{
    return (s->row_flag[pair->row] & USED) || (s->col_flag[pair->col] & USED) ||
           ((s->row_flag[pair->row] / TRY) & 3) >= SP_ELIMINATION_TRIES;
}

typedef struct
{
    Scan *s;
    int64_t from; /* the place of the first pair measured */
} Ahead;

static void measure_part(void *context, int64_t begin, int64_t end, int32_t part,
                         int32_t worker)
{
    (void) part;
    const Ahead *a = context;
    Scan *s = a->s;
    Counter *c = &s->workers[worker];
    const bool fitted = counter_fit(c, s->ws);
    for (int64_t k = begin; k < end; ++k)
    {
        Measure *m = &s->measures[k];
        m->made = 0;
        const Pair *pair = &s->pairs[a->from + k];
        if (fitted && !passed_over(s, pair) && !measure(s, c, pair, m)) m->made = 0;
    }
}

/* Pairs weigh as much as about sixty entries (measure_ahead). */
static int64_t pair_weight(const void *data, int64_t k)
{
    (void) data;
    return 64 * k;
}

/* Measures the pairs of the pass from place k on, on the pool, each worker with its
 * own counter, but for those the selection will pass over; false, measuring
 * nothing, once the window before was not worth it. A pair the selection reaches
 * is counted from its measure (count_pair); one it does not, beyond the budget or
 * the end of a dry pass, or passed over since, was measured for nothing.
 *
 * The windows grow while they pay: the first holds 1/256 of the largest, a quarter
 * of the pool's grain per worker (8,192 by default, four by the tests'), and each
 * next one twice the last, as long as the selection counted at least half of the
 * last one's measures; below that the pass counts the rest itself. Where the pairs
 * of a pass share their rows, choices pass over most of them: on square23 (first
 * order) 111 of 2,254 measures were counted, on rocII-5-11 1,759 of 31,342, and
 * their elimination, with that of QSHIP12L, QPLIB 8845 and 8906, took 1.8 to 8
 * times as long on the pool as without; on bdry3 73,525 of 98,304 were. Nothing is
 * measured when memory runs out, and the selection counts. */
static bool measure_ahead(Scan *s, int64_t k)
{
    const int32_t workers = sp_pool_workers(s->pool);
    const int64_t per_worker = sp_pool_grain(s->pool) / 4;
    const int64_t most = (per_worker > 4 ? per_worker : 4) * workers;
    if (s->ahead_to > s->ahead_from)
    {
        if (2 * s->ahead_used < s->ahead_made) return false;
        s->ahead_window = 2 * s->ahead_window < most ? 2 * s->ahead_window : most;
    }
    else if (s->ahead_window == 0)
        s->ahead_window = most / 256 > 4 * workers ? most / 256 : 4 * workers;
    const int64_t window = s->ahead_window;
    const int64_t end = k + window < s->n_pairs ? k + window : s->n_pairs;
    s->ahead_from = s->ahead_to = k;
    s->ahead_made = s->ahead_used = 0;
    if (workers > s->n_workers)
    {
        Counter *grown = realloc(s->workers, (size_t) workers * sizeof(Counter));
        if (!grown) return true;
        memset(grown + s->n_workers, 0,
               (size_t) (workers - s->n_workers) * sizeof(Counter));
        s->workers = grown;
        s->n_workers = workers;
    }
    if (sp_grow((void **) &s->measures, &s->measure_capacity, end - k,
                sizeof(Measure)) != SP_OK)
        return true;
    SpRanges ranges;
    sp_pool_ranges(s->pool, &ranges, end - k, pair_weight, NULL, 0);
    Ahead a = {s, k};
    sp_pool_for(s->pool, &ranges, measure_part, &a);
    s->ahead_to = end;
    for (int64_t p = 0; p < end - k; ++p) s->ahead_made += s->measures[p].made != 0;
    return true;
}

/* The measure of the pair at place k of the pass, when one was made. */
static const Measure *measured(const Scan *s, int64_t k)
{
    if (k < s->ahead_from || k >= s->ahead_to) return NULL;
    const Measure *m = &s->measures[k - s->ahead_from];
    return m->made ? m : NULL;
}

/* Whether the pass's pairs are measured ahead: on a pool, of pairs enough to cut
 * into parts, and enough to pay for reading every row first (read_rows), a
 * sixteenth of the live rows, unless the screen read them. Not in the pass with the
 * allowance, which takes most of its counts from elimination's (kept_count): on
 * PushT NON N=100 (interior point) its reading of the rows cost more than its
 * counts. */
static bool measures_pay(Scan *s)
{
    if (!s->pool || s->allow || s->n_pairs < 2) return false;
    SpRanges ranges;
    sp_pool_ranges(s->pool, &ranges, s->n_pairs, pair_weight, NULL, 0);
    if (ranges.parts < 2 || (!s->rows_read && 16 * s->n_pairs < s->ws->live_rows))
        return false;
    read_rows(s);
    return true;
}

/* Counts *pair (count_pair) and, when it passes and the pair at place k of the pass
 * ties with it (tied_pair; k is -1 for a loose pair), that pair too, and makes *pair
 * the one whose count is lower: 1 when *pair passes, 0 when it is refused (refuse),
 * -1 when memory runs out; *counts grows by the counts made. One call of
 * count_pair, so that it stays inlined. A pair of the list, at place k - 1, and the
 * pair it ties with are counted from their measures when they were measured. */
static int choose_pair(Scan *s, Pair *pair, int64_t k, double *work,
                       int64_t *chosen_net, int64_t *counts)
{
    int64_t net = 0;
    const Pair *counting = pair;
    const Measure *m = k >= 0 ? measured(s, k - 1) : NULL;
    s->ahead_used += m != NULL;
    for (bool first = true; counting != NULL; first = false)
    {
        int64_t count = 0;
        uint8_t why = 0;
        const int counted = count_pair(s, counting, m, work, &count, &why);
        ++*counts;
        if (counted < 0) return -1;
        if (first && counted == 0)
        {
            refuse(s, pair, why);
            return 0;
        }
        if (first)
            net = count;
        else if (counted > 0 && count < net)
        {
            *pair = *counting;
            net = count;
        }
        counting = first && k >= 0 && tied_pair(s, k, pair) ? &s->pairs[k] : NULL;
        m = counting ? measured(s, k) : NULL;
    }
    *chosen_net = net;
    return 1;
}

/* Whether a pass that has made `counted` counts, `last` of them up to its last
 * choice, is dry: the counts since outnumber both SP_ELIMINATION_DRY and those up
 * to the choice. The pairs come in increasing Markowitz count, and the ones that
 * pass come early: on bdry3 (first order) the first run chose 7,988 pivots with its
 * first 7,988 counts, then made 6.7 million more, every one refused, until its
 * budget was spent. Over the corpora no pass made more than 17,513 refused counts
 * before a choice (PushT NON N=100, after 129,422 counts), nor more than 12,699
 * before its first (app1-2). */
static inline bool dry(int64_t counted, int64_t last)
{
    return counted - last > (last > SP_ELIMINATION_DRY ? last : SP_ELIMINATION_DRY);
}

/* Takes the pairs in order, one per row and per column, whose fill, less the credit
 * of the row, is not positive, until the work reaches the budget or the pass runs
 * dry (dry), and gives each its batch. A row is tried at most SP_ELIMINATION_TRIES
 * times per run; a column, with the pairs it entered and its loose ones (follow).
 * The pass reckons its counts in its order, whoever measured the pairs: a pool
 * ends it where one thread does.
 *
 * Ties. The key cannot tell apart the pairs of a column whose Markowitz counts and
 * pivots agree, and the order then follows the rows. When a column's pair passes
 * and its next pair ties with it, the next is counted too, and the one whose count
 * is lower pivots, if no other pair of the pass wants either row: the choice is
 * then the column's alone. On CBLIB chainsing-10000-2 a column of four entries ties
 * in three rows of three; the first row by index overlaps none of its other rows,
 * the next overlaps one, and the order left 4,997 nonzeros more than the counts. A
 * row another pair wants makes the choice one of more than two counts: taking it,
 * QSEBA's x56 would save 21 entries instead of 3 and cost x257's pair 25; leaving
 * it, stockholm's 22 ties (first order) would save 2 entries each, and the run
 * end 2 larger. */
static bool select_pivots(Scan *s, double budget)
{
    double work = s->work;
    s->n_next = 0;
    s->ahead_from = s->ahead_to = 0;
    s->ahead_window = 0;
    bool ahead = measures_pay(s);
    int64_t counted = 0, last = 0; /* the counts made, and up to the last choice */
    for (int64_t k = 0;
         work <= budget && (k < s->n_pairs || s->n_next > 0) && !dry(counted, last);)
    {
        if (ahead && k >= s->ahead_to && k < s->n_pairs) ahead = measure_ahead(s, k);
        const bool listed = k < s->n_pairs &&
                            (s->n_next == 0 || !earlier(&s->next[0], &s->pairs[k]));
        Pair pair = listed ? s->pairs[k++] : pop_next(s);
        const int32_t j = pair.col;
        if ((s->row_flag[pair.row] & USED) || (s->col_flag[j] & USED) ||
            !try_row(s, pair.row))
            continue;
        int64_t net = 0;
        const int chosen =
            choose_pair(s, &pair, listed ? k : -1, &work, &net, &counted);
        if (chosen < 0) return false;
        if (chosen == 0)
        {
            if (!follow(s, &pair)) return false;
            continue;
        }
        last = counted;
        const int32_t i = pair.row;
        if (sp_grow((void **) &s->choices, &s->choice_capacity, s->n_choices + 1,
                    sizeof(Choice)) != SP_OK)
            return false;
        const int32_t batch = footprint(s, i, j, 0) + 1;
        set_row(s, i, s->row_flag[i] | USED);
        set_col(s, j, s->col_flag[j] | USED);
        footprint(s, i, j, batch);
        work += (double) work_of(s->ws, i, j);
        const int32_t limit = net <= 0          ? 0
                              : net < INT32_MAX ? (int32_t) net
                                                : INT32_MAX;
        s->room -= (double) limit;
        s->choices[s->n_choices++] = (Choice){s->order++, i, j, batch, limit};
    }
    if (s->n_choices > 1)
        qsort(s->choices, (size_t) s->n_choices, sizeof(Choice), by_batch);
    s->work = work;
    return true;
}

/* Clears what the run set, for the next. */
static void tidy(Scan *s)
{
    for (int64_t k = 0; k < s->n_flagged_rows; ++k)
        s->row_flag[s->flagged_rows[k]] = 0;
    for (int64_t k = 0; k < s->n_flagged_cols; ++k)
    {
        s->col_flag[s->flagged_cols[k]] = 0;
        s->refused[s->flagged_cols[k]] = 0;
    }
    s->n_flagged_rows = s->n_flagged_cols = 0;
    for (int64_t k = 0; k < s->n_choices; ++k)
        footprint(s, s->choices[k].row, s->choices[k].col, CLEAR);
}

/* The pass with the allowance (design §8, *Elimination with fill*): the pairs kept
 * for it since it last ran (keep_filling) that are current, of live columns, in
 * the order of a pass, by key, then column, then rank within the column, as if
 * their columns were screened now and in order. The flags of the run are cleared,
 * as for a new run; the pairs leave the list once chosen from. */
static bool fill_pairs(Scan *s)
{
    tidy(s);
    next_pass(s);
    s->allow = true;
    s->n_pairs = 0;
    bool ok = true;
    for (int64_t k = 0; k < s->n_fills && ok; ++k)
    {
        const Filling *f = &s->fills[k];
        const int32_t j = f->pair.col;
        if (s->generation[j] != f->generation || !sp_ws_col_live(s->ws, j)) continue;
        if (f->pair.follows) enter(s, j, &f->pair);
        ok = push_pair(s, NULL, f->pair);
    }
    return ok && sort_pairs_by(s, true) && sort_pairs(s);
}

/* A run without a state, whose candidates are none screenable, has no pair to
 * choose: none screened, none waiting. It makes no state: a later run starts from a
 * new one, as after a failed run, which loses nothing when no pair waits (the
 * generations, marks and stamps of the state only tell this run's from earlier
 * ones). Its scratch is sized by the columns, so the first run of a problem whose
 * columns are coordinates of cones costs its candidates, not the columns.
 *
 * The run with fill (design §8) is elimination's run at STALLED, with the state,
 * memo and candidates it shares: it proposes the free pivots of its candidates
 * that elimination would, and when there are none, the pairs kept for it with the
 * allowance (fill_pairs), counted once (counted_fill). Bound rows are left to
 * elimination's runs. */
static void run(const SpContext *ctx, bool with_fill)
{
    const SpWorkspace *ws = ctx->ws;
    const double budget = ctx->options->elimination_work *
                          (double) (ws->A.nnz + ws->Q.nnz + ws->G.nnz);
    forget(ctx);
    const bool every = every_column(ctx);
    if (!(ctx->state && *ctx->state) && !any_screenable(ctx, every)) return;
    Scan *s = open_scan(ctx, with_fill);
    bool ok = s != NULL;
    ok = ok && screen_candidates(s, ctx, every) && select_pivots(s, budget);
    if (ok && !with_fill && s->n_choices == 0 && s->n_waiting > 0 &&
        s->work <= budget)
        ok = bound_rows(s) && select_pivots(s, budget);
    if (ok && with_fill && s->n_choices == 0 && s->work <= budget)
    {
        ok = fill_pairs(s) && select_pivots(s, budget);
        s->n_fills = 0;
        s->base.work = 0;
    }
    for (int64_t k = 0; ok && k < s->n_choices; ++k)
        sp_plan_eliminate(ctx->plans, s->choices[k].col, s->choices[k].row,
                          s->choices[k].limit);
    if (!ok) ctx->plans->failed = true;
    if (ok && ctx->state)
        tidy(s);
    else if (ctx->state && *ctx->state)
    {
        (*ctx->state)->release(*ctx->state); /* kept or new, s itself */
        *ctx->state = NULL;
    }
    else if (s)
        release(&s->base);
}

/* The changes that alter what the memo holds: the entries of a row or a column,
 * the sides of a row (whether it is an equality), the entries of a row of G, the
 * terms of a column in Q, R or G (reported as its locks). */
#define SP_ELIMINATION_ALTERS                                                       \
    (SP_CHANGE(SP_ROW_SIZE) | SP_CHANGE(SP_ROW_COEFS) | SP_CHANGE(SP_ROW_SIDES) |   \
     SP_CHANGE(SP_AFFINE_COEFS) | SP_CHANGE(SP_COL_SIZE) | SP_CHANGE(SP_COL_LOCKS))

static void find(const SpContext *ctx)
{
    run(ctx, false);
}

static bool enabled_with_fill(const SpOptions *o)
{
    return o->rule_elimination != 0.0 && o->elimination_fill > 0.0;
}

static void find_with_fill(const SpContext *ctx)
{
    run(ctx, true);
}

#define SP_ELIMINATION_WATCHES                                                      \
    (SP_ELIMINATION_ALTERS | SP_CHANGE(SP_ROW_ACTIVITY) |                           \
     SP_CHANGE(SP_COL_BOUNDS) | SP_ALTERS(SP_ELIMINATION_ALTERS))

const SpRule sp_rule_elimination = {"elimination", SP_EXHAUSTIVE,
                                    SP_ELIMINATION_WATCHES, enabled, find};

const SpRule sp_rule_elimination_with_fill = {"elimination_with_fill", SP_STALLED,
                                              SP_ELIMINATION_WATCHES,
                                              enabled_with_fill, find_with_fill};
