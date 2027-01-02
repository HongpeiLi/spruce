/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The flat problem: a linear program as the arrays that the passes of the batch
 * stage read and write (bodies.h), in the common part of C11 and C++.
 *
 * The matrix is never edited. A line that goes takes the number of the pass it went
 * in, and its entries are passed over from then on by reading that of the line they
 * cross. Nothing derived is kept current either: each pass over the rows sums their
 * activities anew, and each pass over the columns their lengths and locks. Passes
 * alternate, the odd ones over the rows, the even ones over the columns, and a pass
 * reads one struct of the other sort per entry, so that each of the two holds all
 * that such a pass needs of a line. */

#ifndef SP_FLAT_H
#define SP_FLAT_H

#include "core/numerics.h"
#include "core/verdicts.h"

/* One sort of line, packed: line l holds the entries start[l] .. start[l + 1], by
 * increasing crossing line. */
typedef struct
{
    int32_t lines;
    const int64_t *start; /* [lines + 1] */
    const int32_t *cross; /* per entry: the line it crosses */
    const double *val;
} SpPacked;

/* A column. */
typedef struct
{
    /* Its bounds. Of one that went, twice the value it was fixed at, or that it has
     * in the row it went with where the others are zero. */
    SpInterval x;
    double cost;  /* of one that went, the cost it went with */
    int32_t len;  /* its live entries; -t once it went, in pass t */
    int32_t mark; /* SP_TIGHTER_*, below */
} SpFlatCol;

/* The bounds that the last pass over the columns tightened, and whether any did, for
 * the multiplier of a column that goes later. */
enum
{
    SP_TIGHTER_LOWER = 1,
    SP_TIGHTER_UPPER = 2,
    SP_TIGHTER_EVER = 4
};

/* A row: its sides, and what the last pass over the rows found of it. */
typedef struct
{
    SpInterval side;
    /* the finite parts of its extreme activities, the sums of the magnitudes of
     * their terms, and the numbers of contributions that are infinite or huge */
    double least, greatest, least_terms, greatest_terms;
    int32_t least_inf, greatest_inf;
    int32_t len; /* its live entries; -t once it went, in pass t */
    /* its columns that lie in no other row; -1 when it gave one up in the last pass:
     * its activities still hold that column, and prove nothing until they are summed
     * again */
    int32_t offers;
} SpFlatRow;

/* What a row gives up one of its columns with, for the rows that have a column to
 * give up. */
typedef struct
{
    double largest; /* its largest |entry| */
    int64_t at;     /* the entry of the column it gave up */
    double rhs;     /* the side it was solved for that column at */
    double price;   /* the multiplier with which it enters the costs */
} SpFlatOffer;

/* The bounds that a column whose bounds were tightened had before, and the entries
 * of the rows that prove the new ones. */
typedef struct
{
    SpInterval before;
    int64_t lower, upper;
} SpFlatProof;

/* The rules of the workspace stage that the passes apply, by the names of the
 * options that switch them, in the order of their bits. */
#define SP_BATCH_RULES(X)                                                           \
    X(EMPTY_ROWS, empty_rows)                                                       \
    X(SINGLETON_ROWS, singleton_rows)                                               \
    X(REDUNDANT_ROWS, redundant_rows)                                               \
    X(SINGLETON_COLUMNS, singleton_columns)                                         \
    X(SINGLETON_INEQUALITIES, singleton_inequalities)                               \
    X(PROPAGATION, propagation)                                                     \
    X(FIXED_COLUMNS, fixed_columns)                                                 \
    X(EMPTY_COLUMNS, empty_columns)                                                 \
    X(DUAL_FIXING, dual_fixing)

enum
{
#define SP_BATCH_RULE(name, option) SP_BATCH_##name,
    SP_BATCH_RULES(SP_BATCH_RULE)
#undef SP_BATCH_RULE
        SP_BATCH_RULE_COUNT
};

/* What a pass returns besides what it writes: sums of whole numbers, and the least
 * line with something to tell, INT32_MAX without one. The steps of each rule come
 * first, by its number above. */
enum
{
    SP_SUM_ROWS = SP_BATCH_RULE_COUNT, /* live lines that the pass leaves, */
    SP_SUM_COLS,
    SP_SUM_ENTRIES, /* and live entries of them */
    SP_SUM_OFFERS,  /* rows with a column to give up */
    SP_SUM_GIVEN,   /* columns given up */
    SP_SUM_BOUNDS,  /* bounds tightened */
    SP_SUM_FIXED,   /* columns fixed */
    SP_SUM_ALONE,   /* columns left with one entry, of more */
    /* what the rules of the workspace stage do and the passes do not: */
    SP_SUM_TO_INFINITY,  /* columns that may go there at no cost, with their rows */
    SP_SUM_SMALL_PIVOTS, /* columns that a small entry keeps an inequality from
                            giving up */
    SP_TALLY_SUMS
};

typedef struct
{
    int64_t sum[SP_TALLY_SUMS];
    int32_t least;
} SpTally;

/* The flat problem, the one argument of every body. */
typedef struct
{
    SpPacked A, AT; /* the input's entries, by rows and by columns */
    SpPacked every; /* one line of all columns */
    SpFlatRow *rows;
    SpFlatCol *cols;
    SpFlatOffer *offers;
    SpFlatProof *proofs;
    SpNumerics nm;
    uint32_t rules; /* a bit per rule of SP_BATCH_RULES */
    int32_t expose; /* a bound that is infinite may become finite */
    int32_t pass;   /* the number of the pass, from 1 */

    /* The input's vectors, which the first passes read. */
    const double *row_lo, *row_hi, *col_lo, *col_hi, *cost;

    /* The open record, which the lists write (records on the tape, tape.h). */
    int32_t *idx;
    double *val;

    /* What is left: the number of each column in it, -1 for one that went; the lines
     * it consists of; their vectors; its entries; and c0, without the input's. */
    int32_t *name;
    int32_t *row_of, *col_of;
    double *row_lo_left, *row_hi_left, *col_lo_left, *col_hi_left, *cost_left;
    int64_t *start_left;
    int32_t *cross_left;
    double *val_left;
    double *c0;
} SpFlat;

/* Whether rule `rule` (SP_BATCH_*) runs. */
SP_HD static inline bool sp_batch_applies(const SpFlat *f, int rule)
{
    return (f->rules >> rule & 1u) != 0;
}

#endif
