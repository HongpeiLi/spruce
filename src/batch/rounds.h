/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The passes of the batch stage over a flat problem, with their records: what a
 * schedule is made of (batch.h). The problem opens, passes over the rows and over
 * the columns alternate, beginning and, once a column was fixed, ending with the
 * rows, and what is left is laid out as a problem of its own. */

#ifndef SP_ROUNDS_H
#define SP_ROUNDS_H

#include "api/stage.h"
#include "engine/engine.h"

typedef struct
{
    SpEngine *engine;
    const SpModel *input;
    SpFlat f;
    SpTape *tape;
    int64_t rows, cols, entries; /* left */
    int64_t offers;              /* rows that may give up a column */
    /* of the last pass over the columns and what the rows gave up before it: */
    int64_t found; /* its steps, */
    int64_t fixed; /* columns fixed, which the sides still hold, */
    int64_t alone; /* columns left with one entry, which a row may give up, */
    /* and what it left to the workspace stage (flat.h) */
    int64_t to_infinity, small_pivots;
    int64_t every[2]; /* the start of SpFlat.every */
    int64_t steps[SP_BATCH_RULE_COUNT];
} SpBatch;

/* Opens the linear program `input`, which outlives the tape, whose records name its
 * rows. Whatever the status, sp_batch_close follows. */
SpStatus sp_batch_open(SpBatch *b, const SpModel *input, const SpOptions *options,
                       SpPool *pool, SpTape *tape);
void sp_batch_close(SpBatch *b);

/* A pass over the rows: takes the columns that the last pass fixed out of their
 * sides, and drops the rows and sides that the bounds imply. SP_INFEASIBLE when a
 * row cannot be met. */
SpStatus sp_batch_rows(SpBatch *b);

/* After one over the rows, a pass over the columns: first the rows give up columns
 * that lie in no other, then the columns take the bounds that the rows imply, and
 * those that are settled go. SP_UNBOUNDED when the objective falls without limit
 * along a column. */
SpStatus sp_batch_cols(SpBatch *b);

/* The steps so far. */
int64_t sp_batch_steps(const SpBatch *b);

/* When the sides hold no column that went, after a pass over the rows or one over
 * the columns that fixed none: what is left, as a problem in the form of an input,
 * and the maps and counts of the stage whose tape it is. */
SpStatus sp_batch_leave(SpBatch *b, SpStage *stage, SpModel *left);

#endif
