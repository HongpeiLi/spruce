/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The rows and columns of rules' first runs (design §9): every line that can act,
 * in increasing order, made once, for the first first run that needs them, and
 * brought up to date for each next one, so that a first run costs what can act and
 * not the size of the problem. The rows are every live row. The columns are every
 * live column but the empty coordinates of direct cones: live columns of a direct
 * cone with no entry in A, Q, R or G, which no rule but a conic one acts on, and a
 * conic rule reads through their cones. Such a coordinate stays so until it leaves
 * its cone, since no primitive gives a column without entries one
 * (design §6.5); leaving, it is reported released (SP_COL_RELEASED), and joins.
 * The columns may also hold coordinates that became empty since: lines that cannot
 * act are allowed, lines that can are all there. */

#ifndef SP_FIRST_LINES_H
#define SP_FIRST_LINES_H

#include "core/workspace.h"

typedef struct
{
    SpIntVec rows, cols;             /* in increasing order */
    int32_t rows_seen;               /* the rows looked at, [0, rows_seen) */
    bool cols_made, watching;        /* and the subscriber to releases */
    int32_t releases;                /* that subscriber, while watching */
    SpIntVec taken_rows, taken_cols; /* scratch: the released columns */
} SpFirstLines;

/* The rows of first runs: those removed since leave, the live rows generated since
 * join, after the others as their indices are. A zeroed SpFirstLines has none. */
SpStatus sp_first_rows(SpFirstLines *lines, const SpWorkspace *ws);

/* The columns of first runs, made or brought up to date: those removed since leave,
 * the live coordinates released since join. Making them subscribes to releases when
 * an empty coordinate is left out. */
SpStatus sp_first_cols(SpFirstLines *lines, SpWorkspace *ws);

void sp_first_lines_free(SpFirstLines *lines);

#endif
