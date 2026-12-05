/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What the parallel rows and parallel columns rules share: finding the rows of a
 * matrix that are multiples of each other. The rows rule passes A; the columns rule
 * passes A', whose rows are the columns of A, with the costs as an extra
 * coefficient. Defined in parallel_rows.c. */

#ifndef PF_RULES_PARALLEL_H
#define PF_RULES_PARALLEL_H

#include "core/workspace.h"

/* Groups of lines (rows of a matrix) that are multiples of each other. Every group
 * has at least two members, in increasing order; the first is its leader. Groups
 * come in increasing order of their leaders. */
typedef struct
{
    int32_t *member; /* the members of every group, group after group */
    int64_t *start;  /* group g is member[start[g]] .. member[start[g + 1] - 1] */
    int64_t count;   /* number of groups */
} PfParallelGroups;

/* Line i of M is `ratio` times line p: same pattern, and every pair of coefficients
 * passes pf_proportional, as the primitives check it. */
bool pf_parallel_multiple(const PfMatrix *M, int32_t i, int32_t p, double ratio,
                          const PfNumerics *nm);

/* Groups the given lines of M (nonempty, in increasing order) that are multiples of
 * each other. With `extra`, extra[line] counts as one more coefficient, which must
 * follow the same ratio (the cost of a column). With `marked` (M->rows bytes), only
 * the groups that hold a marked line are returned. Lines are hashed after scaling
 * (see parallel_rows.c), sorted by hash, and lines with equal hashes compared with
 * pf_parallel_multiple against the leader of each group. */
PfStatus pf_parallel_groups(const PfMatrix *M, const double *extra,
                            const int32_t *lines, int64_t count,
                            const uint8_t *marked, const PfNumerics *nm,
                            PfParallelGroups *groups);

/* The groups a rule acts on: the groups of all eligible lines of M that hold an
 * eligible candidate. Other groups were there, unchanged, when the rule last ran.
 * Without an eligible candidate nothing is hashed. */
PfStatus pf_parallel_find(const PfWorkspace *ws, const PfMatrix *M,
                          const double *extra, const int32_t *candidates,
                          int64_t count,
                          bool (*eligible)(const PfWorkspace *ws, int32_t line),
                          PfParallelGroups *groups);

void pf_parallel_groups_free(PfParallelGroups *groups);

#endif
