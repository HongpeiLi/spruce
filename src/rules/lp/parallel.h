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

#include "core/vec.h"
#include "core/workspace.h"

/* Groups of lines (rows of a matrix) that are multiples of each other. Every group
 * has at least two members, in increasing order; the first is its leader. */
typedef struct
{
    int32_t *member; /* the members of every group, group after group */
    int64_t *start;  /* group g is member[start[g]] .. member[start[g + 1] - 1] */
    int64_t count;   /* number of groups */
} PfParallelGroups;

/* Marks set by pf_parallel_lines. */
enum
{
    PF_PARALLEL_CANDIDATE = 1,
    PF_PARALLEL_PARTNER = 2
};

/* Line i of M is `ratio` times line p: same pattern, and every pair of coefficients
 * passes pf_proportional, as the primitives check it. */
bool pf_parallel_multiple(const PfMatrix *M, int32_t i, int32_t p, double ratio,
                          const PfNumerics *nm);

/* The lines worth comparing for a set of candidates: every eligible candidate, and
 * every eligible line that could be a multiple of one. Such a line has the
 * candidate's length and crosses every line of MT the candidate crosses, so it lies
 * in the sparsest of them. The lines come out in increasing order and are marked in
 * `mark` (M->rows zeroed bytes) as PF_PARALLEL_CANDIDATE or PF_PARALLEL_PARTNER. */
PfStatus pf_parallel_lines(const PfWorkspace *ws, const PfMatrix *M,
                           const PfMatrix *MT, const int32_t *candidates,
                           int64_t count,
                           bool (*eligible)(const PfWorkspace *ws, int32_t line),
                           uint8_t *mark, PfIntVec *lines);

/* Groups the given lines of M (nonempty, in increasing order) that are multiples of
 * each other. With `extra`, extra[line] counts as one more coefficient, which must
 * follow the same ratio (the cost of a column). Lines are hashed after scaling (see
 * parallel_rows.c), sorted by hash, and lines with equal hashes compared with
 * pf_parallel_multiple against the leader of each group. */
PfStatus pf_parallel_groups(const PfMatrix *M, const double *extra,
                            const int32_t *lines, int64_t count,
                            const PfNumerics *nm, PfParallelGroups *groups);

void pf_parallel_groups_free(PfParallelGroups *groups);

#endif
