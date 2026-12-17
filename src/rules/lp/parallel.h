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
#include "schedule/rule.h"

/* Groups of lines (rows of a matrix) that are multiples of each other. Every group
 * has at least two members, in increasing order; the first is its leader. Groups
 * come in increasing order of their leaders. pivot[k] is the pivot of member[k]
 * (pf_parallel_pivot) as the grouping read it: member k is pivot[k] / pivot[l]
 * times member l, the ratio the grouping compared them with. */
typedef struct
{
    int32_t *member; /* the members of every group, group after group */
    double *pivot;   /* the pivot of each member */
    int64_t *start;  /* group g is member[start[g]] .. member[start[g + 1] - 1] */
    int64_t count;   /* number of groups */
} PfParallelGroups;

/* The coefficient of the smallest column of a nonempty line. Lines are unsorted;
 * this one coefficient, the same entry in every multiple of the line, scales its
 * hash and gives the ratios between its multiples. */
double pf_parallel_pivot(const PfMatrix *M, int32_t line);

/* Groups the given lines of M (nonempty, in increasing order) that are multiples of
 * each other. With `extra`, extra[line] counts as one more coefficient, which must
 * follow the same ratio (the cost of a column). With `marked` (M->rows bytes), only
 * the groups that hold a marked line are returned. Lines are hashed after scaling
 * by their pivots (see parallel_rows.c), sorted by hash, and lines with equal
 * hashes compared, as the primitives compare them, with the leader of each group,
 * scattered: a line is ratio times the leader, the ratio of their pivots. */
PfStatus pf_parallel_groups(const PfMatrix *M, const double *extra,
                            const int32_t *lines, int64_t count,
                            const uint8_t *marked, const PfNumerics *nm,
                            PfParallelGroups *groups);

/* The groups a rule acts on: the groups of all eligible lines of M that hold an
 * eligible candidate. Other groups were there, unchanged, when the rule last ran.
 * The hashes are kept in the rule's state (`state`, or none with NULL): the first
 * run with an eligible candidate hashes every eligible line, a later one its
 * candidates only, which are all the lines whose entries (or extra coefficient, or
 * eligibility) changed since, and compares only the lines that share a candidate's
 * hash. On the workspace's pool, many lines are hashed and the index sorted in
 * parts, with the same result (parallel_rows.c). */
PfStatus pf_parallel_find(const PfWorkspace *ws, const PfMatrix *M,
                          const double *extra, const int32_t *candidates,
                          int64_t count,
                          bool (*eligible)(const PfWorkspace *ws, int32_t line),
                          PfRuleState **state, PfParallelGroups *groups);

void pf_parallel_groups_free(PfParallelGroups *groups);

#endif
