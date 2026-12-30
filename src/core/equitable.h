/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The coarsest equitable partition of the problem: classes of rows, of columns and
 * of direct cones whose members nothing in the data tells apart.
 *
 * A partition is equitable when the lines of a class agree in their own data (the
 * sides of a row; the bounds and the cost of a column; the type and sizes of a cone)
 * and in the sum of their coefficients in every class of the lines they cross:
 *
 *   - rows i, i' of a class: sum of A_ij over the columns j of any class;
 *   - columns j, j' of a class: sum of A_ij over the rows i of any class, sum of
 *     Q_jk over the columns k of any class, and the entries themselves in every row
 *     of R and of G, each of which stands alone;
 *   - cones of a class: the classes of their coordinates, slot by slot.
 *
 * Averaging a point over the classes then keeps it feasible and costs nothing where
 * it is convex, so that the columns of a class may take one value (fold, in
 * primitives.h). A column of Q takes part only where its diagonal entry dominates
 * its row (sp_quad_dominant): averaging such columns cannot raise x'Qx whatever the
 * rest of Q is, so that no convexity is assumed. R enters through its rows, on which
 * averaging changes nothing: the sign of D is not read. */

#ifndef SP_EQUITABLE_H
#define SP_EQUITABLE_H

#include "workspace.h"

/* Disjoint classes of lines, of two members or more each: class k holds the lines
 * member[start[k] .. start[k + 1]), and its first member stands for it. */
typedef struct
{
    int32_t count;
    const int32_t *start; /* [count + 1], from 0 */
    const int32_t *member;
} SpClasses;

/* Whether the diagonal entry of row j of Q is at least the sum of the magnitudes of
 * the others, up to the rounding of the sum; so for a column outside Q. For columns
 * that all are,
 *
 *     v'Qv >= sum_j v_j^2 (Q_jj - sum_{k != j} |Q_jk|) >= 0
 *
 * for every v on them, however Q is elsewhere. */
bool sp_quad_dominant(const SpWorkspace *ws, int32_t j);

/* The classes of two lines or more, each in increasing order, the classes in the
 * order of their first lines. Coordinates of direct cones are in none: those of a
 * class of cones go with their cones, slot by slot. */
typedef struct
{
    SpClasses rows, cols, cones;
    int32_t *data; /* the storage of the three */
} SpPartition;

/* The coarsest equitable partition of the live problem, by colour refinement: from
 * the lines' own data, classes split by the sums above until none does, in
 * O((nnz + lines) log lines), and in about two passes over the entries where nearly
 * every line differs from the others. The sums are compared modulo a prime
 * (modular.h): exactly, but for a chance of about lines^2 / 2^61, and whatever their
 * order, so that the partition does not depend on the storage. The passes over all
 * lines run on the workspace's pool; the result is the same without.
 *
 * `cols`, the columns to look at, may leave out empty coordinates of direct cones
 * (SpContext); NULL for every column. Without `whole`, a linear program whose rows,
 * or whose columns, all differ has no class at all: the lines of the other sort that
 * could still join are equal entry by entry, and the rules of parallel rows and
 * columns merge them; so the search ends as soon as either sort is told apart. */
SpStatus sp_equitable_partition(const SpWorkspace *ws, const int32_t *cols,
                                int64_t n_cols, bool whole, SpPartition *out);

void sp_partition_free(SpPartition *partition);

#endif
