/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The records of many steps. A pass of the batch stage commits as many steps as
 * there are lines, and records those of one primitive together: one record whose
 * entries are items of a fixed number of entries each, one per step, in the order of
 * their lines. The passes write them (batch/bodies.h); the primitives invert them,
 * item by item, as they invert the records of their single steps (fix.c, bound.c,
 * substitute.c). Every row an item names is a row of the stage's input, which the
 * tape holds as its snapshots (sp_tape_name_rows); it may hold columns that went
 * before the step, which recovery has not reached yet and finds at zero. */

#ifndef SP_ITEMS_H
#define SP_ITEMS_H

/* x_j := v: (j, v) (1 when an earlier record asks for z_j, else 0; c_j). */
#define SP_FIX_ITEM 2

/* A tighter bound: (j, v) (side, previous bound) (row that proves it, its
 * coefficient of x_j). */
#define SP_BOUND_ITEM 3

/* The substitution of a column of one row through it, what is left of the row
 * carrying the bounds of x_j: (j, a_j) (row, b) (0, c_j). */
#define SP_SUBSTITUTE_ITEM 3

#endif
