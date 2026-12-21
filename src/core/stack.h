/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The place of the stack.
 *
 * A load or store of a pair of words that straddles a page boundary is slow on many
 * processors (Apple's cores, with 16 KB pages, among them). The compiler pairs
 * adjacent words of a frame (a struct a hot loop keeps, a spill) into single
 * instructions, eight bytes off the sixteen-byte grid, and where the stack lies
 * depends on the caller: on the size of the environment, of the arguments, on the
 * frames above. In a few placements such a pair crosses a boundary, and a hot loop
 * then runs several times slower in that process alone, on the same instructions.
 *
 * sp_on_stack runs its work with the stack a little below a 16 KB boundary, which
 * is also one of 4 KB pages and of 64 KB pages: the frames of the work meet no page
 * boundary in their first 4 KB, nor in their first 16 KB under pages of 16 KB or
 * more, whoever called. The entry points of the library and the pool's workers run
 * their work through it. */

#ifndef SP_STACK_H
#define SP_STACK_H

void sp_on_stack(void (*work)(void *context), void *context);

#endif
