/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The place of the stack (design §12.8).
 *
 * An access to a pair of words that straddles a page boundary costs Apple's cores
 * some forty cycles more than one that does not (16 KB pages), and a split access
 * costs on other processors as well. The compiler pairs adjacent words of a frame
 * (a struct a hot loop keeps, a spill) with single instructions, eight bytes off
 * the sixteen-byte grid, and where the stack lies depends on the caller: on the
 * size of the environment, of the arguments, on the frames above. One placement in
 * about a thousand puts such a pair across a boundary, and a rule then runs up to
 * six times slower in that process alone, on the same instructions.
 *
 * pf_on_stack runs its work with the stack a little below a 16 KB boundary, which
 * is also one of 4 KB pages and of 64 KB pages: the frames of the work meet no page
 * boundary in their first 4 KB, nor in their first 16 KB under pages of 16 KB or
 * more, whoever called. The entry points of the library and the pool's workers run
 * their work through it. */

#ifndef PF_STACK_H
#define PF_STACK_H

void pf_on_stack(void (*work)(void *context), void *context);

#endif
