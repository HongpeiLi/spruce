/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "stack.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define PF_ALLOCA(bytes) __builtin_alloca(bytes)
#elif defined(_MSC_VER)
#include <malloc.h>
#define PF_ALLOCA(bytes) _alloca(bytes)
#endif

enum
{
    PF_STACK_PAGE = 16384, /* a multiple of every page size below it */
    PF_STACK_HEAD = 256    /* the room left above the work, under the boundary */
};

void pf_on_stack(void (*work)(void *context), void *context)
{
#ifdef PF_ALLOCA
    /* The gap takes the stack from here down to PF_STACK_HEAD bytes below the next
     * multiple of PF_STACK_PAGE, up to the few bytes of this frame. */
    volatile char here = 0;
    const uintptr_t at = (uintptr_t) &here;
    const size_t gap = (size_t) ((at + PF_STACK_HEAD) % PF_STACK_PAGE);
    volatile char *room = PF_ALLOCA(gap + 1);
    room[0] = here;
#endif
    work(context);
}
