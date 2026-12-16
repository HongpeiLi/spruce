/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "changes.h"

#include <string.h>

static void free_pending(PfPending *lines)
{
    free(lines->pending);
    for (int32_t s = 0; s < PF_MAX_SUBSCRIBERS; ++s) pf_int_free(&lines->list[s]);
}

void pf_changes_free(PfChanges *changes)
{
    free_pending(&changes->rows);
    free_pending(&changes->cols);
    free_pending(&changes->cones);
    free_pending(&changes->affine);
    memset(changes, 0, sizeof(*changes));
}

int32_t pf_changes_subscribe(PfChanges *changes, uint32_t watches)
{
    if (changes->subscribers == PF_MAX_SUBSCRIBERS) return -1;
    const int32_t s = changes->subscribers++;
    for (int32_t kind = 0; kind < PF_CHANGE_KINDS; ++kind)
        if (watches & PF_CHANGE(kind))
            changes->watching[kind] |= (PfSubscribers) 1 << s;
    return s;
}

void pf_changes_unsubscribe(PfChanges *changes, int32_t subscriber)
{
    const PfSubscribers others = (PfSubscribers) ~((PfSubscribers) 1 << subscriber);
    for (int32_t kind = 0; kind < PF_CHANGE_KINDS; ++kind)
        changes->watching[kind] &= others;
}

static void take(PfPending *lines, int32_t s, PfIntVec *out)
{
    PfIntVec *list = &lines->list[s];
    const PfSubscribers others = (PfSubscribers) ~((PfSubscribers) 1 << s);
    for (int64_t k = 0; k < list->count; ++k)
        lines->pending[list->data[k]] &= others;
    const PfIntVec taken = *list;
    *list = *out;
    list->count = 0;
    *out = taken;
}

void pf_changes_take(PfChanges *changes, int32_t subscriber, PfIntVec *rows,
                     PfIntVec *cols)
{
    take(&changes->rows, subscriber, rows);
    take(&changes->cols, subscriber, cols);
}

void pf_changes_take_conic(PfChanges *changes, int32_t subscriber, PfIntVec *cones,
                           PfIntVec *affine)
{
    take(&changes->cones, subscriber, cones);
    take(&changes->affine, subscriber, affine);
}

/* Covers the lines up to `id`, at least doubling, so that lines reported in
 * increasing order, such as rows generated one at a time, cost amortized constant
 * time. */
static bool cover(PfPending *lines, int32_t id)
{
    int64_t count = lines->count > 0 ? 2 * lines->count : 1024;
    if (count <= id) count = (int64_t) id + 1;
    PfSubscribers *grown =
        realloc(lines->pending, (size_t) count * sizeof(PfSubscribers));
    if (!grown) return false;
    memset(grown + lines->count, 0,
           (size_t) (count - lines->count) * sizeof(PfSubscribers));
    lines->pending = grown;
    lines->count = count;
    return true;
}

void pf_changes_mark(PfChanges *changes, PfChangeKind kind, int32_t id)
{
    PfPending *lines = pf_changes_lines(changes, kind);
    if (id >= lines->count && !cover(lines, id))
    {
        changes->failed = true;
        return;
    }
    PfSubscribers fresh = changes->watching[kind] & ~lines->pending[id];
    lines->pending[id] |= fresh;
    for (int32_t s = 0; fresh != 0; ++s, fresh >>= 1)
        if ((fresh & 1u) && pf_int_push(&lines->list[s], id) != PF_OK)
            changes->failed = true;
}
