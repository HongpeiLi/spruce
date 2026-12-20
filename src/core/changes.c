/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "changes.h"

#include <string.h>

static void free_pending(SpPending *lines)
{
    free(lines->pending);
    for (int32_t s = 0; s < SP_MAX_SUBSCRIBERS; ++s) sp_int_free(&lines->list[s]);
}

void sp_changes_free(SpChanges *changes)
{
    free_pending(&changes->rows);
    free_pending(&changes->cols);
    free_pending(&changes->cones);
    free_pending(&changes->affine);
    memset(changes, 0, sizeof(*changes));
}

int32_t sp_changes_subscribe(SpChanges *changes, uint32_t watches)
{
    if (changes->subscribers == SP_MAX_SUBSCRIBERS) return -1;
    const int32_t s = changes->subscribers++;
    for (int32_t kind = 0; kind < SP_CHANGE_KINDS; ++kind)
        if (watches & SP_CHANGE(kind))
            changes->watching[kind] |= (SpSubscribers) 1 << s;
    return s;
}

void sp_changes_unsubscribe(SpChanges *changes, int32_t subscriber)
{
    const SpSubscribers others = (SpSubscribers) ~((SpSubscribers) 1 << subscriber);
    for (int32_t kind = 0; kind < SP_CHANGE_KINDS; ++kind)
        changes->watching[kind] &= others;
}

static void take(SpPending *lines, int32_t s, SpIntVec *out)
{
    SpIntVec *list = &lines->list[s];
    const SpSubscribers others = (SpSubscribers) ~((SpSubscribers) 1 << s);
    for (int64_t k = 0; k < list->count; ++k)
        lines->pending[list->data[k]] &= others;
    const SpIntVec taken = *list;
    *list = *out;
    list->count = 0;
    *out = taken;
}

void sp_changes_take(SpChanges *changes, int32_t subscriber, SpIntVec *rows,
                     SpIntVec *cols)
{
    take(&changes->rows, subscriber, rows);
    take(&changes->cols, subscriber, cols);
}

void sp_changes_take_conic(SpChanges *changes, int32_t subscriber, SpIntVec *cones,
                           SpIntVec *affine)
{
    take(&changes->cones, subscriber, cones);
    take(&changes->affine, subscriber, affine);
}

/* Covers the lines up to `id`, at least doubling, so that lines reported in
 * increasing order, such as rows generated one at a time, cost amortized constant
 * time. */
static bool cover(SpPending *lines, int32_t id)
{
    int64_t count = lines->count > 0 ? 2 * lines->count : 1024;
    if (count <= id) count = (int64_t) id + 1;
    SpSubscribers *grown =
        realloc(lines->pending, (size_t) count * sizeof(SpSubscribers));
    if (!grown) return false;
    memset(grown + lines->count, 0,
           (size_t) (count - lines->count) * sizeof(SpSubscribers));
    lines->pending = grown;
    lines->count = count;
    return true;
}

void sp_changes_mark(SpChanges *changes, SpChangeKind kind, int32_t id)
{
    SpPending *lines = sp_changes_lines(changes, kind);
    if (id >= lines->count && !cover(lines, id))
    {
        changes->failed = true;
        return;
    }
    SpSubscribers fresh = changes->watching[kind] & ~lines->pending[id];
    lines->pending[id] |= fresh;
    for (int32_t s = 0; fresh != 0; ++s, fresh >>= 1)
        if ((fresh & 1u) && sp_int_push(&lines->list[s], id) != SP_OK)
            changes->failed = true;
}
