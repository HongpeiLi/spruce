/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The open classes of a refinement (equitable.c): the lines that share a name with
 * others, kept class after class, and the splits that tell them apart. */

#include "equitable_internal.h"

#include "options/options.h"

/* ---- Classes ------------------------------------------------------------ */

/* The bytes of a key worth sorting n items by, as a mask: enough that few differ and
 * share them. */
static uint32_t key_mask(int64_t n)
{
    uint32_t mask = 0xffffu;
    while (mask != 0xffffffffu && (int64_t) mask < 16 * n) mask = mask << 8 | 0xffu;
    return mask;
}

/* The items by key, stably, in `items` or `scratch`; NULL when memory runs out. */
static Item *sort_items(Refinement *r, int64_t n)
{
    Item *a = r->items;
    if (n < sp_fixed.folding_short_sort)
    {
        for (int64_t i = 1; i < n; ++i)
        {
            const Item x = a[i];
            int64_t j = i;
            for (; j > 0 && a[j - 1].key > x.key; --j) a[j] = a[j - 1];
            a[j] = x;
        }
        return a;
    }
    if (sp_grow((void **) &r->scratch, &r->scratch_capacity, n, sizeof(Item)) !=
        SP_OK)
        return NULL;
    return sp_pool_sort(r->ws->pool, a, r->scratch, n, sizeof(Item), 0);
}

/* The end of the items from `begin` on that have its key. */
static int64_t run_end(const Item *items, int64_t begin, int64_t n)
{
    int64_t end = begin + 1;
    while (end < n && items[end].key == items[begin].key) ++end;
    return end;
}

/* Brings the items of [begin, end), of one key, that are like the first of them
 * together at the front, and returns where they end: of one name, or, among the
 * lines of classes, of one class and sum. Nearly always they all are: others share
 * the key by chance (key_mask). */
static int64_t alike(const Side *x, Item *items, int64_t begin, int64_t end,
                     bool by_name)
{
    const int32_t v = items[begin].line;
    const Seat seat = x->seat[v];
    int64_t kept = begin + 1;
    for (int64_t k = begin + 1; k < end; ++k)
    {
        const Item item = items[k];
        const Seat *other = &x->seat[item.line];
        if (by_name ? x->name[item.line] != x->name[v]
                    : other->sum != seat.sum || other->cls != seat.cls)
            continue;
        items[k] = items[kept];
        items[kept++] = item;
    }
    return kept;
}

void sp_equitable_classes_free(Classes *c)
{
    free(c->line);
    free(c->first);
    free(c->size);
    free(c->common);
    free(c->group);
    memset(c, 0, sizeof(*c));
}

/* Room for the classes of `open` lines, of two or more each: a split adds to their
 * number only parts of two or more. */
static bool classes_init(Classes *c, int64_t open)
{
    const size_t lines = (size_t) open + 1, classes = lines / 2 + 1;
    c->line = malloc(lines * sizeof(int32_t));
    c->first = malloc(classes * sizeof(int32_t));
    c->size = malloc(classes * sizeof(int32_t));
    c->common = malloc(classes * sizeof(uint64_t));
    c->group = calloc(classes, sizeof(int32_t));
    return c->line && c->first && c->size && c->common && c->group;
}

bool sp_equitable_open(Refinement *r, Side *x)
{
    const int64_t n = x->part.count;
    const uint32_t mask = key_mask(n);
    if (sp_grow((void **) &r->items, &r->item_capacity, n + 1, sizeof(Item)) !=
        SP_OK)
        return false;
    for (int64_t k = 0; k < n; ++k)
        r->items[k] =
            (Item) {(uint32_t) x->name[x->part.data[k]] & mask, x->part.data[k]};
    Item *items = sort_items(r, n);
    if (!items) return false;
    int64_t shared = 0; /* the lines whose key another has */
    for (int64_t k = 0; k < n; ++k)
        shared += (k > 0 && items[k - 1].key == items[k].key) ||
                  (k + 1 < n && items[k + 1].key == items[k].key);
    Classes *c = &x->classes;
    if (shared == 0) return true;
    if (!classes_init(c, shared)) return false;
    for (int64_t b = 0; b < n;)
    {
        const int64_t end = run_end(items, b, n);
        for (int64_t e; b + 1 < end; b = e)
        {
            e = alike(x, items, b, end, true);
            if (e - b < 2) continue;
            ++c->count;
            c->first[c->count] = c->open;
            c->size[c->count] = (int32_t) (e - b);
            c->common[c->count] = SP_MOD_PRIME; /* no sum is */
            for (int64_t k = b; k < e; ++k)
            {
                x->seat[items[k].line] = (Seat) {0, c->count, c->open};
                c->line[c->open++] = items[k].line;
            }
        }
        b = end;
    }
    return true;
}

/* ---- Splits ------------------------------------------------------------- */

/* The touched lines whose sum left their class's, as items keyed by class and sum;
 * returns their number, -1 when memory runs out. */
static int64_t take_touched(Refinement *r, Side *x)
{
    if (sp_grow((void **) &r->items, &r->item_capacity, x->touched.count + 1,
                sizeof(Item)) != SP_OK)
        return -1;
    const uint32_t mask = key_mask(x->touched.count);
    int64_t n = 0;
    for (int64_t k = 0; k < x->touched.count; ++k)
    {
        const int32_t v = x->touched.data[k];
        Seat *seat = &x->seat[v];
        seat->cls = -seat->cls;
        if (seat->sum == x->classes.common[seat->cls]) continue;
        const uint64_t key = sp_mod_scramble(seat->sum + (uint64_t) seat->cls *
                                                             0x9e3779b97f4a7c15ull);
        r->items[n++] = (Item) {(uint32_t) key & mask, v};
    }
    x->touched.count = 0;
    return n;
}

/* The groups of the touched lines, those of one class and one sum together in the
 * sorted items, which it returns, and the groups of each class linked from
 * classes.group, the classes in r->split. */
static Item *make_groups(Refinement *r, Side *x)
{
    const int64_t n = take_touched(r, x);
    Item *items = n < 0 ? NULL : sort_items(r, n);
    r->n_groups = r->split.count = 0;
    for (int64_t b = 0; items && b < n;)
        for (const int64_t end = run_end(items, b, n); b < end;)
        {
            const int64_t e = alike(x, items, b, end, false);
            const int32_t c = x->seat[items[b].line].cls;
            int32_t *group = &x->classes.group[c];
            if (sp_grow((void **) &r->groups, &r->group_capacity, r->n_groups + 1,
                        sizeof(Group)) != SP_OK ||
                (!*group && sp_int_push(&r->split, c) != SP_OK))
                return NULL;
            r->groups[r->n_groups] = (Group) {b, (int32_t) (e - b), *group};
            *group = (int32_t) ++r->n_groups;
            b = e;
        }
    return items;
}

/* The `count` lines from place `first` on, a class from now on, take a new name, and
 * wait with those of classes of its size. */
static bool rename_lines(Side *x, int32_t first, int32_t count)
{
    int size = 0;
    while (count >> size > 1) ++size;
    SpIntVec *waiting = &x->waiting[size];
    if (sp_int_reserve(waiting, waiting->count + count) != SP_OK) return false;
    const uint64_t name = sp_mod_name(x->kind, x->names++);
    for (int32_t k = 0; k < count; ++k)
    {
        const int32_t v = x->classes.line[first + k];
        waiting->data[waiting->count++] = v;
        if (!x->heard[v]) x->heard[v] = x->name[v];
        x->name[v] = name;
    }
    return true;
}

/* The `count` lines from place `first` on, a part of class `number`, keep it, or,
 * when that is 0, are a new one; a line alone is in none. */
static void settle(Side *x, int32_t first, int32_t count, int32_t number,
                   uint64_t common)
{
    Classes *c = &x->classes;
    const bool kept = number != 0;
    if (count == 1)
    {
        c->size[number] = 0;
        --c->open;
        x->seat[c->line[first]].cls = 0;
        return;
    }
    if (!kept) number = ++c->count;
    c->first[number] = first;
    c->size[number] = count;
    c->common[number] = common;
    /* what is left of a large class is not gone through for every line it loses */
    for (int32_t p = first; !kept && p < first + count; ++p)
        x->seat[c->line[p]].cls = number;
}

/* Puts the lines of a group at the places that end at `end`, exchanged with those
 * there; returns where they begin. */
static int32_t place_group(Side *x, const Item *items, const Group *group,
                           int32_t end)
{
    int32_t *line = x->classes.line;
    for (int32_t k = 0; k < group->count; ++k)
    {
        const int32_t v = items[group->first + k].line, u = line[--end];
        line[x->seat[v].at] = u;
        x->seat[u].at = x->seat[v].at;
        line[end] = v;
        x->seat[v].at = end;
    }
    return end;
}

/* Class c splits into its groups and the lines in none, whose sum is still the
 * class's. The groups' lines move to the end of the class's places, group by group;
 * the largest part keeps the class's number and name. */
static bool split_class(const Refinement *r, Side *x, const Item *items, int32_t c)
{
    Classes *classes = &x->classes;
    const int32_t groups = classes->group[c], first = classes->first[c];
    const int32_t size = classes->size[c];
    const uint64_t common = classes->common[c];
    int32_t rest = size, largest = groups;
    for (int32_t g = groups; g; g = r->groups[g - 1].next)
    {
        rest -= r->groups[g - 1].count;
        if (r->groups[g - 1].count > r->groups[largest - 1].count) largest = g;
    }
    classes->group[c] = 0;
    if (r->groups[largest - 1].count == size)
    {
        classes->common[c] = x->seat[items[r->groups[largest - 1].first].line].sum;
        return true; /* the class moved as one */
    }
    if (r->groups[largest - 1].count <= rest) largest = 0;
    bool ok = true;
    int32_t end = first + size;
    for (int32_t g = groups; g && ok; g = r->groups[g - 1].next)
    {
        const Group *group = &r->groups[g - 1];
        end = place_group(x, items, group, end);
        ok = g == largest || rename_lines(x, end, group->count);
        settle(x, end, group->count, g == largest ? c : 0,
               x->seat[classes->line[end]].sum);
    }
    if (!ok || rest == 0) return ok;
    ok = !largest || rename_lines(x, first, rest);
    settle(x, first, rest, largest ? 0 : c, common);
    return ok;
}

bool sp_equitable_split(Refinement *r, Side *x)
{
    if (x->touched.count == 0) return true;
    const Item *items = make_groups(r, x);
    bool ok = items != NULL;
    for (int64_t k = 0; k < r->split.count && ok; ++k)
        ok = split_class(r, x, items, r->split.data[k]);
    return ok;
}
