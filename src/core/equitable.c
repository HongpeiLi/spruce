/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Colour refinement (Weisfeiler and Leman; Hopcroft; for linear programs Grohe,
 * Kersting, Mladenov and Selman, 2014), with sums of coefficients in place of counts
 * of edges.
 *
 * Every line has a name, a number modulo a prime (modular.h), and a sum,
 *
 *     own data + sum over its entries a, in the line u, of name(u) a
 *
 * modulo that prime. The lines of one name are a class; two lines agree in the sum
 * of their entries in every class exactly when their sums are equal, but for the
 * odds of a random linear form.
 *
 *   1. Rounds. Each line's name becomes its sum, scrambled: the lines of a class
 *      then agree on the classes of the round before. A round reads the matrices in
 *      order, in parts on a pool, and knows no classes, only about how many names
 *      there are; the rounds end once they tell few more lines apart. Two or three
 *      tell nearly every line of a problem without symmetry from the others.
 *   2. Classes. One sort brings equal names together. A line with a name of its own
 *      is done with: it is in no class, and nothing is kept for it. Only the lines
 *      of classes of two or more, the open ones, go on.
 *   3. Splits. The open lines are summed; a class whose sums differ splits, its
 *      largest part keeping the name, and only the lines that cross a renamed line
 *      are looked at again, until no class splits. A line is renamed at most
 *      log2(lines) times, and costs its entries each time the sums hear of it
 *      (push), or, when many lines are renamed at once, the open lines are summed
 *      anew (pull). The lines renamed into the smallest classes go first, and the
 *      others wait: a line with a name of its own keeps it, and tells the most
 *      apart. Along a chain or across a mesh, whose ends or edges tell its lines
 *      apart one after the other, a line is then renamed about once.
 *
 * A direct cone joins another whole, slot by slot, and is one line here: its sum
 * adds up those of its coordinates, each times a number that stands for its slot,
 * and the name of a coordinate is its cone's times that of its slot. */

#include "equitable_internal.h"

#include "options/options.h"

#include <math.h>

bool sp_quad_dominant(const SpWorkspace *ws, int32_t j)
{
    if (!(ws->col_tag[j] & SP_COL_IN_Q)) return true;
    const int32_t *cols = sp_matrix_cols(&ws->Q, j);
    const double *vals = sp_matrix_vals(&ws->Q, j);
    double diagonal = 0.0, others = 0.0;
    for (int64_t k = 0; k < sp_matrix_len(&ws->Q, j); ++k)
        if (cols[k] == j)
            diagonal = vals[k];
        else
            others += fabs(vals[k]);
    return diagonal >= others - sp_residue(others, &ws->nm);
}

/* ---- Storage ------------------------------------------------------------ */

static void side_free(Side *x)
{
    sp_int_free(&x->part);
    free(x->own);
    free(x->name);
    free(x->seat);
    free(x->heard);
    sp_equitable_classes_free(&x->classes);
    sp_int_free(&x->touched);
    for (int size = 0; size < SP_SIZES; ++size) sp_int_free(&x->waiting[size]);
}

static void refinement_free(Refinement *r)
{
    side_free(&r->rows);
    side_free(&r->cols);
    side_free(&r->cones);
    free(r->items);
    free(r->scratch);
    free(r->groups);
    sp_int_free(&r->split);
}

static bool side_init(Side *x, uint32_t kind, int32_t lines)
{
    const size_t n = (size_t) lines + 1;
    x->kind = kind;
    x->own = calloc(n, sizeof(uint64_t));
    x->name = calloc(n, sizeof(uint64_t));
    x->seat = calloc(n, sizeof(Seat));
    x->heard = calloc(n, sizeof(uint64_t));
    return x->own && x->name && x->seat && x->heard;
}

/* ---- Pulls -------------------------------------------------------------- */

/* The sum that more than half of the lines of class c have, by the vote of Boyer and
 * Moore, or some line's when none has as many. */
static uint64_t common_sum(const Side *x, int32_t c)
{
    const int32_t *line = x->classes.line + x->classes.first[c];
    uint64_t sum = 0;
    int32_t lead = 0;
    for (int32_t k = 0; k < x->classes.size[c]; ++k)
    {
        const uint64_t other = x->seat[line[k]].sum;
        if (lead == 0) sum = other;
        lead += other == sum ? 1 : -1;
    }
    return sum;
}

/* Sums the open lines of x anew: a class takes the sum most of its lines have, and
 * the others are touched. */
static bool pull_side(const Refinement *r, Side *x)
{
    const Classes *classes = &x->classes;
    if (classes->open == 0) return true;
    sp_equitable_sums(r, x);
    for (int32_t c = 1; c <= classes->count; ++c)
    {
        const int32_t *line = classes->line + classes->first[c];
        const int32_t size = classes->size[c];
        if (size == 0) continue;
        const uint64_t sum = classes->common[c] = common_sum(x, c);
        for (int32_t k = 0; k < size; ++k)
            if (x->seat[line[k]].sum != sum && !touch(x, line[k], 0)) return false;
    }
    return true;
}

/* No line of x waits any more: the sums are to be made of the names as they are. */
static void clear_waiting(const Refinement *r, Side *x)
{
    for (int size = 0; size < SP_SIZES; ++size)
    {
        for (int64_t k = 0; k < x->waiting[size].count; ++k)
        {
            const int32_t v = x->waiting[size].data[k];
            if (x->kind == NAME_CONE && x->heard[v]) sp_equitable_name_coords(r, v);
            x->heard[v] = 0;
        }
        x->waiting[size].count = 0;
    }
}

static bool pull(Refinement *r)
{
    clear_waiting(r, &r->rows);
    clear_waiting(r, &r->cols);
    clear_waiting(r, &r->cones);
    return pull_side(r, &r->rows) && pull_side(r, &r->cols) &&
           pull_side(r, &r->cones);
}

/* ---- Pushes ------------------------------------------------------------- */

/* The sums of the open rows that column j crosses follow the change of its name. */
static bool push_to_rows(Refinement *r, int32_t j, uint64_t change)
{
    const SpMatrix *AT = &r->ws->AT;
    const int32_t *rows = sp_matrix_cols(AT, j);
    const double *vals = sp_matrix_vals(AT, j);
    for (int64_t k = 0; k < sp_matrix_len(AT, j); ++k)
        if (r->rows.seat[rows[k]].cls &&
            !touch(&r->rows, rows[k], sp_mod_mul(change, sp_mod_double(vals[k]))))
            return false;
    return true;
}

/* The same for the open columns that line u of M crosses, and for the open cones
 * that those in cones belong to. */
static bool push_to_cols(Refinement *r, const SpMatrix *M, int32_t u,
                         uint64_t change)
{
    const int32_t *cols = sp_matrix_cols(M, u);
    const double *vals = sp_matrix_vals(M, u);
    const int32_t *cone = r->cones.classes.open > 0 ? r->ws->cones.col_cone : NULL;
    for (int64_t k = 0; k < sp_matrix_len(M, u); ++k)
    {
        const int32_t j = cols[k];
        const bool in_cone = cone && cone[j] >= 0;
        const int32_t v = in_cone ? cone[j] : j;
        Side *x = in_cone ? &r->cones : &r->cols;
        if (!x->seat[v].cls) continue;
        const uint64_t term = sp_mod_mul(change, sp_mod_double(vals[k]));
        if (!touch(x, v, in_cone ? sp_mod_mul(term, r->cols.own[j]) : term))
            return false;
    }
    return true;
}

static bool push_col(Refinement *r, int32_t j, uint64_t change)
{
    return push_to_rows(r, j, change) && (!(r->ws->col_tag[j] & SP_COL_IN_Q) ||
                                          push_to_cols(r, &r->ws->Q, j, change));
}

/* The sums of all the open lines that line v of x crosses hear of its name, and so
 * do the coordinates of a cone. */
static bool push_line(Refinement *r, Side *x, int32_t v)
{
    const uint64_t change = sp_mod_sub(x->name[v], x->heard[v]);
    x->heard[v] = 0;
    if (x->kind == NAME_ROW) return push_to_cols(r, &r->ws->A, v, change);
    if (x->kind == NAME_COL) return push_col(r, v, change);
    const int32_t *coords = sp_cone_coords(&r->ws->cones, v);
    bool ok = true;
    for (int32_t s = 0; s < r->ws->cones.cone[v].dim && ok; ++s)
    {
        const uint64_t slot = r->cols.own[coords[s]];
        if (!slot) continue;
        r->cols.name[coords[s]] = sp_mod_mul(x->name[v], slot);
        ok = push_col(r, coords[s], sp_mod_mul(change, slot));
    }
    return ok;
}

/* The entries of line v of x, which a push goes through. */
static int64_t entries_of(const Refinement *r, const Side *x, int32_t v)
{
    const SpWorkspace *ws = r->ws;
    if (x->kind == NAME_ROW) return sp_ws_row_len(ws, v);
    if (x->kind == NAME_COL)
        return sp_ws_col_len(ws, v) +
               (ws->col_tag[v] & SP_COL_IN_Q ? sp_matrix_len(&ws->Q, v) : 0);
    const int32_t *coords = sp_cone_coords(&ws->cones, v);
    int64_t entries = 0;
    for (int32_t s = 0; s < ws->cones.cone[v].dim; ++s)
        entries += sp_ws_col_len(ws, coords[s]);
    return entries;
}

/* Whether the open lines, which hold about their share of all entries, cost less to
 * sum anew than those that wait with classes of this size do to push: each entry
 * pushed reaches a line on its own. */
static bool pull_pays(const Refinement *r, int size)
{
    const Side *sides[3] = {&r->rows, &r->cols, &r->cones};
    double pushed = 0.0, lines = 0.0, open = 0.0;
    for (int s = 0; s < 3; ++s)
    {
        const Side *x = sides[s];
        const SpIntVec *waiting = &x->waiting[size];
        for (int64_t k = 0; k < waiting->count; ++k)
            if (x->heard[waiting->data[k]])
                pushed += (double) entries_of(r, x, waiting->data[k]);
        lines += (double) x->part.count;
        open += x->classes.open;
    }
    const double entries = 2.0 * (double) r->ws->A.nnz + (double) r->ws->Q.nnz;
    return entries * open < sp_fixed.folding_push_cost * pushed * lines;
}

/* The lines of x that wait with classes of this size, in increasing order, in which
 * the matrices hold them; NULL without memory. */
static const int32_t *in_order(Refinement *r, const Side *x, int size)
{
    const SpIntVec *waiting = &x->waiting[size];
    if (waiting->count < sp_fixed.folding_short_sort) return waiting->data;
    if (sp_grow((void **) &r->scratch, &r->scratch_capacity, waiting->count,
                sizeof(Item)) != SP_OK)
        return NULL;
    return sp_pool_sort(r->ws->pool, waiting->data, r->scratch, waiting->count,
                        sizeof(int32_t), 0);
}

/* The open lines hear of those that wait with classes of this size, or of all. */
static bool update(Refinement *r, int size)
{
    Side *sides[3] = {&r->rows, &r->cols, &r->cones};
    if (pull_pays(r, size)) return pull(r);
    for (int s = 0; s < 3; ++s)
    {
        Side *x = sides[s];
        const int64_t count = x->waiting[size].count;
        const int32_t *line = count > 0 ? in_order(r, x, size) : NULL;
        if (count > 0 && !line) return false;
        for (int64_t k = 0; k < count; ++k)
            if (x->heard[line[k]] && !push_line(r, x, line[k])) return false;
        x->waiting[size].count = 0;
    }
    return true;
}

/* The least size that a line waits with; SP_SIZES when none does. */
static int next_size(const Refinement *r)
{
    int size = 0;
    while (size < SP_SIZES && r->rows.waiting[size].count == 0 &&
           r->cols.waiting[size].count == 0 && r->cones.waiting[size].count == 0)
        ++size;
    return size;
}

/* ---- The refinement ----------------------------------------------------- */

/* The live direct cones that another resembles in its own data take part: of the
 * others, and of their coordinates, there is nothing to look at. */
static bool start_cones(Refinement *r)
{
    const SpCones *c = &r->ws->cones;
    Side *x = &r->cones;
    const int32_t count = c->col_cone ? c->count : 0;
    if (!side_init(x, NAME_CONE, count)) return false;
    for (int32_t k = 0; k < count; ++k)
        if (c->cone[k].live && !c->cone[k].affine &&
            sp_int_push(&x->part, k) != SP_OK)
            return false;
    if (x->part.count < 2) x->part.count = 0;
    sp_equitable_own(r, x);
    if (!sp_equitable_open(r, x)) return false;
    int64_t kept = 0;
    for (int64_t k = 0; k < x->part.count; ++k)
    {
        const int32_t cone = x->part.data[k];
        if (x->seat[cone].cls)
            x->part.data[kept++] = cone;
        else
            x->name[cone] = 0;
        x->seat[cone].cls = 0;
    }
    x->part.count = kept;
    for (int64_t k = 0; k < kept; ++k) sp_equitable_name_coords(r, x->part.data[k]);
    sp_equitable_classes_free(&x->classes);
    return true;
}

/* The live lines that take part: of the columns, those outside direct cones but for
 * the columns of Q that their diagonal entries do not dominate. */
static bool start(Refinement *r, const int32_t *cols, int64_t n_cols)
{
    const SpWorkspace *ws = r->ws;
    const int64_t count = cols ? n_cols : ws->n;
    SpIntVec *rows = &r->rows.part, *columns = &r->cols.part;
    if (!side_init(&r->rows, NAME_ROW, ws->m) ||
        !side_init(&r->cols, NAME_COL, ws->n) || !start_cones(r) ||
        sp_int_reserve(rows, ws->live_rows) != SP_OK ||
        sp_int_reserve(columns, count) != SP_OK)
        return false;
    for (int32_t i = 0; i < ws->m; ++i)
        if (sp_ws_row_live(ws, i)) rows->data[rows->count++] = i;
    for (int64_t k = 0; k < count; ++k)
    {
        const int32_t j = cols ? cols[k] : (int32_t) k;
        if (sp_ws_col_live(ws, j) && !(ws->col_tag[j] & SP_COL_IN_CONE) &&
            sp_quad_dominant(ws, j))
            columns->data[columns->count++] = j;
    }
    sp_equitable_own(r, &r->rows);
    sp_equitable_own(r, &r->cols);
    return true;
}

/* About the number of names the lines of x have, by linear counting: of the bits of
 * a map of eight or more per line, those that no name sets. Negative without
 * memory. */
static double count_names(const Side *x)
{
    int64_t bits = 1024;
    while (bits < 8 * x->part.count) bits *= 2;
    uint64_t *map = calloc((size_t) bits / 64, sizeof(uint64_t));
    if (!map) return -1.0;
    int64_t clear = bits;
    for (int64_t k = 0; k < x->part.count; ++k)
    {
        const uint64_t at = x->name[x->part.data[k]] & (uint64_t) (bits - 1);
        const uint64_t bit = (uint64_t) 1 << (at & 63);
        clear -= (map[at >> 6] & bit) == 0;
        map[at >> 6] |= bit;
    }
    free(map);
    return (double) bits * log((double) bits / (double) clear);
}

/* The rounds, while one gives folding_growth of the lines a name more or doubles the
 * names, and more than that share is without a name of its own. A linear program
 * ends them once either sort has as many, *told (NULL otherwise): its lines may all
 * differ, and the names of the other sort are a pass behind. */
static bool rounds(Refinement *r, Side **told)
{
    Side *sides[3] = {&r->rows, &r->cols, &r->cones};
    const double share = sp_fixed.folding_growth;
    const double lines =
        (double) (r->rows.part.count + r->cols.part.count + r->cones.part.count);
    *told = NULL;
    for (double before = 0.0;;)
    {
        double names = 0.0;
        for (int k = 0; k < 3; ++k)
        {
            Side *x = sides[k];
            if (x->part.count == 0) continue;
            sp_equitable_round(r, x);
            const double count = count_names(x);
            if (count < 0.0) return false;
            names += count;
            if (r->leaves_equals && count >= (1.0 - share) * (double) x->part.count)
            {
                *told = x;
                return true;
            }
        }
        if ((names - before < share * lines && names < 2.0 * before) ||
            names >= (1.0 - share) * lines)
            return true;
        before = names;
    }
}

/* Whether what is left could only join lines that are equal entry by entry. */
static bool only_equals(const Refinement *r)
{
    return r->leaves_equals &&
           (r->rows.classes.open == 0 || r->cols.classes.open == 0);
}

static bool refine(Refinement *r, const int32_t *cols, int64_t n_cols, bool whole)
{
    Side *told;
    if (!start(r, cols, n_cols)) return false;
    r->leaves_equals = !whole && r->ws->Q.rows == 0 && r->cones.part.count == 0;
    if (!rounds(r, &told)) return false;
    Side *first = told ? told : &r->cols;
    Side *second = first == &r->cols ? &r->rows : &r->cols;
    if (!sp_equitable_open(r, first)) return false;
    if (r->leaves_equals && first->classes.open == 0) return true;
    if (told) sp_equitable_round(r, second);
    if (!sp_equitable_open(r, second) || !sp_equitable_open(r, &r->cones))
        return false;
    bool ok = only_equals(r) || pull(r);
    for (int size = 0; ok && size < SP_SIZES && !only_equals(r);)
    {
        ok = sp_equitable_split(r, &r->rows) && sp_equitable_split(r, &r->cols) &&
             sp_equitable_split(r, &r->cones);
        size = next_size(r);
        if (ok && size < SP_SIZES) ok = update(r, size);
    }
    return ok;
}

/* ---- The result --------------------------------------------------------- */

/* The open classes of x, written from `out` on: the starts, then the members.
 * Returns the room they take. */
static int64_t write_classes(const Side *x, int32_t *rank, int32_t *out,
                             SpClasses *classes)
{
    const int64_t lines = x->classes.open > 0 ? x->part.count : 0;
    int32_t count = 0;
    memset(rank, 0, ((size_t) x->classes.count + 1) * sizeof(int32_t));
    for (int64_t k = 0; k < lines; ++k)
    {
        const int32_t c = x->seat[x->part.data[k]].cls;
        if (c == 0 || rank[c]) continue;
        rank[c] = ++count;
        out[count] = x->classes.size[c];
    }
    out[0] = 0;
    for (int32_t k = 0; k < count; ++k) out[k + 1] += out[k];
    const int64_t members = out[count];
    int32_t *member = out + count + 1;
    /* the starts move on as the members are written, then back */
    for (int64_t k = 0; k < lines; ++k)
    {
        const int32_t v = x->part.data[k], c = rank[x->seat[v].cls];
        if (c) member[out[c - 1]++] = v;
    }
    for (int32_t k = count; k > 0; --k) out[k] = out[k - 1];
    out[0] = 0;
    *classes = (SpClasses) {count, out, member};
    return count + 1 + members;
}

static bool write_partition(Refinement *r, SpPartition *out)
{
    const Side *sides[3] = {&r->rows, &r->cols, &r->cones};
    SpClasses *classes[3] = {&out->rows, &out->cols, &out->cones};
    if (only_equals(r)) r->rows.classes.open = r->cols.classes.open = 0;
    int64_t room = 0;
    int32_t most = 0;
    for (int k = 0; k < 3; ++k)
    {
        const Classes *c = &sides[k]->classes;
        room += (int64_t) c->open + c->open / 2 + 2;
        most = c->count > most ? c->count : most;
    }
    int32_t *rank = malloc(((size_t) most + 1) * sizeof(int32_t));
    int32_t *at = out->data = malloc((size_t) room * sizeof(int32_t));
    const bool ok = rank && at;
    for (int k = 0; k < 3 && ok; ++k)
        at += write_classes(sides[k], rank, at, classes[k]);
    free(rank);
    return ok;
}

SpStatus sp_equitable_partition(const SpWorkspace *ws, const int32_t *cols,
                                int64_t n_cols, bool whole, SpPartition *out)
{
    memset(out, 0, sizeof(*out));
    Refinement r = {0};
    r.ws = ws;
    const bool ok = refine(&r, cols, n_cols, whole) && write_partition(&r, out);
    refinement_free(&r);
    if (!ok) sp_partition_free(out);
    return ok ? SP_OK : SP_NO_MEMORY;
}

void sp_partition_free(SpPartition *partition)
{
    free(partition->data);
    memset(partition, 0, sizeof(*partition));
}
