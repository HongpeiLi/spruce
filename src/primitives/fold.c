/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* fold(rows, columns, cones): one line for each class of an equitable partition
 * (core/equitable.h).
 *
 * Why it loses nothing. Let x~ average a feasible x over the classes of columns. In
 * a class R of rows, of equal sides, row i of A x~ is the average of A x over R:
 * with a(R, C) the sum of a row of R over the columns of class C, both are the sum
 * over C of a(R, C) times the average of x in C, since |R| a(R, C) = |C| b(R, C) for
 * the sum b(R, C) of a column of C over the rows of R. So x~ is feasible: its rows
 * lie between their sides, its columns between their bounds, which are equal, its
 * cones hold averages of points of one cone, and R x and G x are what they were. It
 * costs no more: c'x~ = c'x, and, as Q commutes with the averaging,
 *
 *     x'Qx - x~'Qx~ = (x - x~)'Q(x - x~) >= 0,
 *
 * where x - x~ lives on the columns that joined, each dominated by its diagonal
 * entry (sp_quad_dominant). Hence some solution, or the certificate of there being
 * none, has one value per class of columns, and one column can stand for it: in the
 * rows that stay it takes the sum of the class's entries, and in the objective of
 * its costs and of its entries of Q; the bounds stay, as do the sides.
 *
 * Record: (0, the entry at which the classes of rows begin), then every class, those
 * of the columns first: the line that stands for it with the class's size, and the
 * others with 0. The coordinates of joined cones are classes of columns.
 *
 * Inverse. Every column of a class takes its value. The multiplier of its row, or
 * the normal of its bounds or cone, is the class's shared out evenly: with y_i =
 * y'_R / |R|, column j of C has (A'y)_j = sum_R b(R, C) y'_R / |R| = sum_R a(R, C)
 * y'_R / |C|, a |C|-th of the entry of the column that stood for it, as its cost and
 * its gradients through Q, R and G are; hence so is z_j. Signs, complementarity and
 * the value of a certificate stay. */

#include "primitives.h"

#include <stdlib.h>
#include <string.h>

/* The entries of two lines of a class, its first and another, in one class of the
 * lines they cross: their sums and those of their magnitudes. */
typedef struct
{
    double first, first_size, other, other_size;
    int32_t key;
} Sum;

/* What a worker sums lines with: per line crossed 1 + the place of its class's sums,
 * 0 elsewhere. */
typedef struct
{
    int32_t *place;
    Sum *sum;
    int64_t count, capacity;
} Sums;

typedef struct
{
    const SpWorkspace *ws;
    const SpClasses *rows;
    SpClasses cols;           /* those given, then the slots of the cones' */
    int32_t given;            /* the number of the former */
    int32_t *data;            /* the storage of cols */
    int32_t *row_to, *col_to; /* per line: the one that stands for it */
    int32_t crossed;          /* the lines of any sort are numbered below this */
    Sums *sums;               /* [workers] */
    int32_t workers;
    SpStatus status[SP_POOL_MOST_PARTS];
} Fold;

static void fold_free(Fold *f)
{
    free(f->data);
    free(f->row_to);
    free(f->col_to);
    for (int32_t w = 0; f->sums && w < f->workers; ++w)
    {
        free(f->sums[w].place);
        free(f->sums[w].sum);
    }
    free(f->sums);
}

/* ---- The classes -------------------------------------------------------- */

/* The cones of a class are live direct cones of one type and size. */
static bool cones_alike(const SpWorkspace *ws, const SpClasses *cones)
{
    const SpCones *c = &ws->cones;
    for (int32_t k = 0; k < cones->count; ++k)
        for (int32_t t = cones->start[k]; t < cones->start[k + 1]; ++t)
        {
            const int32_t a = cones->member[cones->start[k]], b = cones->member[t];
            if (b < 0 || b >= c->count || !c->cone[b].live || c->cone[b].affine ||
                c->cone[a].type != c->cone[b].type ||
                c->cone[a].dim != c->cone[b].dim ||
                c->cone[a].order != c->cone[b].order ||
                c->cone[a].alpha != c->cone[b].alpha)
                return false;
        }
    return true;
}

/* The classes of columns: `cols`, then one per slot of each class of cones. */
static SpStatus gather_cols(Fold *f, const SpClasses *cols, const SpClasses *cones)
{
    const SpCones *c = &f->ws->cones;
    int64_t count = cols->count, members = cols->start[cols->count];
    for (int32_t k = 0; k < cones->count; ++k)
    {
        const int64_t dim = c->cone[cones->member[cones->start[k]]].dim;
        count += dim;
        members += dim * (cones->start[k + 1] - cones->start[k]);
    }
    f->data = malloc((size_t) (count + 1 + members) * sizeof(int32_t));
    if (!f->data) return SP_NO_MEMORY;
    int32_t *start = f->data, *member = f->data + count + 1;
    int32_t at = 0, given = cols->start[cols->count];
    for (; at <= cols->count; ++at) start[at] = cols->start[at];
    if (given > 0) memcpy(member, cols->member, (size_t) given * sizeof(int32_t));
    for (int32_t k = 0; k < cones->count; ++k)
        for (int32_t s = 0; s < c->cone[cones->member[cones->start[k]]].dim; ++s)
        {
            for (int32_t t = cones->start[k]; t < cones->start[k + 1]; ++t)
                member[given++] = sp_cone_coords(c, cones->member[t])[s];
            start[at++] = given;
        }
    f->cols = (SpClasses) {(int32_t) count, start, member};
    return SP_OK;
}

/* Per line below `lines` the one that stands for it, the first of its class, in a
 * new array; NULL without memory. *valid: every class has two members or more, all
 * of them lines, none of them twice. */
static int32_t *stand_ins(const SpClasses *classes, int32_t lines, bool *valid)
{
    int32_t *to = malloc(((size_t) lines + 1) * sizeof(int32_t));
    uint8_t *taken = calloc((size_t) lines + 1, 1);
    if (!to || !taken)
    {
        free(to);
        free(taken);
        return NULL;
    }
    for (int32_t v = 0; v < lines; ++v) to[v] = v;
    for (int32_t k = 0; k < classes->count && *valid; ++k)
    {
        const int32_t first = classes->start[k], end = classes->start[k + 1];
        *valid = end - first >= 2;
        for (int32_t t = first; t < end && *valid; ++t)
        {
            const int32_t v = classes->member[t];
            *valid = v >= 0 && v < lines && !taken[v];
            if (!*valid) break;
            taken[v] = 1;
            to[v] = classes->member[first];
        }
    }
    free(taken);
    return to;
}

/* ---- The precondition --------------------------------------------------- */

static bool rows_alike(const SpWorkspace *ws, int32_t a, int32_t b)
{
    return sp_ws_row_live(ws, b) && ws->row_lo[a] == ws->row_lo[b] &&
           ws->row_hi[a] == ws->row_hi[b];
}

/* Of the columns outside cones; of those in them, the cones are alike. */
static bool cols_alike(const SpWorkspace *ws, int32_t a, int32_t b, bool in_cone)
{
    return sp_ws_col_live(ws, b) &&
           ((ws->col_tag[b] & SP_COL_IN_CONE) != 0) == in_cone &&
           ws->col_lo[a] == ws->col_lo[b] && ws->col_hi[a] == ws->col_hi[b] &&
           ws->c[a] == ws->c[b] && sp_quad_dominant(ws, b);
}

/* Adds the entries of line i of M to the sums, by the lines that stand for those
 * they are in (`to`; NULL: each alone). */
static bool add_line(Sums *s, const SpMatrix *M, int32_t i, const int32_t *to,
                     bool first)
{
    const int32_t *cols = sp_matrix_cols(M, i);
    const double *vals = sp_matrix_vals(M, i);
    const int64_t length = sp_matrix_len(M, i);
    if (sp_grow((void **) &s->sum, &s->capacity, s->count + length, sizeof(Sum)) !=
        SP_OK)
        return false;
    for (int64_t p = 0; p < length; ++p)
    {
        const int32_t key = to ? to[cols[p]] : cols[p];
        if (!s->place[key])
        {
            s->sum[s->count] = (Sum) {0.0, 0.0, 0.0, 0.0, key};
            s->place[key] = (int32_t) ++s->count;
        }
        Sum *sum = &s->sum[s->place[key] - 1];
        *(first ? &sum->first : &sum->other) += vals[p];
        *(first ? &sum->first_size : &sum->other_size) += fabs(vals[p]);
    }
    return true;
}

/* Whether the lines of class k have one sum in every class of the lines they cross
 * in M, up to the rounding of the sums: a sum of n terms, added one by one, is off
 * by no more than n DBL_EPSILON of their magnitudes. */
static SpStatus check_sums(Sums *s, const SpWorkspace *ws, const SpMatrix *M,
                           const SpClasses *classes, int32_t k, const int32_t *to)
{
    const int32_t begin = classes->start[k], end = classes->start[k + 1];
    const int64_t length = sp_matrix_len(M, classes->member[begin]);
    s->count = 0;
    SpStatus status =
        add_line(s, M, classes->member[begin], to, true) ? SP_OK : SP_NO_MEMORY;
    for (int32_t t = begin + 1; t < end && status == SP_OK; ++t)
    {
        const int32_t line = classes->member[t];
        if (!add_line(s, M, line, to, false)) return SP_NO_MEMORY;
        const double rounding =
            (double) (length + sp_matrix_len(M, line)) * DBL_EPSILON;
        for (int64_t p = 0; p < s->count; ++p)
        {
            Sum *sum = &s->sum[p];
            const double size = sum->first_size + sum->other_size;
            if (fabs(sum->first - sum->other) >
                sp_residue(size, &ws->nm) + rounding * size)
                status = SP_REJECTED;
            sum->other = sum->other_size = 0.0;
        }
    }
    for (int64_t p = 0; p < s->count; ++p) s->place[s->sum[p].key] = 0;
    return status;
}

/* The members of a class have the first one's own data. */
static bool class_alike(const Fold *f, const SpClasses *classes, int32_t k)
{
    const int32_t *member = classes->member + classes->start[k];
    const int32_t size = classes->start[k + 1] - classes->start[k];
    for (int32_t t = 0; t < size; ++t)
        if (classes == f->rows
                ? !rows_alike(f->ws, member[0], member[t])
                : !cols_alike(f->ws, member[0], member[t], k >= f->given))
            return false;
    return true;
}

static SpStatus check_class(const Fold *f, Sums *s, const SpClasses *classes,
                            int32_t k)
{
    const SpWorkspace *ws = f->ws;
    if (!class_alike(f, classes, k)) return SP_REJECTED;
    if (classes == f->rows) return check_sums(s, ws, &ws->A, classes, k, f->col_to);
    SpStatus status = check_sums(s, ws, &ws->AT, classes, k, f->row_to);
    if (status == SP_OK && ws->Q.rows > 0)
        status = check_sums(s, ws, &ws->Q, classes, k, f->col_to);
    if (status == SP_OK && ws->RT.rows > 0)
        status = check_sums(s, ws, &ws->RT, classes, k, NULL);
    if (status == SP_OK && ws->GT.rows > 0)
        status = check_sums(s, ws, &ws->GT, classes, k, NULL);
    return status;
}

typedef struct
{
    Fold *f;
    const SpClasses *classes;
} Check;

static void check_part(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    const Check *check = context;
    Fold *f = check->f;
    Sums *s = &f->sums[worker];
    if (!s->place) s->place = calloc((size_t) f->crossed + 1, sizeof(int32_t));
    SpStatus status = s->place ? SP_OK : SP_NO_MEMORY;
    for (int64_t k = begin; k < end && status == SP_OK; ++k)
        status = check_class(f, s, check->classes, (int32_t) k);
    f->status[part] = status;
}

/* A line of a class weighs as much as about eight entries. */
static int64_t classes_weight(const void *data, int64_t k)
{
    return 8 * (int64_t) ((const int32_t *) data)[k];
}

/* The classes of one sort, checked in parts on the pool. */
static SpStatus check_classes(Fold *f, const SpClasses *classes)
{
    SpRanges ranges;
    Check check = {f, classes};
    sp_pool_ranges(f->ws->pool, &ranges, classes->count, classes_weight,
                   classes->start, 0);
    sp_pool_for(f->ws->pool, &ranges, check_part, &check);
    for (int32_t p = 0; p < ranges.parts; ++p)
        if (f->status[p] != SP_OK) return f->status[p];
    return SP_OK;
}

/* Reads the classes into *f and checks them on the workspace. */
static SpStatus check(Fold *f, const SpClasses *cols, const SpClasses *cones)
{
    const SpWorkspace *ws = f->ws;
    if (f->rows->count + cols->count + cones->count == 0 || !cones_alike(ws, cones))
        return SP_REJECTED;
    SpStatus status = gather_cols(f, cols, cones);
    if (status != SP_OK) return status;
    bool valid = true;
    f->given = cols->count;
    f->row_to = stand_ins(f->rows, ws->m, &valid);
    f->col_to = stand_ins(&f->cols, ws->n, &valid);
    const int32_t lines[4] = {ws->n, ws->m, ws->G.rows, ws->R.rows};
    for (int k = 0; k < 4; ++k)
        f->crossed = lines[k] > f->crossed ? lines[k] : f->crossed;
    f->workers = sp_pool_workers(ws->pool);
    f->sums = calloc((size_t) f->workers, sizeof(Sums));
    if (!f->row_to || !f->col_to || !f->sums) return SP_NO_MEMORY;
    if (!valid) return SP_REJECTED;
    status = check_classes(f, f->rows);
    return status == SP_OK ? check_classes(f, &f->cols) : status;
}

/* ---- The record and the change ------------------------------------------ */

/* The entry that tells where the classes of rows begin, and the first class. */
enum
{
    FOLD_ROWS = 0,
    FOLD_CLASSES
};

static void record_classes(SpTape *tape, const SpClasses *classes)
{
    for (int32_t k = 0; k < classes->count; ++k)
        for (int32_t t = classes->start[k]; t < classes->start[k + 1]; ++t)
            sp_tape_push(
                tape, classes->member[t],
                t == classes->start[k] ? (double) (classes->start[k + 1] - t) : 0.0);
}

/* A copy of a line: its entries, which the updates below move. */
typedef struct
{
    SpIntVec idx;
    SpDblVec val;
} Line;

static bool copy_line(Line *line, const SpMatrix *M, int32_t i)
{
    const int64_t length = M->rows > 0 ? sp_matrix_len(M, i) : 0;
    if (sp_int_reserve(&line->idx, length + 1) != SP_OK ||
        sp_dbl_reserve(&line->val, length + 1) != SP_OK)
        return false;
    line->idx.count = line->val.count = length;
    if (length == 0) return true;
    memcpy(line->idx.data, sp_matrix_cols(M, i), (size_t) length * sizeof(int32_t));
    memcpy(line->val.data, sp_matrix_vals(M, i), (size_t) length * sizeof(double));
    return true;
}

/* x_j := x_to in Q, R and G: the substitution of the row x_j - x_to = 0. */
static void join_terms(SpWorkspace *ws, int32_t j, int32_t to, Line copy[3])
{
    if (!(ws->col_tag[j] & (SP_COL_IN_Q | SP_COL_IN_R | SP_COL_IN_G))) return;
    if (!copy_line(&copy[0], &ws->Q, j) || !copy_line(&copy[1], &ws->RT, j) ||
        !copy_line(&copy[2], &ws->GT, j))
    {
        ws->failed = SP_NO_MEMORY;
        return;
    }
    const double minus = -1.0;
    const SpSubstitution u = {.j = j,
                              .pivot = 1.0,
                              .rhs = 0.0,
                              .qjj = sp_ws_quad(ws, j, j),
                              .ne = 1,
                              .nq = copy[0].idx.count,
                              .nr = copy[1].idx.count,
                              .ng = copy[2].idx.count,
                              .col_e = &to,
                              .col_q = copy[0].idx.data,
                              .row_r = copy[1].idx.data,
                              .row_g = copy[2].idx.data,
                              .a = &minus,
                              .q = copy[0].val.data,
                              .r = copy[1].val.data,
                              .g = copy[2].val.data};
    sp_ws_update_quad(ws, &u, false);
    sp_ws_update_factor(ws, &u);
    if (u.ng > 0) sp_ws_update_affine(ws, &u, false);
}

static double nonzeros(const SpWorkspace *ws)
{
    return (double) (ws->A.nnz + ws->Q.nnz + ws->G.nnz);
}

/* The cones that joined go, then the rows and the entries of A, then each column
 * that joined, its terms and its cost to the one that stands for it; the scales of
 * the input follow (workspace.h). */
static void apply(Fold *f, SpWorkspace *ws, const SpClasses *cones)
{
    const double before = nonzeros(ws);
    const int32_t nothing = 0;
    for (int32_t k = 0; k < cones->count; ++k)
        for (int32_t t = cones->start[k] + 1; t < cones->start[k + 1]; ++t)
            sp_ws_cone_restrict(ws, cones->member[t], 0, &nothing);
    if (!ws->failed) sp_ws_fold(ws, f->col_to, f->row_to);
    Line copy[3] = {{{0}, {0}}, {{0}, {0}}, {{0}, {0}}};
    for (int32_t k = 0; k < f->cols.count; ++k)
    {
        const int32_t *member = f->cols.member + f->cols.start[k];
        const int32_t size = f->cols.start[k + 1] - f->cols.start[k];
        for (int32_t t = 1; t < size && !ws->failed; ++t)
        {
            join_terms(ws, member[t], member[0], copy);
            sp_ws_remove_col(ws, member[t], SP_COL_SUBSTITUTED);
        }
        if (ws->c[member[0]] != 0.0)
            sp_ws_add_cost(ws, member[0], (size - 1) * ws->c[member[0]]);
        ws->cost_scale = sp_max(ws->cost_scale, fabs(ws->c[member[0]]));
    }
    if (before > 0.0) ws->input_size *= nonzeros(ws) / before;
    for (int k = 0; k < 3; ++k)
    {
        sp_int_free(&copy[k].idx);
        sp_dbl_free(&copy[k].val);
    }
}

SpStatus sp_fold(SpWorkspace *ws, const SpClasses *rows, const SpClasses *cols,
                 const SpClasses *cones)
{
    Fold f = {.ws = ws, .rows = rows};
    const SpStatus status = check(&f, cols, cones);
    if (status == SP_OK)
    {
        sp_tape_begin(ws->tape, SP_REC_FOLD);
        sp_tape_push(ws->tape, 0,
                     FOLD_CLASSES + (double) f.cols.start[f.cols.count]);
        record_classes(ws->tape, &f.cols);
        record_classes(ws->tape, rows);
        sp_tape_end(ws->tape);
        apply(&f, ws, cones);
    }
    fold_free(&f);
    return status;
}

/* ---- Inverse ------------------------------------------------------------ */

/* Every line of the classes from entry `at` to `end` takes the value of the one that
 * stands for it, shared out among them with `share`. */
static void spread(const SpRecord *record, int64_t at, int64_t end, double *value,
                   bool share)
{
    while (at < end)
    {
        const int32_t size = (int32_t) record->val[at], first = record->idx[at];
        if (share) value[first] /= size;
        for (int32_t t = 1; t < size; ++t) value[record->idx[at + t]] = value[first];
        at += size;
    }
}

int32_t sp_fold_class(const SpRecord *record, int64_t *at, const int32_t **cols)
{
    if (*at == 0) *at = FOLD_CLASSES;
    if (*at >= (int64_t) record->val[FOLD_ROWS]) return 0;
    const int32_t size = (int32_t) record->val[*at];
    *cols = record->idx + *at;
    *at += size;
    return size;
}

/* The value of each column, or its part of a ray. */
static void undo_primal(const SpRecord *record, SpRecoverState *s)
{
    spread(record, FOLD_CLASSES, (int64_t) record->val[FOLD_ROWS], s->x, false);
}

/* The coordinates of every cone that joined another lie on the face to which later
 * records restricted it. */
static void undo_multipliers(const SpRecord *record, SpRecoverState *s)
{
    const int64_t rows = (int64_t) record->val[FOLD_ROWS];
    spread(record, FOLD_CLASSES, rows, s->z, true);
    spread(record, rows, record->len, s->y, true);
    const int32_t *cols;
    int64_t at = 0;
    for (int32_t size;
         s->zero_on_face && (size = sp_fold_class(record, &at, &cols));)
        for (int32_t t = 1; t < size; ++t)
            s->zero_on_face[cols[t]] = s->zero_on_face[cols[0]];
}

const SpRecordOps sp_fold_ops = {
    "fold",           SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY,
    undo_primal,      undo_multipliers,
    undo_multipliers, undo_primal};
