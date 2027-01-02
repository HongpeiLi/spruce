/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rounds.h"
#include "primitives/items.h"

#include <assert.h>
#include <string.h>

/* ---- Opening ------------------------------------------------------------ */

static uint32_t rules_of(const SpOptions *o)
{
    const double on[] = {
#define SP_BATCH_RULE(name, option) o->rule_##option,
        SP_BATCH_RULES(SP_BATCH_RULE)
#undef SP_BATCH_RULE
    };
    uint32_t rules = 0;
    for (int k = 0; k < SP_BATCH_RULE_COUNT; ++k)
        rules |= (uint32_t) (on[k] != 0.0) << k;
    return rules;
}

/* The memory of a flat problem: what sp_batch_open and sp_batch_leave take. */
static size_t memory_of(const SpModel *input)
{
    const int64_t n = input->n, m = input->m, entries = input->A.nnz;
    const size_t parts[] = {sp_engine_room(n + 1, sizeof(int64_t)),
                            sp_engine_room(entries, sizeof(int32_t)),
                            sp_engine_room(entries, sizeof(double)),
                            sp_engine_room(m, sizeof(SpFlatRow)),
                            sp_engine_room(n, sizeof(SpFlatCol)),
                            sp_engine_room(m, sizeof(SpFlatOffer)),
                            sp_engine_room(n, sizeof(SpFlatProof)),
                            sp_engine_room(n, sizeof(int32_t))};
    size_t bytes = 0;
    for (size_t k = 0; k < sizeof(parts) / sizeof(parts[0]); ++k)
    {
        if (parts[k] > SIZE_MAX - bytes) return SIZE_MAX;
        bytes += parts[k];
    }
    return bytes;
}

/* A' of the flat problem. */
static void transpose(SpBatch *b)
{
    SpFlat *f = &b->f;
    const int32_t n = b->input->n;
    int64_t *start = sp_engine_take(b->engine, (int64_t) n + 1, sizeof(int64_t));
    int32_t *cross = sp_engine_take(b->engine, b->entries, sizeof(int32_t));
    double *val = sp_engine_take(b->engine, b->entries, sizeof(double));
    sp_engine_transpose(b->engine, &f->A, n, start, cross, val);
    f->AT = (SpPacked) {n, start, cross, val};
}

SpStatus sp_batch_open(SpBatch *b, const SpModel *input, const SpOptions *options,
                       SpPool *pool, SpTape *tape)
{
    memset(b, 0, sizeof(*b));
    const SpCsr *A = &input->A;
    const int32_t n = input->n, m = input->m;
    SpStatus status = sp_engine_open(&b->engine, pool, memory_of(input));
    if (status != SP_OK) return status;
    SpEngine *e = b->engine;
    b->input = input;
    b->tape = tape;
    b->rows = m;
    b->cols = n;
    b->entries = A->nnz;
    b->every[1] = n;
    sp_tape_name_rows(tape, m, A->row_start, A->col, A->val);
    SpFlat *f = &b->f;
    f->nm = sp_options_numerics(options);
    f->rules = rules_of(options);
    f->expose = options->expose_new_bounds != 0.0;
    f->A.lines = m;
    f->A.start = sp_engine_view(e, A->row_start, (int64_t) m + 1, sizeof(int64_t));
    f->A.cross = sp_engine_view(e, A->col, A->nnz, sizeof(int32_t));
    f->A.val = sp_engine_view(e, A->val, A->nnz, sizeof(double));
    f->every.lines = 1;
    f->every.start = sp_engine_view(e, b->every, 2, sizeof(int64_t));
    f->row_lo = sp_engine_view(e, input->row_lo, m, sizeof(double));
    f->row_hi = sp_engine_view(e, input->row_hi, m, sizeof(double));
    f->col_lo = sp_engine_view(e, input->col_lo, n, sizeof(double));
    f->col_hi = sp_engine_view(e, input->col_hi, n, sizeof(double));
    f->cost = sp_engine_view(e, input->c, n, sizeof(double));
    transpose(b);
    f->rows = sp_engine_take(e, m, sizeof(SpFlatRow));
    f->cols = sp_engine_take(e, n, sizeof(SpFlatCol));
    f->offers = sp_engine_take(e, m, sizeof(SpFlatOffer));
    f->proofs = sp_engine_take(e, n, sizeof(SpFlatProof));
    f->name = sp_engine_take(e, n, sizeof(int32_t));
    sp_engine_each(e, SP_EACH_open_rows, f, m);
    sp_engine_each(e, SP_EACH_open_cols, f, n);
    return sp_engine_failed(e) ? SP_NO_MEMORY : SP_OK;
}

void sp_batch_close(SpBatch *b)
{
    sp_engine_close(b->engine);
    b->engine = NULL;
}

/* ---- Passes ------------------------------------------------------------- */

int64_t sp_batch_steps(const SpBatch *b)
{
    int64_t steps = 0;
    for (int k = 0; k < SP_BATCH_RULE_COUNT; ++k) steps += b->steps[k];
    return steps;
}

/* A sweep, its steps counted; `proof` when it found a line that ends the presolve.
 */
static SpStatus sweep(SpBatch *b, SpSweep kind, const SpPacked *lines,
                      SpStatus proof, SpTally *t)
{
    sp_engine_sweep(b->engine, kind, &b->f, lines, t);
    if (sp_engine_failed(b->engine)) return SP_NO_MEMORY;
    for (int k = 0; k < SP_BATCH_RULE_COUNT; ++k) b->steps[k] += t->sum[k];
    return t->least < INT32_MAX ? proof : SP_OK;
}

/* The record of what a pass did: `items` of `size` entries, one list over `lines`
 * lines. */
static SpStatus record(SpBatch *b, SpRecordKind kind, SpList list, int64_t lines,
                       int64_t items, int size)
{
    if (items == 0) return SP_OK;
    SpEngine *e = b->engine;
    int32_t *idx;
    double *val;
    sp_tape_begin(b->tape, kind);
    if (!sp_tape_room(b->tape, items * size, &idx, &val)) return SP_NO_MEMORY;
    const size_t mark = sp_engine_mark(e);
    b->f.idx = sp_engine_mirror(e, idx, items * size, sizeof(int32_t));
    b->f.val = sp_engine_mirror(e, val, items * size, sizeof(double));
    const int64_t listed = sp_engine_list(e, list, &b->f, lines);
    sp_engine_get(e, idx, b->f.idx, items * size, sizeof(int32_t));
    sp_engine_get(e, val, b->f.val, items * size, sizeof(double));
    sp_engine_release(e, mark);
    sp_tape_end(b->tape);
    assert(listed == items || sp_engine_failed(e));
    (void) listed;
    return sp_engine_failed(e) ? SP_NO_MEMORY : SP_OK;
}

SpStatus sp_batch_rows(SpBatch *b)
{
    SpTally t;
    ++b->f.pass;
    const SpStatus status = sweep(b, SP_SWEEP_rows, &b->f.A, SP_INFEASIBLE, &t);
    b->rows = t.sum[SP_SUM_ROWS];
    b->entries = t.sum[SP_SUM_ENTRIES];
    b->offers = t.sum[SP_SUM_OFFERS];
    b->fixed = 0;
    return status;
}

/* The rows that hold columns of their own give up one each. */
static SpStatus give_up(SpBatch *b)
{
    SpTally t;
    b->found = b->small_pivots = 0;
    if (b->offers == 0) return SP_OK;
    const SpStatus status = sweep(b, SP_SWEEP_offers, &b->f.A, SP_OK, &t);
    if (status != SP_OK) return status;
    b->small_pivots = t.sum[SP_SUM_SMALL_PIVOTS];
    b->rows += t.sum[SP_SUM_ROWS];
    b->entries += t.sum[SP_SUM_ENTRIES];
    b->found = t.sum[SP_SUM_GIVEN];
    return record(b, SP_REC_SUBSTITUTE_MANY, SP_LIST_given, b->input->m,
                  t.sum[SP_SUM_GIVEN], SP_SUBSTITUTE_ITEM);
}

SpStatus sp_batch_cols(SpBatch *b)
{
    const int32_t n = b->input->n;
    SpTally t;
    SpStatus status = give_up(b);
    if (status != SP_OK) return status;
    ++b->f.pass;
    status = sweep(b, SP_SWEEP_cols, &b->f.AT, SP_UNBOUNDED, &t);
    if (status != SP_OK) return status;
    b->cols = t.sum[SP_SUM_COLS];
    b->entries += t.sum[SP_SUM_ENTRIES];
    b->found += t.sum[SP_SUM_BOUNDS] + t.sum[SP_SUM_FIXED];
    b->fixed = t.sum[SP_SUM_FIXED];
    b->alone = t.sum[SP_SUM_ALONE];
    b->to_infinity = t.sum[SP_SUM_TO_INFINITY];
    status = record(b, SP_REC_BOUND_MANY, SP_LIST_bounds, n, t.sum[SP_SUM_BOUNDS],
                    SP_BOUND_ITEM);
    if (status != SP_OK) return status;
    return record(b, SP_REC_FIX_MANY, SP_LIST_fixings, n, t.sum[SP_SUM_FIXED],
                  SP_FIX_ITEM);
}

/* ---- What is left ------------------------------------------------------- */

/* An array of what is left, of `count` items: where the bodies write it is one of
 * the flat problem's pointers. */
typedef struct
{
    void *host;
    int64_t count;
    size_t size;
    void *mirror;
} Output;

static Output output(SpBatch *b, void *host, int64_t count, size_t size)
{
    return (Output) {host, count, size,
                     sp_engine_mirror(b->engine, host, count, size)};
}

SpStatus sp_batch_leave(SpBatch *b, SpStage *stage, SpModel *left)
{
    const SpModel *input = b->input;
    SpEngine *e = b->engine;
    SpFlat *f = &b->f;
    const int32_t n = (int32_t) b->cols, m = (int32_t) b->rows;
    double c0 = 0.0;
    SpStatus status = sp_model_linear(left, n, m, b->entries);
    if (status == SP_OK) status = sp_stage_maps(stage, n, m);
    if (status == SP_OK)
    {
        const Output out[] = {
            output(b, left->A.row_start, (int64_t) m + 1, sizeof(int64_t)),
            output(b, left->A.col, b->entries, sizeof(int32_t)),
            output(b, left->A.val, b->entries, sizeof(double)),
            output(b, left->row_lo, m, sizeof(double)),
            output(b, left->row_hi, m, sizeof(double)),
            output(b, left->col_lo, n, sizeof(double)),
            output(b, left->col_hi, n, sizeof(double)),
            output(b, left->c, n, sizeof(double)),
            output(b, stage->col_of, n, sizeof(int32_t)),
            output(b, stage->row_of, m, sizeof(int32_t)),
            output(b, &c0, 1, sizeof(double)),
        };
        f->start_left = out[0].mirror;
        f->cross_left = out[1].mirror;
        f->val_left = out[2].mirror;
        f->row_lo_left = out[3].mirror;
        f->row_hi_left = out[4].mirror;
        f->col_lo_left = out[5].mirror;
        f->col_hi_left = out[6].mirror;
        f->cost_left = out[7].mirror;
        f->col_of = out[8].mirror;
        f->row_of = out[9].mirror;
        f->c0 = out[10].mirror;
        SpTally t;
        sp_engine_sweep(e, SP_SWEEP_total, f, &f->every, &t);
        sp_engine_list(e, SP_LIST_left_cols, f, input->n);
        sp_engine_list(e, SP_LIST_left_rows, f, input->m);
        sp_engine_pack(e, SP_PACK_left_entries, f, &f->A, f->start_left);
        for (size_t k = 0; k < sizeof(out) / sizeof(out[0]); ++k)
            sp_engine_get(e, out[k].host, out[k].mirror, out[k].count, out[k].size);
        if (sp_engine_failed(e)) status = SP_NO_MEMORY;
    }
    if (status != SP_OK)
    {
        sp_model_free(left);
        return status;
    }
    assert(left->A.row_start[m] == b->entries);
    left->c0 = input->c0 + c0;
    left->cost_scale = input->cost_scale;
    stage->n = input->n;
    stage->m = stage->rows = input->m;
    for (int64_t r = 0; r < b->tape->count; ++r) ++stage->records[b->tape->kind[r]];
    return SP_OK;
}
