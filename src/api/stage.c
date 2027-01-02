/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "stage.h"

#include "core/workspace.h"
#include "recover/recover.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

/* ---- What a stage leaves ------------------------------------------------ */

/* A copy of the reduced R and of the final offsets. */
static SpStatus keep_factor(SpStage *stage, const SpWorkspace *ws, const SpCsr *R)
{
    if (R->rows == 0) return SP_OK;
    stage->offset = malloc((size_t) R->rows * sizeof(double));
    if (!stage->offset) return SP_NO_MEMORY;
    memcpy(stage->offset, ws->h_R, (size_t) R->rows * sizeof(double));
    return sp_csr_copy(&stage->factor, R->rows, R->cols, R->row_start, R->col,
                       R->val, ws->pool);
}

/* The proper faces on the tape, placed in the input's cones (SpFaceMap); the map is
 * built only when the tape holds a face. */
static SpStatus keep_faces(SpStage *stage, const SpModel *input,
                           const int32_t *direct_of, const SpWorkspace *ws)
{
    if (input->n_cones + input->n_affine == 0 || !sp_tape_has_face(&stage->tape))
        return SP_OK;
    SpFaceMap map;
    SpStatus status = sp_face_map_create(&map, input, direct_of, &ws->cones);
    if (status == SP_OK)
        status = sp_faces_collect(&stage->tape, &map, &stage->faces);
    sp_face_map_free(&map);
    return status;
}

/* The records on the tape per kind: counted in parts on a pool, the counts added. */
typedef struct
{
    const SpTape *tape;
    int64_t (*records)[SP_RECORD_KINDS]; /* per part */
} Records;

static void count_part(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) worker;
    const Records *c = context;
    int64_t *records = c->records[part];
    memset(records, 0, sizeof(c->records[part]));
    for (int64_t r = begin; r < end; ++r)
        if (c->tape->kind[r] < SP_RECORD_KINDS) ++records[c->tape->kind[r]];
}

static SpStatus count_records(SpStage *stage, SpPool *pool)
{
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, stage->tape.count, NULL, NULL, 0);
    Records c = {&stage->tape, malloc((size_t) ranges.parts * sizeof(*c.records))};
    if (!c.records) return SP_NO_MEMORY;
    sp_pool_for(pool, &ranges, count_part, &c);
    for (int32_t k = 0; k < ranges.parts; ++k)
        for (int kind = 0; kind < SP_RECORD_KINDS; ++kind)
            stage->records[kind] += c.records[k][kind];
    free(c.records);
    return SP_OK;
}

/* The problem that the workspace holds at the end goes to *left, and what the way
 * back needs of the workspace to the stage. */
static SpStatus leave(SpStage *stage, const SpModel *input, const int32_t *direct_of,
                      SpWorkspace *ws, SpModel *left)
{
    SpStatus status = sp_ws_emit_taking(ws, left, &stage->col_of, &stage->row_of);
    if (status != SP_OK) return status;
    status = sp_ws_affine_map(ws, &stage->affine_of, &stage->g_left);
    if (status == SP_OK) status = keep_factor(stage, ws, &left->R);
    if (status == SP_OK) status = keep_faces(stage, input, direct_of, ws);
    if (status == SP_OK) status = count_records(stage, ws->pool);
    if (status != SP_OK)
    {
        sp_model_free(left);
        return status;
    }
    stage->rows = ws->m;
    stage->n_left = left->n;
    stage->m_left = left->m;
    return SP_OK;
}

SpStatus sp_stage_run(SpStage *stage, const SpModel *input, const int32_t *direct_of,
                      const SpOptions *options, uint64_t settled, SpPool *pool,
                      SpScheduleStats *stats, SpModel *left)
{
    assert(input->n_affine == 0 || input->g_coord);
    const SpNumerics nm = sp_options_numerics(options);
    stage->n = input->n;
    stage->m = input->m;
    stage->g = input->g_coords;
    stage->D = input->D;
    SpWorkspace *ws = NULL;
    SpStatus status = sp_ws_create_on(&ws, input, &nm, &stage->tape, pool);
    if (status == SP_OK) status = sp_restrict_orthants(ws);
    /* Debug builds check the invariants after the build, as after every commit. */
    assert(status != SP_OK || sp_ws_check(ws));
    if (status == SP_OK) status = sp_schedule(ws, options, settled, stats);
    if (status == SP_OK) status = leave(stage, input, direct_of, ws, left);
    sp_ws_destroy(ws);
    return status;
}

SpStatus sp_stage_maps(SpStage *stage, int32_t n, int32_t m)
{
    stage->n_left = n;
    stage->m_left = m;
    stage->col_of = malloc((size_t) (n > 0 ? n : 1) * sizeof(int32_t));
    stage->row_of = malloc((size_t) (m > 0 ? m : 1) * sizeof(int32_t));
    return stage->col_of && stage->row_of ? SP_OK : SP_NO_MEMORY;
}

void sp_stage_free(SpStage *stage)
{
    sp_tape_free(&stage->tape);
    sp_faces_free(&stage->faces);
    free(stage->col_of);
    free(stage->row_of);
    free(stage->affine_of);
    sp_csr_destroy(&stage->factor);
    free(stage->offset);
    memset(stage, 0, sizeof(*stage));
}

/* ---- The way back ------------------------------------------------------- */

void sp_point_free(SpPoint *point)
{
    free(point->x);
    free(point->y);
    free(point->z);
    free(point->affine_z);
    memset(point, 0, sizeof(*point));
}

static double *zeros(int32_t count)
{
    return calloc((size_t) (count > 0 ? count : 1), sizeof(double));
}

/* The point of what the stage left, each value at its line's number in the stage and
 * zero elsewhere. */
static void place(const SpStage *stage, const SprucePointView *in, SpPoint *out)
{
    for (int32_t k = 0; k < stage->n_left; ++k)
    {
        if (in->x) out->x[stage->col_of[k]] = in->x[k];
        if (in->z) out->z[stage->col_of[k]] = in->z[k];
    }
    for (int32_t r = 0; in->y && r < stage->m_left; ++r)
        out->y[stage->row_of[r]] = in->y[r];
    for (int32_t r = 0; out->affine_z && r < stage->g_left; ++r)
        out->affine_z[stage->affine_of[r]] = in->affine_z[r];
}

/* One stage of the way back. y runs over the stage's rows, of which the input's come
 * first; affine_z over every coordinate of G, replayed as y is. */
static SpruceStatus recover_stage(const SpStage *stage, const SpruceRequest *request,
                                  const SprucePointView *in, SpPoint *out)
{
    const bool multipliers =
        request->kind == SPRUCE_PRIMAL_DUAL || request->kind == SPRUCE_FARKAS;
    const bool factor =
        request->kind == SPRUCE_PRIMAL_DUAL && stage->factor.rows > 0;
    /* the columns zero on the faces whose normals are returned, for the repairs of
     * kernel faces (restrict_kernel.c) */
    const bool marks = multipliers && request->face_normals &&
                       stage->records[SP_REC_RESTRICT_KERNEL] > 0;
    out->x = zeros(stage->n);
    out->y = zeros(stage->rows);
    out->z = zeros(stage->n);
    out->affine_z = multipliers && stage->g > 0 ? zeros(stage->g) : NULL;
    double *w = factor ? zeros(stage->factor.rows) : NULL;
    uint8_t *zero_on_face =
        marks ? calloc((size_t) (stage->n > 0 ? stage->n : 1), 1) : NULL;
    SpruceStatus status = SPRUCE_NO_MEMORY;
    if (out->x && out->y && out->z &&
        (out->affine_z || !multipliers || stage->g == 0) && (w || !factor) &&
        (zero_on_face || !marks))
    {
        if (factor)
            sp_factor_point(&stage->factor, stage->D, stage->offset, in->x, w);
        place(stage, in, out);
        SpRecoverState state = {.kind = request->kind,
                                .tolerance = request->tolerance,
                                .x = out->x,
                                .y = out->y,
                                .z = out->z,
                                .w = w,
                                .affine_z = out->affine_z,
                                .zero_on_face = zero_on_face};
        const SpStatus replayed =
            sp_replay(&stage->tape, &state, request->face_normals);
        /* An inverse that could not meet the request at its tolerance (a repair that
         * finds no multiplier) fails the recovery; a record that does not support it
         * makes it unavailable. */
        status = state.failed        ? SPRUCE_NUMERICAL
                 : replayed != SP_OK ? SPRUCE_UNAVAILABLE
                                     : SPRUCE_OK;
    }
    free(w);
    free(zero_on_face);
    return status;
}

SpruceStatus sp_stages_recover(const SpStage *stages, int32_t count,
                               const SpruceRequest *request,
                               const SprucePointView *in, SpPoint *out)
{
    memset(out, 0, sizeof(*out));
    SprucePointView at = *in;
    SpruceStatus status = SPRUCE_OK;
    for (int32_t s = count - 1; s >= 0 && status == SPRUCE_OK; --s)
    {
        SpPoint back = {0};
        status = recover_stage(&stages[s], request, &at, &back);
        sp_point_free(out);
        *out = back;
        at = (SprucePointView) {back.x, back.y, back.z, back.affine_z};
    }
    return status;
}
