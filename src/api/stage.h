/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* A stage of the presolve: a problem in; a smaller problem, a tape and the maps that
 * lead back out.
 *
 * Inside a stage every line keeps the number that it has in the stage's own input,
 * and so do the records on its tape. Stages therefore know nothing of each other.
 * Each takes the problem that the one before it left, and a point goes back through
 * them from the last to the first: placed at the numbers of the lines it belongs to,
 * led back along the tape, and handed on as a point of what the stage before left.
 * The normals z are carried on the way; they are settled once, on the input of the
 * first stage (sp_return_z), by the caller. */

#ifndef SP_STAGE_H
#define SP_STAGE_H

#include "core/model.h"
#include "options/options.h"
#include "primitives/primitives.h"
#include "recover/faces.h"
#include "schedule/schedule.h"

/* What a stage keeps for the way back. Zero before it ran. */
typedef struct
{
    int32_t n, m, g; /* the columns, rows and coordinates of G of its input */
    int32_t rows; /* rows of its numbering: the input's, then the generated ones */
    const double *D; /* its input's, which outlives the stage; NULL without R */
    SpTape tape;
    int64_t records[SP_RECORD_KINDS];     /* on the tape, per kind */
    SpFaceList faces;                     /* the proper faces on the tape */
    int32_t n_left, m_left, g_left;       /* the lines of what it left, */
    int32_t *col_of, *row_of, *affine_of; /* and the number of each in the stage */
    /* R of what it left and the offsets h_R, which the way back takes w = D(Rx +
     * h_R) from: copies, as the caller may release the reduced problem. */
    SpCsr factor;
    double *offset;
} SpStage;

/* Builds the workspace on `input`, runs the schedule, and gives what is left in
 * *left. `settled` are the rules that would find nothing in the input (schedule.h);
 * `direct_of` names the direct cones of the input for its faces (faces.h). On
 * any status but SP_OK there is nothing in *left; the stage is freed like one that
 * ran. The input has the form sp_model_copy gives; what a stage left has it too,
 * unless it has affine cones, which the reduced problem holds in the public form. */
SpStatus sp_stage_run(SpStage *stage, const SpModel *input, const int32_t *direct_of,
                      const SpOptions *options, uint64_t settled, SpPool *pool,
                      SpScheduleStats *stats, SpModel *left);

/* Room for the maps of a stage that leaves n columns and m rows, and no cones. */
SpStatus sp_stage_maps(SpStage *stage, int32_t n, int32_t m);

void sp_stage_free(SpStage *stage);

/* The number, in the input of stages[0], of column k or row k of what the last of
 * `count` stages left; -1 for a row that a stage generated. */
static inline int32_t sp_stages_col(const SpStage *stages, int32_t count, int32_t k)
{
    for (int32_t s = count - 1; s >= 0; --s) k = stages[s].col_of[k];
    return k;
}

static inline int32_t sp_stages_row(const SpStage *stages, int32_t count, int32_t k)
{
    for (int32_t s = count - 1; s >= 0 && k >= 0; --s)
    {
        k = stages[s].row_of[k];
        if (k >= stages[s].m) k = -1;
    }
    return k;
}

/* A point on its way back, its arrays its own; those the request has no use for are
 * NULL. */
typedef struct
{
    double *x, *y, *z, *affine_z;
} SpPoint;

void sp_point_free(SpPoint *point);

/* Takes a point of what the last of `count` stages left, checked against the request
 * by the caller, back to one of the input of stages[0], in *out, which the caller
 * frees whatever the status. */
SpruceStatus sp_stages_recover(const SpStage *stages, int32_t count,
                               const SpruceRequest *request,
                               const SprucePointView *in, SpPoint *out);

#endif
