/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PREFOS_LOCAL_INTERNAL_H
#define PREFOS_LOCAL_INTERNAL_H

#include "PREFOS_Internal.h"
#include <PreFOS/LocalElimination.h>
#include <float.h>
#include <math.h>

/* Relative size below which a combined coefficient is treated as cancelled (rounding residue). */
#define PREFOS_LOCAL_CANCELLATION (64.0L * DBL_EPSILON)

/* All workspace indices stay in the input coordinate system. New linear rows
 * receive monotonically increasing IDs. Only output compaction renumbers them.
 */
typedef struct
{
    size_t count;
    int *indices;
    double *values;
} PreFOSLocalVector;

typedef struct
{
    size_t count, capacity;
    int *indices;
} PreFOSLocalIndexList;

typedef struct
{
    PreFOSLocalVector coefficients;
    double lower, upper;
    int active;
} PreFOSLocalRow;

typedef struct
{
    size_t count, capacity, columns;
    PreFOSLocalRow *rows;
    /* Append-only incidence sets. Readers check the current row coefficient. */
    PreFOSLocalIndexList *incidence;
} PreFOSLocalMatrix;

typedef struct
{
    int row;     /* -1 denotes the eliminated box bound. */
    double sign; /* Converts a ranged row to a lower side. */
    double rhs;
    PreFOSLocalVector coefficients;
} PreFOSLocalSide;

typedef struct
{
    int row;
    size_t positive, negative;
    double positive_weight, negative_weight;
} PreFOSLocalPair;

typedef enum
{
    PREFOS_LOCAL_AFFINE,
    PREFOS_LOCAL_PROJECT
} PreFOSLocalStepType;

typedef struct
{
    PreFOSLocalStepType type;
    int column;
    /* Affine x[column] = constant + terms*x. */
    int source_row, bound_row;
    double pivot, constant;
    PreFOSLocalVector terms;
    PreFOSLocalVector row_column;
    PreFOSLocalVector affine_column;
    PreFOSLocalVector gradient;
    double gradient_constant;
    /* Projection stores complete input sides and every emitted pair. */
    size_t n_sides, n_pairs;
    PreFOSLocalSide *sides;
    PreFOSLocalPair *pairs;
} PreFOSLocalStep;

typedef struct
{
    PreFOSLocalMatrix *matrix;
    int row; /* Stable row ID, including reserved appended rows. */
    PreFOSLocalRow replacement;
} PreFOSLocalChange;

typedef struct
{
    PreFOSLocalChange *changes;
    size_t count, capacity;
    PreFOSLocalStep step;
    PreFOSLocalVector objective_changes;
    PreFOSLocalVector factor_offset_changes;
    PreFOSLocalVector affine_offset_changes;
    double objective_offset;
    size_t fill, log_nonzeros;
} PreFOSLocalTransaction;

typedef struct PreFOSLocalStage
{
    const PreFOSProblemData *input; /* Borrowed from the parent presolver. */
    PreFOSLocalEliminationSettings settings;
    PreFOSLocalEliminationStats stats;
    PreFOSLocalMatrix A, Q, R, G;
    double *c, *factor_offset, *affine_offset;
    double objective_offset;
    int *box_position;
    unsigned char *active;
    PreFOSLocalStep *steps;
    size_t n_steps, step_capacity;
    size_t recovery_rows, output_n, output_m, output_g;
    PreFOSProblemData output;
    int *output_columns, *output_rows;
} PreFOSLocalStage;

PREFOS_INTERNAL void prefos_local_vector_free(PreFOSLocalVector *v);
PREFOS_INTERNAL PreFOSStatus
prefos_local_vector_copy(const PreFOSLocalVector *source, PreFOSLocalVector *target);
PREFOS_INTERNAL double prefos_local_vector_get(const PreFOSLocalVector *v,
                                               int column);
PREFOS_INTERNAL PreFOSStatus prefos_local_vector_combine(const PreFOSLocalVector *a,
                                                         long double sa,
                                                         const PreFOSLocalVector *b,
                                                         long double sb, int skip,
                                                         PreFOSLocalVector *result);
PREFOS_INTERNAL PreFOSStatus prefos_local_vector_set(PreFOSLocalVector *v,
                                                     int column, double value);
PREFOS_INTERNAL PreFOSStatus prefos_local_vector_assign(PreFOSLocalVector *v,
                                                        int index, double value);
PREFOS_INTERNAL int prefos_local_finite_cast(long double value, double *result);
PREFOS_INTERNAL void prefos_local_matrix_free(PreFOSLocalMatrix *matrix);
PREFOS_INTERNAL PreFOSStatus prefos_local_matrix_init(PreFOSLocalMatrix *matrix,
                                                      const PreFOSCsrMatrix *source);
PREFOS_INTERNAL PreFOSStatus prefos_local_matrix_prepare(
    PreFOSLocalMatrix *matrix, int row, const PreFOSLocalVector *replacement);
PREFOS_INTERNAL void prefos_local_matrix_replace(PreFOSLocalMatrix *matrix, int row,
                                                 PreFOSLocalRow *replacement);
PREFOS_INTERNAL PreFOSStatus prefos_local_matrix_emit(
    const PreFOSLocalMatrix *matrix, const int *column_map, size_t columns,
    int upper_only, PreFOSCsrMatrix *output, int **row_map);
PREFOS_INTERNAL PreFOSStatus prefos_local_column(const PreFOSLocalMatrix *matrix,
                                                 int column,
                                                 PreFOSLocalVector *result);
PREFOS_INTERNAL void prefos_local_step_free(PreFOSLocalStep *step);
PREFOS_INTERNAL void prefos_local_transaction_free(PreFOSLocalTransaction *tx);
PREFOS_INTERNAL PreFOSStatus prefos_local_transaction_add(
    PreFOSLocalTransaction *tx, PreFOSLocalMatrix *matrix, int row,
    PreFOSLocalVector *replacement, double lower, double upper, int active);
PREFOS_INTERNAL PreFOSStatus prefos_local_commit(PreFOSLocalStage *stage,
                                                 PreFOSLocalTransaction *tx,
                                                 int *accepted);
PREFOS_INTERNAL int prefos_local_charge(PreFOSLocalStage *stage, size_t work);
PREFOS_INTERNAL PreFOSStatus prefos_local_try_affine(PreFOSLocalStage *stage,
                                                     int row, int column,
                                                     int *accepted);
PREFOS_INTERNAL PreFOSStatus prefos_local_try_projection(PreFOSLocalStage *stage,
                                                         int column, int *accepted);
PREFOS_INTERNAL PreFOSStatus prefos_local_stage_build(
    const PreFOSProblemData *input, const PreFOSLocalEliminationSettings *settings,
    PreFOSLocalStage **stage);
PREFOS_INTERNAL void prefos_local_stage_free(PreFOSLocalStage *stage);
PREFOS_INTERNAL PreFOSStatus prefos_local_recover(
    const PreFOSLocalStage *stage, const double *x, const double *y, const double *z,
    const double *affine_z, double tolerance, int certificate, int ray,
    double *original_x, double *original_y, double *original_z,
    double *original_affine_z);

#endif
