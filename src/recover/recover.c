/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "recover.h"

#include "core/numerics.h"

#include <math.h>
#include <string.h>

static unsigned required(PreFOSRecovery kind)
{
    switch (kind)
    {
        case PREFOS_PRIMAL:
            return PF_CAN_PRIMAL;
        case PREFOS_PRIMAL_DUAL:
            return PF_CAN_PRIMAL | PF_CAN_DUAL;
        case PREFOS_FARKAS:
            return PF_CAN_FARKAS;
        case PREFOS_RAY:
            return PF_CAN_RAY;
    }
    return ~0u;
}

/* With face_normals, a record of a proper face gives the normals of its face for
 * multipliers and certificates alike (design §10): a certificate whose cone part
 * lies in the dual of a face the rows force proves infeasibility as well. */
static bool supports(const PfRecord *record, unsigned need, bool face_normals)
{
    unsigned have = pf_record_capabilities(record);
    if (face_normals && (have & PF_CAN_FACE_DUAL))
        have |= PF_CAN_DUAL | PF_CAN_FARKAS;
    /* a standard request is attempted through a repair that may fail (design §10) */
    if (have & PF_CAN_REPAIR) have |= PF_CAN_DUAL | PF_CAN_FARKAS;
    return (have & need) == need;
}

PfStatus pf_replay(const PfTape *tape, PfRecoverState *state, bool face_normals)
{
    const unsigned need = required(state->kind);
    for (int64_t r = 0; r < tape->count; ++r)
    {
        const PfRecord record = pf_tape_record(tape, r);
        if (!supports(&record, need, face_normals)) return PF_INVALID;
    }
    state->face_normals = face_normals;
    state->failed = false;
    for (int64_t r = tape->count - 1; r >= 0 && !state->failed; --r)
    {
        const PfRecord record = pf_tape_record(tape, r);
        const PfRecordOps *ops = pf_record_ops(record.kind);
        PfUndo first = NULL, second = NULL;
        switch (state->kind)
        {
            case PREFOS_PRIMAL:
                first = ops->primal;
                break;
            case PREFOS_PRIMAL_DUAL:
                first = ops->primal, second = ops->dual;
                break;
            case PREFOS_FARKAS:
                first = ops->farkas;
                break;
            case PREFOS_RAY:
                first = ops->ray;
                break;
        }
        if (first) first(&record, state);
        if (second) second(&record, state);
    }
    return PF_OK;
}

void pf_factor_point(const PfCsr *R, const double *D, const double *h,
                     const double *x, double *w)
{
    for (int32_t t = 0; t < R->rows; ++t)
    {
        double rx = h[t];
        for (int64_t k = R->row_start[t]; k < R->row_start[t + 1]; ++k)
            rx += R->val[k] * x[R->col[k]];
        w[t] = D[t] * rx;
    }
}

/* out += M' u for a CSR matrix M, its row i at u[key[i]] (key NULL: u[i]). */
static void add_transposed(const PfCsr *M, const int32_t *key, const double *u,
                           double *out)
{
    for (int32_t i = 0; i < M->rows; ++i)
    {
        const double ui = u[key ? key[i] : i];
        for (int64_t k = M->row_start[i]; k < M->row_start[i + 1]; ++k)
            out[M->col[k]] += M->val[k] * ui;
    }
}

/* out += H x for H = Q + R'DR, with Q given by its upper triangle. */
static void add_hessian(const PfModel *model, const double *x, double *out)
{
    const PfCsr *Q = &model->Q;
    for (int32_t i = 0; i < Q->rows; ++i)
        for (int64_t k = Q->row_start[i]; k < Q->row_start[i + 1]; ++k)
        {
            const int32_t j = Q->col[k];
            out[i] += Q->val[k] * x[j];
            if (j != i) out[j] += Q->val[k] * x[i];
        }
    const PfCsr *R = &model->R;
    for (int32_t r = 0; r < R->rows; ++r)
    {
        double rx = 0.0;
        for (int64_t k = R->row_start[r]; k < R->row_start[r + 1]; ++k)
            rx += R->val[k] * x[R->col[k]];
        for (int64_t k = R->row_start[r]; k < R->row_start[r + 1]; ++k)
            out[R->col[k]] += R->val[k] * model->D[r] * rx;
    }
}

void pf_derive_z(const PfModel *model, PreFOSRecovery kind, const double *x,
                 const double *y, const double *affine_z, double *z)
{
    memset(z, 0, (size_t) model->n * sizeof(double));
    if (kind == PREFOS_PRIMAL_DUAL)
    {
        for (int32_t j = 0; j < model->n; ++j) z[j] = model->c[j];
        add_hessian(model, x, z);
    }
    add_transposed(&model->A, NULL, y, z);
    if (affine_z && model->G.rows > 0)
        add_transposed(&model->G, model->g_coord, affine_z, z);
    for (int32_t j = 0; j < model->n; ++j) z[j] = -z[j];
}

/* The magnitudes of the terms of grad f(x) + A'y + G'affine_z per column, each term
 * as pf_derive_z adds it: D only as a factor. */
static void term_sizes(const PfModel *model, const double *x, const double *y,
                       const double *affine_z, double *size)
{
    for (int32_t j = 0; j < model->n; ++j) size[j] = fabs(model->c[j]);
    const PfCsr *Q = &model->Q;
    for (int32_t i = 0; i < Q->rows; ++i)
        for (int64_t k = Q->row_start[i]; k < Q->row_start[i + 1]; ++k)
        {
            const int32_t j = Q->col[k];
            size[i] += fabs(Q->val[k] * x[j]);
            if (j != i) size[j] += fabs(Q->val[k] * x[i]);
        }
    const PfCsr *R = &model->R;
    for (int32_t r = 0; r < R->rows; ++r)
    {
        double rx = 0.0;
        for (int64_t k = R->row_start[r]; k < R->row_start[r + 1]; ++k)
            rx += R->val[k] * x[R->col[k]];
        for (int64_t k = R->row_start[r]; k < R->row_start[r + 1]; ++k)
            size[R->col[k]] += fabs(R->val[k] * model->D[r] * rx);
    }
    const PfCsr *A = &model->A;
    for (int32_t i = 0; i < A->rows; ++i)
        for (int64_t k = A->row_start[i]; k < A->row_start[i + 1]; ++k)
            size[A->col[k]] += fabs(A->val[k] * y[i]);
    const PfCsr *G = &model->G;
    for (int32_t i = 0; affine_z && i < G->rows; ++i)
    {
        const double u = affine_z[model->g_coord ? model->g_coord[i] : i];
        for (int64_t k = G->row_start[i]; k < G->row_start[i + 1]; ++k)
            size[G->col[k]] += fabs(G->val[k] * u);
    }
}

void pf_return_z(const PfModel *model, PreFOSRecovery kind, double tolerance,
                 const double *x, const double *y, const double *affine_z, double *z,
                 double *work)
{
    if (kind != PREFOS_PRIMAL_DUAL)
    {
        pf_derive_z(model, kind, x, y, affine_z, z);
        return;
    }
    double *derived = work, *size = work + model->n;
    pf_derive_z(model, kind, x, y, affine_z, derived);
    term_sizes(model, x, y, affine_z, size);
    for (int32_t j = 0; j < model->n; ++j)
    {
        const double scale = pf_max(1.0, size[j] + fabs(z[j]));
        if (!(fabs(z[j] - derived[j]) <= tolerance * scale)) z[j] = derived[j];
    }
}
