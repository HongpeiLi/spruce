/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Recovery (design §10): the inverses on the tape, applied last record first. */

#ifndef PF_RECOVER_H
#define PF_RECOVER_H

#include "core/model.h"
#include "primitives/primitives.h"

/* Replays the tape on a point already placed in the workspace's index space. Returns
 * PF_INVALID (mapped to PREFOS_UNAVAILABLE) when a record does not support the
 * request. A record that supports a standard request only through a repair
 * (PF_CAN_REPAIR) attempts it; when one fails the replay stops with state->failed
 * set (mapped to PREFOS_NUMERICAL). */
PfStatus pf_replay(const PfTape *tape, PfRecoverState *state, bool face_normals);

/* w = D(Rx + h) over the rows of R, for a point x numbered as R's columns: what the
 * inverses of fix and substitute take the gradient of the factor term from
 * (PfRecoverState). */
void pf_factor_point(const PfCsr *R, const double *D, const double *h,
                     const double *x, double *w);

/* z from stationarity on the original problem: z = -(grad f(x) + A'y + G'affine_z),
 * or for a Farkas certificate z = -(A'y + G'affine_z); affine_z over the coordinates
 * of G (PfModel.g_coord). */
void pf_derive_z(const PfModel *model, PreFOSRecovery kind, const double *x,
                 const double *y, const double *affine_z, double *z);

/* The returned z (design §7, *Where the residual goes*): on entry the normals the
 * replay carries. Column j keeps its z_j when its stationarity residual r_j = (grad
 * f(x) + A'y + G'affine_z)_j + z_j is within `tolerance` at the scale of its terms,
 * max(1, sum of their magnitudes and |z_j|), and takes pf_derive_z's otherwise; a
 * Farkas certificate takes pf_derive_z's z. `work` holds 2 n doubles. */
void pf_return_z(const PfModel *model, PreFOSRecovery kind, double tolerance,
                 const double *x, const double *y, const double *affine_z, double *z,
                 double *work);

#endif
