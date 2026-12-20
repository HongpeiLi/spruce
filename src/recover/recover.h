/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Recovery (design §10): the inverses on the tape, applied last record first. */

#ifndef SP_RECOVER_H
#define SP_RECOVER_H

#include "core/model.h"
#include "primitives/primitives.h"

/* Replays the tape on a point already placed in the workspace's index space. Returns
 * SP_INVALID (mapped to SPRUCE_UNAVAILABLE) when a record does not support the
 * request. A record that supports a standard request only through a repair
 * (SP_CAN_REPAIR) attempts it; when one fails the replay stops with state->failed
 * set (mapped to SPRUCE_NUMERICAL). */
SpStatus sp_replay(const SpTape *tape, SpRecoverState *state, bool face_normals);

/* w = D(Rx + h) over the rows of R, for a point x numbered as R's columns: what the
 * inverses of fix and substitute take the gradient of the factor term from
 * (SpRecoverState). */
void sp_factor_point(const SpCsr *R, const double *D, const double *h,
                     const double *x, double *w);

/* z from stationarity on the original problem: z = -(grad f(x) + A'y + G'affine_z),
 * or for a Farkas certificate z = -(A'y + G'affine_z); affine_z over the coordinates
 * of G (SpModel.g_coord). */
void sp_derive_z(const SpModel *model, SpruceRecovery kind, const double *x,
                 const double *y, const double *affine_z, double *z);

/* The returned z (design §7, *Where the residual goes*): on entry the normals the
 * replay carries. Column j keeps its z_j when its stationarity residual r_j = (grad
 * f(x) + A'y + G'affine_z)_j + z_j is within `tolerance` at the scale of its terms,
 * max(1, sum of their magnitudes and |z_j|), and takes sp_derive_z's otherwise; a
 * Farkas certificate takes sp_derive_z's z. `work` holds 2 n doubles. */
void sp_return_z(const SpModel *model, SpruceRecovery kind, double tolerance,
                 const double *x, const double *y, const double *affine_z, double *z,
                 double *work);

#endif
