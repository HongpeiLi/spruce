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
 * request. */
PfStatus pf_replay(const PfTape *tape, PfRecoverState *state, bool face_normals);

/* z from stationarity on the original problem: z = -(grad f(x) + A'y + G'affine_z),
 * or for a Farkas certificate z = -(A'y + G'affine_z). */
void pf_derive_z(const PfModel *model, PreFOSRecovery kind, const double *x,
                 const double *y, const double *affine_z, double *z);

#endif
