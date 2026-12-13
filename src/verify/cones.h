/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Euclidean distances to the cones of PreFOS and to their dual cones.
 *
 * Every distance is exact up to roundoff: closed forms for the nonnegative orthant
 * and the second-order cones, eigenvalues for the PSD cone, and projections for the
 * exponential and power cones found by bisection on the univariate equation that
 * characterizes them (Friberg 2023 for the exponential cone, Hien 2015 for the power
 * cone). The exponential and power cones are not self-dual; their dual distances
 * follow from the Moreau decomposition v = P_K(v) - P_{K*}(-v), which gives
 * dist(w, K*) = ||P_K(-w)||. */

#ifndef PF_VERIFY_CONES_H
#define PF_VERIFY_CONES_H

#include "PreFOS/PreFOS.h"

#include <stdbool.h>
#include <stdint.h>

/* Whether type, dim, order and alpha describe a cone. */
bool pf_verify_cone_valid(const PreFOSCone *cone);

/* Doubles of scratch space that pf_verify_cone_distance and pf_verify_face_distance
 * need for the cone. */
int64_t pf_verify_cone_work(const PreFOSCone *cone);

/* Distance from v (cone->dim entries) to the cone, or to its dual cone when `dual`
 * is set; NaN when an entry of v is not finite. */
double pf_verify_cone_distance(const PreFOSCone *cone, const double *v, bool dual,
                               double *work);

/* Distance from v to the dual of the face F = K ∩ {x_Z = 0} of the cone, Z the slots
 * `zero` marks (design §10, face normals): F* = cl(K* + span e_Z), so the entries in
 * Z are free and the others are measured against the dual of F on them. Exact for
 * the faces restrict_cone makes (§7: a collapse, RSOC u = 0 or v = 0, PSD indices I
 * with every slot of their rows, EXP y = 0 and y = z = 0, POW x = 0 and y = 0) and
 * the sections of SOC, RSOC and POW; for other patterns it measures against the dual
 * of a smaller face or of K, which only overstates the distance (a PSD
 * off-diagonal in Z without its diagonal, EXP x = 0 alone). `work` holds
 * pf_verify_cone_work doubles. */
double pf_verify_face_distance(const PreFOSCone *cone, const double *v,
                               const unsigned char *zero, double *work);

/* Euclidean projections onto the exponential cone and onto the power cone with
 * exponent alpha. The result lies in the cone up to roundoff. */
void pf_verify_project_exp(const double v[3], double p[3]);
void pf_verify_project_pow(const double v[3], double alpha, double p[3]);

/* Membership in the exponential and power cones and their duals, without
 * tolerance. */
bool pf_verify_in_exp(const double v[3]);
bool pf_verify_in_exp_dual(const double v[3]);
bool pf_verify_in_pow(const double v[3], double alpha);
bool pf_verify_in_pow_dual(const double v[3], double alpha);

/* ||v||_2, free of overflow and underflow; NaN if an entry is NaN. */
double pf_verify_norm2(const double *v, int64_t n);

#endif
