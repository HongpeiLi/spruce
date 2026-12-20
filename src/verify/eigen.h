/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Eigenvalues of a dense symmetric matrix by the cyclic Jacobi method.
 *
 * Jacobi costs O(order^3) per sweep, more than a tridiagonal QR, but it is short,
 * has no special cases and is accurate to a few units of roundoff relative to the
 * norm of the matrix, which is what an independent check of PSD membership needs.
 * It is meant for blocks of order up to a few hundred. */

#ifndef SP_VERIFY_EIGEN_H
#define SP_VERIFY_EIGEN_H

#include <stdint.h>

/* Overwrites the order x order row-major symmetric matrix a and stores its
 * eigenvalues, in no particular order, in w. Entries must be finite. */
void sp_verify_eigenvalues(int32_t order, double *a, double *w);

#endif
