/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "eigen.h"
#include "options/options.h"

#include <float.h>
#include <math.h>

/* The off-diagonal mass at which the diagonal is accepted: by Weyl's inequality
 * each eigenvalue is then within eps^1.5 * ||a||_F of a diagonal entry. */
#define SP_VERIFY_JACOBI_OFF (DBL_EPSILON * DBL_EPSILON * DBL_EPSILON)

/* Rotates rows and columns p < q of a so that a[p][q] becomes zero. */
static void rotate(int32_t n, double *a, int32_t p, int32_t q)
{
    const double apq = a[(int64_t) p * n + q];
    const double theta =
        (a[(int64_t) q * n + q] - a[(int64_t) p * n + p]) / (2.0 * apq);
    /* The smaller root of t^2 + 2 theta t - 1 = 0 keeps the angle below pi / 4,
     * which is what makes the cyclic method converge; for huge theta the root is
     * 1 / (2 theta) and theta^2 would overflow. */
    const double t =
        fabs(theta) > 1e150
            ? 0.5 / theta
            : copysign(1.0 / (fabs(theta) + sqrt(theta * theta + 1.0)), theta);
    const double c = 1.0 / sqrt(t * t + 1.0), s = t * c, tau = s / (1.0 + c);
    a[(int64_t) p * n + p] -= t * apq;
    a[(int64_t) q * n + q] += t * apq;
    a[(int64_t) p * n + q] = a[(int64_t) q * n + p] = 0.0;
    for (int32_t r = 0; r < n; ++r)
    {
        if (r == p || r == q) continue;
        double *arp = &a[(int64_t) r * n + p], *arq = &a[(int64_t) r * n + q];
        const double vp = *arp, vq = *arq;
        *arp = vp - s * (vq + tau * vp);
        *arq = vq + s * (vp - tau * vq);
        a[(int64_t) p * n + r] = *arp;
        a[(int64_t) q * n + r] = *arq;
    }
}

void sp_verify_eigenvalues(int32_t order, double *a, double *w)
{
    const int32_t n = order;
    double norm = 0.0;
    for (int64_t k = 0; k < (int64_t) n * n; ++k) norm += a[k] * a[k];
    /* Cyclic Jacobi converges quadratically and needs about ten sweeps in
     * practice; the cap, evaluate_jacobi_sweeps (options.def), only guards against
     * an unforeseen stall. */
    for (int sweep = 0; sweep < sp_fixed.evaluate_jacobi_sweeps; ++sweep)
    {
        double off = 0.0;
        for (int32_t p = 0; p < n; ++p)
            for (int32_t q = p + 1; q < n; ++q)
                off += a[(int64_t) p * n + q] * a[(int64_t) p * n + q];
        if (!(off > SP_VERIFY_JACOBI_OFF * norm)) break;
        for (int32_t p = 0; p < n; ++p)
            for (int32_t q = p + 1; q < n; ++q)
            {
                const double apq = a[(int64_t) p * n + q];
                if (apq == 0.0) continue;
                /* An entry below the roundoff of both diagonal entries cannot move
                 * them; dropping it lets the iteration end with exact zeros. */
                const double app = fabs(a[(int64_t) p * n + p]);
                const double aqq = fabs(a[(int64_t) q * n + q]);
                if (sweep > 3 && app + 100.0 * fabs(apq) == app &&
                    aqq + 100.0 * fabs(apq) == aqq)
                {
                    a[(int64_t) p * n + q] = a[(int64_t) q * n + p] = 0.0;
                    continue;
                }
                rotate(n, a, p, q);
            }
    }
    for (int32_t i = 0; i < n; ++i) w[i] = a[(int64_t) i * n + i];
}
