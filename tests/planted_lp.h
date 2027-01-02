/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Small random linear programs with a planted solution, for tests that take a point
 * of what a presolve left back to the input. */

#ifndef SP_TEST_PLANTED_LP_H
#define SP_TEST_PLANTED_LP_H

#include "support.h"

static inline uint64_t planted_random(uint64_t *s)
{
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s * 0x2545F4914F6CDD1DULL;
}

static inline int32_t planted_below(uint64_t *s, int32_t n)
{
    return (int32_t) ((planted_random(s) >> 33) % (uint64_t) n);
}

/* A value v in an interval of a random kind, and a multiplier that fits: an
 * equation (only for rows), an active side, or sides away from v. */
static inline double plant_side(uint64_t *s, double v, bool row, double *lo,
                                double *hi)
{
    const double push =
        planted_below(s, 3) == 0 ? 0.0 : 0.5 * (1 + planted_below(s, 5));
    *lo = -INFINITY, *hi = INFINITY;
    switch (planted_below(s, row ? 6 : 5))
    {
        case 0: /* free, or nearly */
            if (row) *lo = v - 1 - planted_below(s, 3);
            return 0.0;
        case 1:
            *hi = v;
            if (planted_below(s, 2)) *lo = v - 1 - planted_below(s, 4);
            return push;
        case 2:
            *lo = v;
            if (planted_below(s, 2)) *hi = v + 1 + planted_below(s, 4);
            return -push;
        case 3:
        case 4:
            *lo = v - planted_below(s, 3) - 1, *hi = v + planted_below(s, 3) + 1;
            return 0.0;
        default:
            *lo = *hi = v;
            return planted_below(s, 2) ? push : -push;
    }
}

enum
{
    PLANTED_COLS = 9,
    PLANTED_ROWS = 8
};

/* Short rows of small whole numbers, a point x and multipliers that make it
 * optimal: c = -(A'y + z). */
static inline void planted_lp(TestProblem *t, uint64_t *s, double *optimum)
{
    double A[PLANTED_ROWS * PLANTED_COLS] = {0}, x[PLANTED_COLS], c[PLANTED_COLS];
    double rl[PLANTED_ROWS], ru[PLANTED_ROWS], cl[PLANTED_COLS], cu[PLANTED_COLS];
    for (int32_t j = 0; j < PLANTED_COLS; ++j)
    {
        x[j] = planted_below(s, 7) - 3;
        c[j] = -plant_side(s, x[j], false, &cl[j], &cu[j]);
    }
    for (int32_t i = 0; i < PLANTED_ROWS; ++i)
    {
        static const double values[] = {1, 1, 1, -1, -1, 2, -2, 3};
        for (int32_t k = 1 + planted_below(s, 4); k > 0; --k)
            A[i * PLANTED_COLS + planted_below(s, PLANTED_COLS)] =
                values[planted_below(s, 8)];
        double v = 0.0;
        for (int32_t j = 0; j < PLANTED_COLS; ++j)
            v += A[i * PLANTED_COLS + j] * x[j];
        const double y = plant_side(s, v, true, &rl[i], &ru[i]);
        for (int32_t j = 0; j < PLANTED_COLS; ++j)
            c[j] -= y * A[i * PLANTED_COLS + j];
    }
    *optimum = 0.0;
    for (int32_t j = 0; j < PLANTED_COLS; ++j) *optimum += c[j] * x[j];
    test_problem(t, PLANTED_ROWS, PLANTED_COLS, A, rl, ru, cl, cu, c);
}

static inline double objective(const SpruceProblem *p, const double *x)
{
    double value = p->c0;
    for (int32_t j = 0; j < p->n; ++j) value += p->c[j] * x[j];
    return value;
}

#endif
