/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef SP_CLOCK_H
#define SP_CLOCK_H

#include <time.h>

/* Seconds on a monotonic clock where available. */
static inline double sp_seconds(void)
{
    struct timespec now;
    if (timespec_get(&now, TIME_UTC) != TIME_UTC) return 0.0;
    return (double) now.tv_sec + 1e-9 * (double) now.tv_nsec;
}

#endif
