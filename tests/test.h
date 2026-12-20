/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* A minimal test harness: CHECK fails the current test, RUN reports and counts. */

#ifndef SP_TEST_H
#define SP_TEST_H

#include <stdio.h>

#define CHECK(condition)                                                            \
    do                                                                              \
    {                                                                               \
        if (!(condition))                                                           \
        {                                                                           \
            fprintf(stderr, "  %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,      \
                    #condition);                                                    \
            return 1;                                                               \
        }                                                                           \
    } while (0)

#define RUN(test, failures)                                                         \
    do                                                                              \
    {                                                                               \
        const int failed_ = (test) ();                                              \
        printf("%s %s\n", failed_ ? "FAIL" : "ok  ", #test);                        \
        (failures) += failed_;                                                      \
    } while (0)

#endif
