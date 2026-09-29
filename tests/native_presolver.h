/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PREFOS_TEST_NATIVE_PRESOLVER_H
#define PREFOS_TEST_NATIVE_PRESOLVER_H

#include <PreFOS/LocalElimination.h>

/* Pass-isolation tests assert specific native rows, ordering and counters.
 * Disable the preceding local stage explicitly; default composition is covered
 * by test_local_elimination.c and the solver-backed differential suites.
 */
static PreFOSStatus create_native_presolver(const PreFOSProblemData *problem,
                                            const PreFOSSettings *settings,
                                            PreFOSPresolver **presolver)
{
    PreFOSStatus status = prefos_create_presolver(problem, settings, presolver);
    if (status != PREFOS_STATUS_OK) return status;
    status = prefos_set_local_elimination_settings(*presolver, NULL);
    if (status != PREFOS_STATUS_OK)
    {
        prefos_free_presolver(*presolver);
        *presolver = NULL;
    }
    return status;
}

#endif
