/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include <PreFOS/LocalElimination.h>

#include <string.h>

int main(void)
{
    PreFOSProblemData problem;
    PreFOSPresolver *presolver = NULL;
    PreFOSLocalEliminationSettings local =
        prefos_default_local_elimination_settings();

    memset(&problem, 0, sizeof(problem));
    if (PREFOS_VERSION_MAJOR != 0 || PREFOS_VERSION_MINOR != 1) return 1;
    if (prefos_create_presolver(&problem, NULL, &presolver) != PREFOS_STATUS_OK)
        return 1;
    if (prefos_set_local_elimination_settings(presolver, &local) !=
            PREFOS_STATUS_OK ||
        prefos_run_presolve(presolver) != PREFOS_STATUS_OK)
    {
        prefos_free_presolver(presolver);
        return 1;
    }
    prefos_free_presolver(presolver);
    return 0;
}
