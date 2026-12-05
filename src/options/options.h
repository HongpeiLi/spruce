/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PF_OPTIONS_H
#define PF_OPTIONS_H

#include "core/numerics.h"
#include <PreFOS/PreFOS.h>

typedef struct
{
#define PF_OPTION(key, ipm, first_order, minimum, maximum, description) double key;
#include "options.def"
#undef PF_OPTION
} PfOptions;

struct PreFOSOptions
{
    PfOptions values;
};

void pf_options_preset(PfOptions *options, PreFOSPreset preset);

/* The tolerances the options imply. */
PfNumerics pf_options_numerics(const PfOptions *options);

#endif
