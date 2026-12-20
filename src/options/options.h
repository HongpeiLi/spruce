/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef SP_OPTIONS_H
#define SP_OPTIONS_H

#include "core/numerics.h"
#include <spruce/spruce.h>

typedef struct
{
#define SP_OPTION(key, ipm, first_order, minimum, maximum, description) double key;
#include "options.def"
#undef SP_OPTION
} SpOptions;

struct SpruceOptions
{
    SpOptions values;
};

void sp_options_preset(SpOptions *options, SprucePreset preset);

/* The tolerances the options imply. */
SpNumerics sp_options_numerics(const SpOptions *options);

#endif
