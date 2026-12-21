/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The options of a presolver (SpOptions) and the fixed values of the library
 * (sp_fixed), both generated from options.def. */

#ifndef SP_OPTIONS_H
#define SP_OPTIONS_H

#include "core/numerics.h"
#include <spruce/spruce.h>

typedef struct
{
#define SP_OPTION(key, ipm, first_order, minimum, maximum, description) double key;
#define SP_FIXED(key, value, description)
#include "options.def"
#undef SP_FIXED
#undef SP_OPTION
} SpOptions;

struct SpruceOptions
{
    SpOptions values;
};

typedef struct
{
#define SP_OPTION(key, ipm, first_order, minimum, maximum, description)
#define SP_FIXED(key, value, description) double key;
#include "options.def"
#undef SP_FIXED
#undef SP_OPTION
} SpFixed;

extern const SpFixed sp_fixed;

void sp_options_preset(SpOptions *options, SprucePreset preset);

/* The tolerances and limits the options imply. */
SpNumerics sp_options_numerics(const SpOptions *options);

#endif
