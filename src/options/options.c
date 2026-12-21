/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "options.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
    const char *key;
    size_t offset;
    double ipm, first_order, minimum, maximum;
} SpOptionInfo;

static const SpOptionInfo option_table[] = {
#define SP_OPTION(key, ipm, first_order, minimum, maximum, description)             \
    {#key, offsetof(SpOptions, key), ipm, first_order, minimum, maximum},
#define SP_FIXED(key, value, description)
#include "options.def"
#undef SP_FIXED
#undef SP_OPTION
};

const SpFixed sp_fixed = {
#define SP_OPTION(key, ipm, first_order, minimum, maximum, description)
#define SP_FIXED(key, value, description) value,
#include "options.def"
#undef SP_FIXED
#undef SP_OPTION
};

enum
{
    OPTION_COUNT = sizeof(option_table) / sizeof(option_table[0])
};

static double *slot(SpOptions *options, const SpOptionInfo *info)
{
    return (double *) ((char *) options + info->offset);
}

static double read_slot(const SpOptions *options, const SpOptionInfo *info)
{
    return *(const double *) ((const char *) options + info->offset);
}

static const SpOptionInfo *find(const char *key)
{
    for (int k = 0; key && k < OPTION_COUNT; ++k)
        if (strcmp(option_table[k].key, key) == 0) return &option_table[k];
    return NULL;
}

void sp_options_preset(SpOptions *options, SprucePreset preset)
{
    for (int k = 0; k < OPTION_COUNT; ++k)
        *slot(options, &option_table[k]) = preset == SPRUCE_PRESET_FIRST_ORDER
                                               ? option_table[k].first_order
                                               : option_table[k].ipm;
}

SpNumerics sp_options_numerics(const SpOptions *o)
{
    SpNumerics nm;
    nm.feasibility = o->feasibility_tolerance;
    nm.zero = o->zero_tolerance;
    nm.cancellation = o->cancellation_factor * DBL_EPSILON;
    nm.huge = o->huge_bound;
    nm.pivot = o->elimination_pivot;
    nm.growth = o->elimination_growth;
    nm.hessian_growth = o->hessian_growth;
    nm.tiny = o->elimination_tiny;
    nm.gain_abs = o->bound_gain_absolute;
    nm.gain_rel = o->bound_gain_relative;
    nm.dependency = o->dependent_tolerance;
    nm.weight = o->dependent_weight;
    nm.activity_refresh = (int64_t) o->activity_refresh;
    nm.activity_check = o->activity_check;
    nm.free_residual = o->free_stationarity_factor * DBL_EPSILON;
    nm.free_extra = (int64_t) o->free_stationarity_extra;
    nm.free_iterations = (int64_t) o->free_stationarity_iterations;
    nm.strict = false;
    return nm;
}

SpNumerics sp_numerics_default(void)
{
    SpOptions options;
    sp_options_preset(&options, SPRUCE_PRESET_IPM);
    return sp_options_numerics(&options);
}

SpruceOptions *spruce_options_create(SprucePreset preset)
{
    if (preset != SPRUCE_PRESET_IPM && preset != SPRUCE_PRESET_FIRST_ORDER)
        return NULL;
    SpruceOptions *options = malloc(sizeof(SpruceOptions));
    if (options) sp_options_preset(&options->values, preset);
    return options;
}

SpruceStatus spruce_options_set(SpruceOptions *options, const char *key,
                                double value)
{
    const SpOptionInfo *info = find(key);
    if (!options || !info || isnan(value) || value < info->minimum ||
        value > info->maximum)
        return SPRUCE_INVALID;
    *slot(&options->values, info) = value;
    return SPRUCE_OK;
}

SpruceStatus spruce_options_get(const SpruceOptions *options, const char *key,
                                double *value)
{
    const SpOptionInfo *info = find(key);
    if (!options || !info || !value) return SPRUCE_INVALID;
    *value = read_slot(&options->values, info);
    return SPRUCE_OK;
}

void spruce_options_free(SpruceOptions *options)
{
    free(options);
}
