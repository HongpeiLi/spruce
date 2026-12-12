/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "options.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
    const char *key;
    size_t offset;
    double ipm, first_order, minimum, maximum;
} PfOptionInfo;

static const PfOptionInfo option_table[] = {
#define PF_OPTION(key, ipm, first_order, minimum, maximum, description)             \
    {#key, offsetof(PfOptions, key), ipm, first_order, minimum, maximum},
#include "options.def"
#undef PF_OPTION
};

enum
{
    OPTION_COUNT = sizeof(option_table) / sizeof(option_table[0])
};

static double *slot(PfOptions *options, const PfOptionInfo *info)
{
    return (double *) ((char *) options + info->offset);
}

static double read_slot(const PfOptions *options, const PfOptionInfo *info)
{
    return *(const double *) ((const char *) options + info->offset);
}

static const PfOptionInfo *find(const char *key)
{
    for (int k = 0; key && k < OPTION_COUNT; ++k)
        if (strcmp(option_table[k].key, key) == 0) return &option_table[k];
    return NULL;
}

void pf_options_preset(PfOptions *options, PreFOSPreset preset)
{
    for (int k = 0; k < OPTION_COUNT; ++k)
        *slot(options, &option_table[k]) = preset == PREFOS_PRESET_FIRST_ORDER
                                               ? option_table[k].first_order
                                               : option_table[k].ipm;
}

PfNumerics pf_options_numerics(const PfOptions *options)
{
    PfNumerics nm = pf_numerics_default();
    nm.feasibility = options->feasibility_tolerance;
    nm.hessian_growth = options->hessian_growth;
    return nm;
}

PreFOSOptions *prefos_options_create(PreFOSPreset preset)
{
    if (preset != PREFOS_PRESET_IPM && preset != PREFOS_PRESET_FIRST_ORDER)
        return NULL;
    PreFOSOptions *options = malloc(sizeof(PreFOSOptions));
    if (options) pf_options_preset(&options->values, preset);
    return options;
}

PreFOSStatus prefos_options_set(PreFOSOptions *options, const char *key,
                                double value)
{
    const PfOptionInfo *info = find(key);
    if (!options || !info || isnan(value) || value < info->minimum ||
        value > info->maximum)
        return PREFOS_INVALID;
    *slot(&options->values, info) = value;
    return PREFOS_OK;
}

PreFOSStatus prefos_options_get(const PreFOSOptions *options, const char *key,
                                double *value)
{
    const PfOptionInfo *info = find(key);
    if (!options || !info || !value) return PREFOS_INVALID;
    *value = read_slot(&options->values, info);
    return PREFOS_OK;
}

void prefos_options_free(PreFOSOptions *options)
{
    free(options);
}
