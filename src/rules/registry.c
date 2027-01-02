/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "schedule/rule.h"

extern const SpRule sp_rule_fixed_columns, sp_rule_empty_rows, sp_rule_empty_columns,
    sp_rule_singleton_rows, sp_rule_dual_fixing, sp_rule_singleton_columns,
    sp_rule_singleton_inequalities, sp_rule_doubleton_equations,
    sp_rule_doubleton_inequalities, sp_rule_propagation, sp_rule_redundant_rows,
    sp_rule_parallel_rows, sp_rule_parallel_columns, sp_rule_relax_bounds,
    sp_rule_dependent_rows, sp_rule_elimination, sp_rule_block_elimination,
    sp_rule_elimination_with_fill, sp_rule_projection, sp_rule_empty_cones,
    sp_rule_zero_affine, sp_rule_cone_faces, sp_rule_psd_split, sp_rule_kernel_faces,
    sp_rule_psd_merges, sp_rule_folding, sp_rule_folding_late;

/* Within a level, rules run in this order. */
static const SpRule *const rules[] = {
    &sp_rule_fixed_columns,       &sp_rule_empty_rows,
    &sp_rule_empty_columns,       &sp_rule_singleton_rows,
    &sp_rule_dual_fixing,         &sp_rule_empty_cones,
    &sp_rule_zero_affine,         &sp_rule_cone_faces,
    &sp_rule_kernel_faces,        &sp_rule_psd_merges,
    &sp_rule_singleton_columns,   &sp_rule_singleton_inequalities,
    &sp_rule_doubleton_equations, &sp_rule_doubleton_inequalities,
    &sp_rule_propagation,         &sp_rule_redundant_rows,
    &sp_rule_parallel_rows,       &sp_rule_parallel_columns,
    &sp_rule_psd_split,           &sp_rule_elimination,
    &sp_rule_block_elimination,   &sp_rule_elimination_with_fill,
    &sp_rule_projection,          &sp_rule_relax_bounds,
    &sp_rule_dependent_rows,      &sp_rule_folding,
    &sp_rule_folding_late,
};

const SpRule *const *sp_rules(int32_t *count)
{
    *count = (int32_t) (sizeof(rules) / sizeof(rules[0]));
    return rules;
}

bool sp_rule_conic(const SpRule *r)
{
    return r == &sp_rule_empty_cones || r == &sp_rule_zero_affine ||
           r == &sp_rule_cone_faces || r == &sp_rule_psd_split ||
           r == &sp_rule_kernel_faces || r == &sp_rule_psd_merges;
}

const SpRule *sp_rule_shares(const SpRule *r)
{
    return r == &sp_rule_elimination_with_fill ? &sp_rule_elimination
           : r == &sp_rule_folding_late        ? &sp_rule_folding
                                               : r;
}

bool sp_rule_complete(const SpRule *r)
{
    return sp_rule_shares(r) == &sp_rule_folding;
}
