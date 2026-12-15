/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "schedule/rule.h"

extern const PfRule pf_rule_fixed_columns, pf_rule_empty_rows, pf_rule_empty_columns,
    pf_rule_singleton_rows, pf_rule_dual_fixing, pf_rule_singleton_columns,
    pf_rule_singleton_inequalities, pf_rule_doubleton_equations, pf_rule_propagation,
    pf_rule_redundant_rows, pf_rule_parallel_rows, pf_rule_parallel_columns,
    pf_rule_relax_bounds, pf_rule_dependent_rows, pf_rule_elimination,
    pf_rule_block_elimination, pf_rule_elimination_with_fill, pf_rule_projection,
    pf_rule_empty_cones, pf_rule_zero_affine, pf_rule_cone_faces, pf_rule_psd_split;

/* Within a level, rules run in this order. */
static const PfRule *const rules[] = {
    &pf_rule_fixed_columns,         &pf_rule_empty_rows,
    &pf_rule_empty_columns,         &pf_rule_singleton_rows,
    &pf_rule_dual_fixing,           &pf_rule_empty_cones,
    &pf_rule_zero_affine,           &pf_rule_cone_faces,
    &pf_rule_singleton_columns,     &pf_rule_singleton_inequalities,
    &pf_rule_doubleton_equations,   &pf_rule_propagation,
    &pf_rule_redundant_rows,        &pf_rule_parallel_rows,
    &pf_rule_parallel_columns,      &pf_rule_psd_split,
    &pf_rule_elimination,           &pf_rule_block_elimination,
    &pf_rule_elimination_with_fill, &pf_rule_projection,
    &pf_rule_relax_bounds,          &pf_rule_dependent_rows,
};

const PfRule *const *pf_rules(int32_t *count)
{
    *count = (int32_t) (sizeof(rules) / sizeof(rules[0]));
    return rules;
}

bool pf_rule_conic(const PfRule *r)
{
    return r == &pf_rule_empty_cones || r == &pf_rule_zero_affine ||
           r == &pf_rule_cone_faces || r == &pf_rule_psd_split;
}

const PfRule *pf_rule_shares(const PfRule *r)
{
    return r == &pf_rule_elimination_with_fill ? &pf_rule_elimination : r;
}
