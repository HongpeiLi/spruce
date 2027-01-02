/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "primitives.h"

extern const SpRecordOps sp_fix_ops, sp_fix_at_infinity_ops, sp_bound_ops,
    sp_side_ops, sp_drop_row_ops, sp_substitute_ops, sp_merge_ops, sp_project_ops,
    sp_restrict_cone_ops, sp_split_cone_ops, sp_restrict_kernel_ops, sp_fold_ops,
    sp_fix_many_ops, sp_bound_many_ops, sp_substitute_many_ops;

/* The operations of a kind out of range, which no record has: no capability, so a
 * recovery that met one would be refused rather than skip it. */
static const SpRecordOps unsupported = {"unsupported", 0, NULL, NULL, NULL, NULL};

const SpRecordOps *sp_record_ops(SpRecordKind kind)
{
    static const SpRecordOps *const table[SP_RECORD_KINDS] = {
        [SP_REC_FIX] = &sp_fix_ops,
        [SP_REC_FIX_AT_INFINITY] = &sp_fix_at_infinity_ops,
        [SP_REC_BOUND] = &sp_bound_ops,
        [SP_REC_SIDE] = &sp_side_ops,
        [SP_REC_DROP_ROW] = &sp_drop_row_ops,
        [SP_REC_SUBSTITUTE] = &sp_substitute_ops,
        [SP_REC_MERGE] = &sp_merge_ops,
        [SP_REC_PROJECT] = &sp_project_ops,
        [SP_REC_RESTRICT_CONE] = &sp_restrict_cone_ops,
        [SP_REC_SPLIT_CONE] = &sp_split_cone_ops,
        [SP_REC_RESTRICT_KERNEL] = &sp_restrict_kernel_ops,
        [SP_REC_FOLD] = &sp_fold_ops,
        [SP_REC_FIX_MANY] = &sp_fix_many_ops,
        [SP_REC_BOUND_MANY] = &sp_bound_many_ops,
        [SP_REC_SUBSTITUTE_MANY] = &sp_substitute_many_ops,
    };
    return (unsigned) kind < SP_RECORD_KINDS && table[kind] ? table[kind]
                                                            : &unsupported;
}

unsigned sp_record_capabilities(const SpRecord *record)
{
    typedef unsigned (*PerRecord)(const SpRecord *);
    static const PerRecord table[SP_RECORD_KINDS] = {
        [SP_REC_RESTRICT_CONE] = sp_restrict_cone_capabilities,
    };
    const SpRecordKind kind = record->kind;
    if ((unsigned) kind < SP_RECORD_KINDS && table[kind]) return table[kind](record);
    return sp_record_ops(kind)->capabilities;
}
