/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "primitives.h"

extern const PfRecordOps pf_fix_ops, pf_fix_at_infinity_ops, pf_bound_ops,
    pf_side_ops, pf_drop_row_ops, pf_substitute_ops, pf_merge_ops, pf_project_ops,
    pf_restrict_cone_ops, pf_split_cone_ops;

/* Kinds without an implementation yet never reach the tape; refusing them keeps the
 * capability check honest if one ever does. */
static const PfRecordOps unsupported = {"unsupported", 0, NULL, NULL, NULL, NULL};

const PfRecordOps *pf_record_ops(PfRecordKind kind)
{
    static const PfRecordOps *const table[PF_RECORD_KINDS] = {
        [PF_REC_FIX] = &pf_fix_ops,
        [PF_REC_FIX_AT_INFINITY] = &pf_fix_at_infinity_ops,
        [PF_REC_BOUND] = &pf_bound_ops,
        [PF_REC_SIDE] = &pf_side_ops,
        [PF_REC_DROP_ROW] = &pf_drop_row_ops,
        [PF_REC_SUBSTITUTE] = &pf_substitute_ops,
        [PF_REC_MERGE] = &pf_merge_ops,
        [PF_REC_PROJECT] = &pf_project_ops,
        [PF_REC_RESTRICT_CONE] = &pf_restrict_cone_ops,
        [PF_REC_SPLIT_CONE] = &pf_split_cone_ops,
    };
    return (unsigned) kind < PF_RECORD_KINDS && table[kind] ? table[kind]
                                                            : &unsupported;
}

unsigned pf_record_capabilities(const PfRecord *record)
{
    typedef unsigned (*PerRecord)(const PfRecord *);
    static const PerRecord table[PF_RECORD_KINDS] = {
        [PF_REC_RESTRICT_CONE] = pf_restrict_cone_capabilities,
    };
    const PfRecordKind kind = record->kind;
    if ((unsigned) kind < PF_RECORD_KINDS && table[kind]) return table[kind](record);
    return pf_record_ops(kind)->capabilities;
}
