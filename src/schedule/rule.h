/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Rules (design §8): detectors of reductions. A rule reads the workspace and
 * proposes plans; it never writes. The schedule hands it the rows and columns that
 * changed in the ways it watches since it last ran, each once, in the order of
 * their first change — on its first run, every live row if it watches a kind of row
 * change and every live column if it watches a kind of column change — and commits
 * its plans afterwards. */

#ifndef PF_RULE_H
#define PF_RULE_H

#include "options/options.h"
#include "plan.h"

typedef enum
{
    PF_TRIVIAL = 0, /* run to a fixed point before every level */
    PF_FAST,
    PF_MEDIUM,
    PF_EXHAUSTIVE,
    PF_STALLED, /* when the others find nothing more, before FINAL */
    PF_FINAL,   /* once, at the end */
    PF_LEVELS
} PfLevel;

typedef struct
{
    const PfWorkspace *ws;
    const PfOptions *options;
    const int32_t *rows,
        *cols; /* candidates; may include rows and columns removed since */
    int64_t n_rows, n_cols;
    PfPlans *plans;
} PfContext;

typedef struct
{
    const char *name;
    PfLevel level;
    uint32_t watches; /* PF_CHANGE(kind) bits: the kinds it subscribes to */
    bool (*enabled)(const PfOptions *options);
    void (*find)(const PfContext *ctx);
} PfRule;

/* Every rule, in the order the rules of a level run. */
const PfRule *const *pf_rules(int32_t *count);

/* For rules on singleton columns: the candidate rows and the rows of the candidate
 * columns that have one entry, each once, in increasing order. The caller frees
 * `rows`. */
PfStatus pf_rows_of_singletons(const PfContext *ctx, PfIntVec *rows);

#endif
