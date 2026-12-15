/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Rules (design §8): detectors of reductions. A rule reads the workspace and
 * proposes plans; it never writes the workspace, only its own memo and state. The
 * schedule hands it the rows and columns, and the cones and rows of G, that changed
 * in the ways it watches since it last ran, each once, in the order of their first
 * change, and commits its plans afterwards. Its first run gets, of each sort whose
 * kinds of change it watches, every line that can act, in increasing order: every
 * live row; every live column but the empty coordinates of direct cones, which
 * only a conic rule acts on, through their cones (first_lines.h, design §9); the
 * rows of G through their cones — every live cone, for a rule that watches a kind
 * of cone or of row of G, or a conic rule that watches a kind of column. */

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

/* A rule's own state, kept from run to run: scratch, so that a run costs what it
 * reads and not the size of the problem, and work left for a later run. The rule
 * makes it on a run that finds none; the schedule calls `release` at the end. It
 * holds no fact that a proposal relies on (the memo does): a run may always start
 * from a new one, and loses only the work left. `work` names the levels
 * (PF_LEVEL_BIT) at which a rule of the state has work left without candidates;
 * the schedule runs it there all the same: elimination's runs leave the run with
 * fill its pairs (design §8). */
typedef struct PfRuleState
{
    void (*release)(struct PfRuleState *state);
    uint32_t work;
} PfRuleState;

#define PF_LEVEL_BIT(level) (1u << (level))

typedef struct
{
    const PfWorkspace *ws;
    const PfOptions *options;
    const int32_t *rows,
        *cols; /* candidates; may include rows and columns removed since */
    int64_t n_rows, n_cols;
    PfPlans *plans;
    /* For a rule with `alters` kinds: the candidates that changed in one of them,
     * and its memo, one byte per column that it keeps from run to run, zero until
     * the rule writes it: *memo is NULL until pf_rule_memo makes it. The memo holds
     * facts about coefficients (design §2, principle 6); the rule clears what the
     * altered lines invalidate. */
    const int32_t *altered_rows, *altered_cols;
    int64_t n_altered_rows, n_altered_cols;
    uint8_t **memo;
    PfRuleState **state; /* the rule's state, or NULL: none kept */
    /* The cones and rows of G among the candidates, and the rows of G that changed
     * in an `alters` kind; empty for a rule that watches none of their kinds. A
     * first run hands every live cone and no row of G: a rule that needs the rows
     * of G of its first run reads them through their cones. */
    const int32_t *cones, *affine_rows, *altered_affine_rows;
    int64_t n_cones, n_affine_rows, n_altered_affine_rows;
    /* The rule's first run: the rows and columns are every one that can act, each
     * once, in increasing order (above). */
    bool first;
} PfContext;

typedef struct
{
    const char *name;
    PfLevel level;
    uint32_t watches; /* PF_CHANGE(kind) bits: the kinds it subscribes to; and
                         PF_ALTERS(bits), below */
    bool (*enabled)(const PfOptions *options);
    void (*find)(const PfContext *ctx);
} PfRule;

/* A rule may keep a memo of facts about coefficients (PfContext): `watches` then
 * also holds, as PF_ALTERS(bits), the kinds of change that invalidate it. */
#define PF_ALTERS_SHIFT 16
#define PF_ALTERS(bits) ((uint32_t) (bits) << PF_ALTERS_SHIFT)

/* The kinds rule r subscribes to, and those that invalidate its memo (0: none, and
 * no memo). */
static inline uint32_t pf_rule_watches(const PfRule *r)
{
    return r->watches & (PF_CHANGE(PF_CHANGE_KINDS) - 1u);
}

static inline uint32_t pf_rule_alters(const PfRule *r)
{
    return r->watches >> PF_ALTERS_SHIFT;
}

/* The rule's memo, made zero on the first call; NULL for a rule without one, or
 * when memory runs out. */
uint8_t *pf_rule_memo(const PfContext *ctx);

/* Every rule, in the order the rules of a level run. */
const PfRule *const *pf_rules(int32_t *count);

/* Whether rule r runs only while the problem has a cone (design §8, conic rules). */
bool pf_rule_conic(const PfRule *r);

/* The rule whose candidates, memo and state rule r shares, or r itself: the same
 * rule run at a second level, as elimination with fill is elimination at STALLED
 * (design §8). Both watch the same kinds, and a run of either takes the changes
 * since either last ran. */
const PfRule *pf_rule_shares(const PfRule *r);

/* For rules on singleton columns: the candidate rows and the rows of the candidate
 * columns that have one entry, each once, in increasing order. The caller frees
 * `rows`. */
PfStatus pf_rows_of_singletons(const PfContext *ctx, PfIntVec *rows);

/* Sorts ids of [0, bound) in increasing order without repeats, in time linear in
 * their number (through room it reserves in `ids`). */
PfStatus pf_sort_ids(PfIntVec *ids, int32_t bound);

#endif
