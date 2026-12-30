/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Rules: detectors of reductions. A rule reads the workspace and proposes plans; it
 * never writes the workspace, only its own memo and state. The schedule hands it the
 * rows and columns, and the cones and rows of G, that changed in the ways it watches
 * since it last ran, each once, in the order of their first change, and commits its
 * plans afterwards. Its first run gets, of each sort whose kinds of change it
 * watches, every line that can act, in increasing order: every live row; every live
 * column but the empty coordinates of direct cones, which only a conic rule acts on,
 * through their cones (first_lines.h); the rows of G through their cones — every
 * live cone, for a rule that watches a kind of cone or of row of G, or a conic rule
 * that watches a kind of column. */

#ifndef SP_RULE_H
#define SP_RULE_H

#include "options/options.h"
#include "plan.h"

typedef enum
{
    SP_TRIVIAL = 0, /* run to a fixed point before every level */
    SP_OPENING,     /* once, before the others */
    SP_FAST,
    SP_MEDIUM,
    SP_EXHAUSTIVE,
    SP_STALLED, /* when the others find nothing more */
    SP_CLOSING, /* when none of these do, before FINAL */
    SP_FINAL    /* once, at the end */
} SpLevel;

/* A rule's own state, kept from run to run: scratch, so that a run costs what it
 * reads and not the size of the problem, and work left for a later run. The rule
 * makes it on a run that finds none; the schedule calls `release` at the end. It
 * holds no fact that a proposal relies on (the memo does): a run may always start
 * from a new one, and loses only the work left. `work` names the levels
 * (SP_LEVEL_BIT) at which a rule of the state has work left without candidates;
 * the schedule runs it there all the same: elimination's runs leave the run with
 * fill its pairs. */
typedef struct SpRuleState
{
    void (*release)(struct SpRuleState *state);
    uint32_t work;
} SpRuleState;

#define SP_LEVEL_BIT(level) (1u << (level))

typedef struct
{
    const SpWorkspace *ws;
    const SpOptions *options;
    const int32_t *rows,
        *cols; /* candidates; may include rows and columns removed since */
    int64_t n_rows, n_cols;
    SpPlans *plans;
    /* For a rule with `alters` kinds: the candidates that changed in one of them,
     * and its memo, one byte per column that it keeps from run to run, zero until
     * the rule writes it: *memo is NULL until sp_rule_memo makes it. The memo holds
     * facts about coefficients; the rule clears what the altered lines
     * invalidate. */
    const int32_t *altered_rows, *altered_cols;
    int64_t n_altered_rows, n_altered_cols;
    uint8_t **memo;
    SpRuleState **state; /* the rule's state, or NULL: none kept */
    /* The cones and rows of G among the candidates, and the rows of G that changed
     * in an `alters` kind; empty for a rule that watches none of their kinds. A
     * first run hands every live cone and no row of G: a rule that needs the rows
     * of G of its first run reads them through their cones. */
    const int32_t *cones, *affine_rows, *altered_affine_rows;
    int64_t n_cones, n_affine_rows, n_altered_affine_rows;
    /* The rule's first run: the rows and columns are every one that can act, each
     * once, in increasing order (above). */
    bool first;
} SpContext;

typedef struct
{
    const char *name;
    SpLevel level;
    uint32_t watches; /* SP_CHANGE(kind) bits: the kinds it subscribes to; and
                         SP_ALTERS(bits), below */
    bool (*enabled)(const SpOptions *options);
    void (*find)(const SpContext *ctx);
} SpRule;

/* A rule may keep a memo of facts about coefficients (SpContext): `watches` then
 * also holds, as SP_ALTERS(bits), the kinds of change that invalidate it. The shift
 * is an implementation limit, the bit layout of `watches`. */
#define SP_ALTERS_SHIFT 16
#define SP_ALTERS(bits) ((uint32_t) (bits) << SP_ALTERS_SHIFT)

/* The kinds rule r subscribes to, and those that invalidate its memo (0: none, and
 * no memo). */
static inline uint32_t sp_rule_watches(const SpRule *r)
{
    return r->watches & (SP_CHANGE(SP_CHANGE_KINDS) - 1u);
}

static inline uint32_t sp_rule_alters(const SpRule *r)
{
    return r->watches >> SP_ALTERS_SHIFT;
}

/* The rule's memo, made zero on the first call; NULL for a rule without one, or
 * when memory runs out. */
uint8_t *sp_rule_memo(const SpContext *ctx);

/* Every rule, in the order the rules of a level run. */
const SpRule *const *sp_rules(int32_t *count);

/* Whether rule r runs only while the problem has a cone: a conic rule. */
bool sp_rule_conic(const SpRule *r);

/* The rule whose candidates, memo and state rule r shares, or r itself: the same
 * rule run at a second level, as elimination with fill is elimination at STALLED,
 * and folding runs at OPENING and at CLOSING. Both watch the same kinds, and a run
 * of either takes the changes since either last ran. */
const SpRule *sp_rule_shares(const SpRule *r);

/* Whether what rule r commits leaves nothing that it would find: the lines that its
 * own commits change are then not handed to it. A fold leaves one line of each
 * class, and none like another. */
bool sp_rule_complete(const SpRule *r);

/* For rules on singleton columns: the candidate rows and the rows of the candidate
 * columns that have one entry, each once, in increasing order. The caller frees
 * `rows`. */
SpStatus sp_rows_of_singletons(const SpContext *ctx, SpIntVec *rows);

/* Sorts ids of [0, bound) in increasing order without repeats, in time linear in
 * their number (through room it reserves in `ids`). */
SpStatus sp_sort_ids(SpIntVec *ids, int32_t bound);

#endif
