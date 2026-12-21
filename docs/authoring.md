<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

# Writing rules and primitives

How to add a reduction to Spruce. The trivial rules (`src/rules/lp/trivial.c`) and the
primitives `fix`, `bound`, `side` and `drop_row` (`src/primitives/`) are complete examples
of everything below.

## How a presolve runs

The problem lives in a mutable *workspace* (`src/core/workspace.h`): A and its transpose,
Q, the factor term R, G with its affine cones, the direct cones, bounds, sides and costs,
together with what rules read often (row activities, column locks, tags). Two kinds of
code act on it:

- a **rule** reads the workspace and proposes *plans*, short sequences of steps;
- a **primitive** applies one step: it checks that the step is valid on the workspace as
  it is now, writes one *record* to the tape, and changes the workspace.

The schedule (`src/schedule/`) runs the rules level by level and commits their plans in
order. Recovery replays the tape last record first, each record's inverse mapping a point
of the problem after the step to a point of the problem before it.

| | Rule | Primitive |
|---|---|---|
| reads the workspace | yes | yes |
| writes the workspace | never | only through the `sp_ws_*` maintenance functions |
| decides what to reduce | yes | no |
| checks validity | may, to avoid useless plans | always, against the current workspace |
| writes the tape | no | yes, one record per call |
| knows how to undo | no | yes, for every recovery it supports |

A wrong rule can only miss reductions, because a primitive refuses an invalid step. A
wrong primitive breaks recovery, so primitives get the careful reasoning and the
round-trip tests.

## A rule

```c
static bool enabled(const SpOptions *o) { return o->rule_example != 0.0; }

static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!sp_ws_row_live(ws, i))   /* candidates may have been removed since */
            continue;
        ...
        sp_plan_begin(ctx->plans);    /* steps up to sp_plan_end form one plan */
        sp_plan_bound(ctx->plans, j, SP_UPPER, value, i);
        sp_plan_drop_row(ctx->plans, i, SP_DROP_REDUNDANT, NULL);
        sp_plan_end(ctx->plans);
    }
}

const SpRule sp_rule_example = {"example", SP_MEDIUM,
                                SP_CHANGE(SP_ROW_ACTIVITY) | SP_CHANGE(SP_ROW_SIDES),
                                enabled, find};
```

Register the rule in `src/rules/registry.c` (the order within a level is the run order)
and give it a switch in `src/options/options.def`, for example
`SP_OPTION(rule_example, 1, 1, 0, 1, "what it does")` (its value in the interior-point
and first-order presets, minimum, maximum). Every tolerance, limit or budget the rule uses
is an option or a fixed value there too, not a literal in the rule.

- **Candidates and change tracking.** The maintenance functions report every change of
  the workspace as a kind (`src/core/changes.h`: a row's size, coefficients, sides or
  activity, a column's bounds, cost or locks, a cone's coordinates, ...) and the line it
  touched. A rule subscribes to the kinds its `watches` names. `ctx->rows` and `ctx->cols`
  hold the rows and columns that changed in those kinds since the rule last ran, each
  once, in the order of their first change; on its first run they hold every live row if
  it watches a kind of row change and every live column if it watches a kind of column
  change. Watch exactly what can create a new opportunity for the rule, and nothing
  else: each watched kind makes lines pending for it.
- **Read-only.** `ctx->ws` is `const`. Use the reading functions of `core/workspace.h`
  (`sp_ws_row_len`, `sp_matrix_cols(&ws->A, i)`, `sp_ws_coef(ws, i, j)`,
  `sp_ws_min_activity_without`, tags, locks, …).
- **Unsorted lines.** Rows and columns hold their entries in no particular order, an
  order that depends on the operations so far. Iterate a line through `sp_matrix_cols`
  and `sp_matrix_vals`, find one coefficient with `sp_ws_coef`, and compare two lines
  through a position map (`sp_matrix_multiple`). Where a choice between entries could fall
  to their order, break the tie by index (the lowest column or row), so that the result
  depends on the problem, not on its history.
- **Plans.** One helper per primitive (`schedule/plan.h`). The committer applies the steps
  of a plan in order and stops the plan at the first rejected step. Order the steps so
  that each makes the next one valid (the bound before the drop of a singleton row). A
  proof of variable length, such as the rows and weights of a combination
  (`SpCombination`), is copied by its helper into the payload of the plans, so the rule
  may reuse its arrays.
- **Scope.** Rules that argue from costs (dual fixing, `fix_at_infinity`, the singleton
  columns whose cost settles a side) or merge columns act only on columns where
  `sp_col_linear(tag)` holds (not in a cone, `Q`, `R` or `G`): their gradient is their
  cost. Rules that substitute a column through an equality take the columns where
  `sp_col_substitutable(tag)` holds (not in a direct cone). Rules that only tighten or
  relax bounds act on every column outside a direct cone: a bound the rows imply holds
  whatever the objective, and the inverse of `bound` moves a multiplier between the bound
  and its proof row without touching `x`.
- **No growth.** A presolve exists to hand the solver a smaller problem, and the solver's
  factorizations pay for every entry. Substituting x_j through a row writes the row's
  pattern into every other row of x_j and, through `Q`, a block into the Hessian, so the
  substitution helpers take a *fill limit*: the most nnz(A) + nnz(upper triangle of Q) may
  grow. The primitive counts the exact fill at commit and refuses the step beyond it.
  Rules pass 0, or -1 where the step must shrink the problem (block elimination); only
  elimination with fill, an option of the interior-point preset, passes a positive limit,
  within a budget relative to the input's size.
- **Infeasibility and unboundedness** are proved by primitives and proof steps (a bound
  crossing the other bound, `sp_plan_infeasible_row`, `sp_plan_unbounded_column`, an empty
  column with an improving infinite bound); a rule proposes the step that exposes them.
- **Cost.** The levels are TRIVIAL, FAST, MEDIUM, EXHAUSTIVE, STALLED (when the others
  find nothing more) and FINAL. TRIVIAL and FAST rules do work proportional to their
  candidates, not to the problem: they run to a fixed point, over and over. MEDIUM rules
  may scan the whole problem, because the schedule runs MEDIUM again only while a cycle
  removes a set share of the nonzeros (`round_progress`, 5% by default), that is
  O(log nnz) times, and FINAL rules run once. A rule that scans still skips a run without candidates, which has
  nothing new to find, and acts only on what changed: parallel rows propose only the
  groups that hold a candidate. What a later run would compute again for unchanged lines
  belongs in the rule's state (`SpRuleState`): parallel rows keep their hashes there and
  rehash only the rows that changed.
- **Memory.** A rule that cannot allocate its scratch memory sets `ctx->plans->failed` and
  returns; the schedule then stops with `SP_NO_MEMORY`.

## A primitive

One file, three parts. Add its step to `schedule/plan.h` (a helper and its case in
`sp_step_apply`) and its record kind to `primitives/tape.h`.

1. **Precondition.** Check everything that makes the transformation an equivalence, with
   the workspace as it is now: liveness, the proof (activity of the proof row,
   proportional rows, a column's locks and cost), numerical safety (pivot size, growth).
   Return `SP_REJECTED` without touching anything when it fails, `SP_INFEASIBLE` or
   `SP_UNBOUNDED` when the check proves one of them.
2. **Record, then apply.** Write the record (`sp_tape_begin`, `sp_tape_push(idx, val)`,
   `sp_tape_end`) with everything the inverse will need: data as it is *before* the
   change, such as the column of a fixed variable. A row the primitive leaves unchanged,
   such as the row of a proof, is not copied: `sp_snapshot_row` gives the number of a
   snapshot of it, which every record that needs the row while it is unchanged shares (a
   propagation that proves many bounds from one row stores the row once), and the inverse
   reads it with `sp_record_line`. Then change the workspace only through the maintenance
   functions of `core/workspace.h`: `sp_ws_set_bounds` and `sp_ws_set_bound`,
   `sp_ws_set_sides`, `sp_ws_shift_sides`, `sp_ws_add_cost`, `sp_ws_set_coef`,
   `sp_ws_combine_rows`, `sp_ws_remove_col`, `sp_ws_remove_row`. Each changes one line in
   one pass and keeps everything derived from it current: a new bound of x_j moves the
   activities of x_j's rows of A and of G and its bound tags; a new coefficient moves A
   and its transpose together, the row's activity and the column's locks; and every change
   is reported to the rules that watch its kind. Writing a field directly skips all of
   that. Document the record layout at the top of the file.
3. **Inverse.** `SpRecordOps` with the undo functions and the capabilities, registered in
   `src/primitives/registry.c`. Recovery replays records last to first on a point in the
   workspace's index space (`SpRecoverState`: `x`, `z` over columns, `y` over rows):
   - `primal`: restore the eliminated values of `x`;
   - `dual`: restore `y` (and the `z` entries later records need); the returned `z` is
     recomputed at the end from stationarity on the original problem, so a dual undo only
     has to get `y` right and keep `z` consistent for the records still to be undone;
   - `farkas`: the same without objective terms (`A'y + z = 0`);
   - `ray`: the recession direction (an eliminated column usually gets the value its
     defining relation gives with zero right-hand side).

   Declare a capability (`SP_CAN_PRIMAL`, `SP_CAN_DUAL`, ...) only if the undo is correct
   for it.

Dual convention (`include/spruce/spruce.h`): `∇f(x) + A'y + z = 0`, `y_i ≤ 0` at the lower
side of row i and `≥ 0` at its upper side, the same for `z_j` and the bounds of column j.

## Numerics

All tolerance decisions use `core/numerics.h`: `sp_le`, `sp_eq`, `sp_improves_lower`,
`sp_combine` (cancellation to zero), `sp_proportional`. Never compare a computed value with
`== 0.0`; exact comparisons are for structural facts (an absent entry, a bound copied as
is). Bounds that agree only within tolerance are not equal: closing a column between
them cuts the problem by their gap, which a row of small coefficients turns into a large
move of its other columns.

## Tests

- A **round trip** per primitive and per case of it: build a tiny problem
  (`tests/support.h`; `tests/fixture.h` builds a workspace from it), apply the primitive
  (directly, or through the rule with `run_rule`), solve the reduced problem by hand,
  recover (`recover`, `replay`), and check the KKT conditions of the original with
  `test_kkt`. Do the same for Farkas certificates and rays where the primitive claims them
  (`tests/certificates.h`). Problems with cones are built with `tests/conic_problem.h`.
- **Rejections**: every precondition that can fail, with the workspace unchanged
  (`sp_ws_check`, tape length).
- **Rules**: a problem where the rule must act and one where it must not; through the
  public interface where possible (`tests/test_presolve.c`).

A new test file `tests/test_NAME.c` is registered by adding `NAME` to the list in the
top-level `CMakeLists.txt`.

## Conventions

C11; `.clang-format` in the repository root; every file starts with the copyright and SPDX
lines; internal names `sp_*`/`Sp*`; files below about 800 lines, functions below about 80;
comments say what and why, in the present tense. Build and test with warnings as errors
and the sanitizers:

```sh
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug -DSPRUCE_WARNINGS_AS_ERRORS=ON \
  -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build/debug && ctest --test-dir build/debug --output-on-failure
```
