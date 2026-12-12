<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

# Writing rules and primitives

How to add a reduction to PreFOS 2. Read [design.md](design.md) first; this page is the
practical companion. The trivial rules (`src/rules/lp/trivial.c`) and the primitives `fix`,
`bound`, `side` and `drop_row` (`src/primitives/`) are complete examples of everything below.

## The division of labour

| | Rule | Primitive |
|---|---|---|
| reads the workspace | yes | yes |
| writes the workspace | never | only through `pf_ws_*` maintenance functions |
| decides what to reduce | yes | no |
| checks validity | may, to avoid useless plans | always, against the current workspace |
| writes the tape | no | yes, one record per call |
| knows how to undo | no | yes, for every recovery it supports |

A wrong rule can only miss reductions. A wrong primitive breaks recovery, so primitives get
the careful reasoning and the round-trip tests.

## A rule

```c
static bool enabled(const PfOptions *o) { return o->rule_example != 0.0; }

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!pf_ws_row_live(ws, i))   /* candidates may have been removed since */
            continue;
        ...
        pf_plan_begin(ctx->plans);    /* steps up to pf_plan_end form one plan */
        pf_plan_bound(ctx->plans, j, PF_UPPER, value, i);
        pf_plan_drop_row(ctx->plans, i, PF_DROP_REDUNDANT, NULL);
        pf_plan_end(ctx->plans);
    }
}

const PfRule pf_rule_example = {"example", PF_MEDIUM,
                                PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_ROW_SIDES),
                                enabled, find};
```

- **Candidates.** The rule subscribes to the kinds of change `watches` names. `ctx->rows`
  and `ctx->cols` hold the rows and columns that changed in those kinds since the rule last
  ran, each once, in the order of their first change; on the first run they hold every
  live row if it watches a kind of row change and every live column if it watches a kind
  of column change. Watch exactly what can create a new opportunity for the rule, and
  nothing else: each watched kind makes lines pending for it.
- **Read-only.** `ctx->ws` is `const`. Use the reading functions of `core/workspace.h`
  (`pf_ws_row_len`, `pf_matrix_cols(&ws->A, i)`, `pf_ws_coef(ws, i, j)`,
  `pf_ws_min_activity_without`, tags, locks, …).
- **Unsorted lines.** Rows and columns hold their entries in no particular order, an
  order that depends on the operations so far. Iterate a line through
  `pf_matrix_cols` and `pf_matrix_vals`, find one coefficient with `pf_ws_coef`, and
  compare two lines through a position map (`pf_matrix_multiple`). Where a choice
  between entries could fall to their order, break the tie by index (the lowest
  column or row), so that the result depends on the problem, not on its history.
- **Plans.** One helper per primitive (`schedule/plan.h`). The committer applies the steps
  of a plan in order and stops the plan at the first rejected step. Order the steps so that
  each makes the next one valid (the bound before the drop of a singleton row). A proof of
  variable length, such as the rows and weights of a combination (`PfCombination`), is
  copied by its helper into the payload of the plans, so the rule may reuse its arrays.
- **Scope.** Rules that argue from costs (dual fixing, `fix_at_infinity`, the singleton
  columns whose cost settles a side) or merge columns act only on columns where
  `pf_col_linear(tag)` holds (not in a cone, `Q`, `R` or `G`): their gradient is their
  cost. Rules that substitute a column through an equality take the columns where
  `pf_col_substitutable(tag)` holds (not in a direct cone): the substitution rewrites the
  quadratic terms, and the fill limit of the plan, zero for every rule so far, keeps it
  from growing the problem (design §8). Rules that only tighten or relax bounds act on
  every column outside a direct cone: a bound the rows imply holds whatever the
  objective, and the inverse of `bound` moves a multiplier between the bound and its
  proof row without touching `x`.
- **Infeasibility and unboundedness** are proved by primitives and proof steps (a bound
  crossing the other bound, `pf_plan_infeasible_row`, `pf_plan_unbounded_column`, an empty
  column with an improving infinite bound); a rule proposes the step that exposes them.
- **Cost.** TRIVIAL and FAST rules do work proportional to their candidates, not to
  the problem: they run to a fixed point, over and over. MEDIUM rules may scan the
  whole problem, because the schedule runs MEDIUM O(log nnz) times (each further
  cycle must remove 5% of the nonzeros), and FINAL rules run once. A rule that scans
  still skips a run without candidates, which has nothing new to find, and acts only
  on what changed: parallel rows propose only the groups that hold a candidate. What a
  later run would compute again for unchanged lines belongs in the rule's state
  (`PfRuleState`): parallel rows keep their hashes there and rehash only the rows
  that changed.
- **Memory.** A rule that cannot allocate its scratch memory sets `ctx->plans->failed`
  and returns; the schedule then stops with `PF_NO_MEMORY`.

Register a new rule in `src/rules/registry.c` (the order within a level is the run order)
and give it an option in `src/options/options.def`.

## A primitive

One file, three parts:

1. **Precondition.** Check everything that makes the transformation an equivalence, with
   the workspace as it is now: liveness, the proof (activity of the proof row, proportional
   rows, a column's locks and cost), numerical safety (pivot size, growth). Return
   `PF_REJECTED` without touching anything when it fails, `PF_INFEASIBLE` or `PF_UNBOUNDED`
   when the check proves one of them.
2. **Record, then apply.** Write the record (`pf_tape_begin`, `pf_tape_push(idx, val)`,
   `pf_tape_end`) with everything the inverse will need — data as it is *before* the change,
   such as the column of a fixed variable. A row the primitive leaves unchanged, such as
   the row of a proof, is not copied: `pf_snapshot_row` gives the number of a snapshot of
   it, which every record that needs the row while it is unchanged shares (design §7),
   and the inverse reads it with `pf_record_line`. Then change the workspace
   only through the maintenance functions (design §6.5: `pf_ws_set_bounds`,
   `pf_ws_set_sides`, `pf_ws_shift_sides`, `pf_ws_add_cost`, `pf_ws_set_coef`,
   `pf_ws_combine_rows`, `pf_ws_remove_col`, `pf_ws_remove_row`), which change one line
   in one pass, keep A and A', activities and locks consistent and report every change
   to the subscribers. Document the record layout at the top of the file.
3. **Inverse.** `PfRecordOps` with the undo functions and the capabilities. Recovery
   replays records last to first on a point in the workspace's index space
   (`PfRecoverState`: `x`, `z` over columns, `y` over rows):
   - `primal`: restore the eliminated values of `x`;
   - `dual`: restore `y` (and the `z` entries later records need); the returned `z` is
     recomputed at the end from stationarity on the original problem, so a dual undo only
     has to get `y` right and keep `z` consistent for the records still to be undone;
   - `farkas`: the same without objective terms (`A'y + z = 0`);
   - `ray`: the recession direction (an eliminated column usually gets the value its
     defining relation gives with zero right-hand side).
   Declare a capability only if the undo is correct for it. Register the ops in
   `src/primitives/registry.c`.

Dual convention (`include/PreFOS/PreFOS.h`): `∇f(x) + A'y + z = 0`, `y_i ≤ 0` at the lower
side of row i and `≥ 0` at its upper side, the same for `z_j` and the bounds of column j.

## Numerics

All tolerance decisions use `core/numerics.h`: `pf_le`, `pf_eq`, `pf_improves_lower`,
`pf_combine` (cancellation to zero), `pf_proportional`. Never compare a computed value with
`== 0.0`; exact comparisons are for structural facts (an absent entry, a bound copied as
is).

## Tests

- A **round trip** per primitive and per case of it: build a tiny problem
  (`tests/support.h`), apply the primitive (directly, or through the rule), solve the reduced
  problem by hand, recover, and check the KKT conditions of the original with `test_kkt`.
  Do the same for Farkas certificates and rays where the primitive claims them.
- **Rejections**: every precondition that can fail, with the workspace unchanged
  (`pf_ws_check`, tape length).
- **Rules**: a problem where the rule must act and one where it must not; through the public
  interface where possible (`tests/test_presolve.c`).

## Conventions

C11; `.clang-format` in the repository root; every file starts with the copyright and SPDX
lines; internal names `pf_*`/`Pf*`; files below about 800 lines, functions below about 80;
comments say why. Build and test with warnings as errors and the sanitizers:

```sh
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug -DPREFOS_WARNINGS_AS_ERRORS=ON \
  -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build/debug && ctest --test-dir build/debug --output-on-failure
```
