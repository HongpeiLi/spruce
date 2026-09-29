<!-- Copyright 2026 Hongpei Li -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# General local elimination

General local elimination runs automatically before the ordinary presolver,
including when the caller supplies `PreFOSSettings` or uses strict settings.
It recognizes algebraic conditions rather than named model families, path
layouts, variable names, or a fixed strategy. Existing `create -> run` callers
receive this behavior without an extra API call. The `PreFOSSettings` layout
remains unchanged.

```c
#include <PreFOS/PreFOS.h>

PreFOSPresolver *presolver = NULL;
PreFOSStatus status = prefos_create_presolver(&problem, NULL, &presolver);
if (status == PREFOS_STATUS_OK)
{
    status = prefos_run_presolve(presolver);
    /* Use the usual reduced-model, postsolve and verification APIs. */
}
prefos_free_presolver(presolver);
```

`PreFOS/LocalElimination.h` is needed only to customize, disable, or inspect the
stage. To disable it, call
`prefos_set_local_elimination_settings(presolver, NULL)` before the first run.
To tune it, obtain `prefos_default_local_elimination_settings()`, edit the budget
fields, and pass the struct to the setter. The setter copies the settings.
Repeated presolve calls start from the original model and replace prior recovery
state. The existing settings for individual native passes still control those
passes; they do not disable the preceding local stage.

A budgeted preflight screens source equalities and objective/cone participation
before allocating the mutable sparse workspace or expanding Q. It uses at most
one byte per variable and can stop before allocating that array when no source
equality or zero-cost box variable exists. This is a conservative filter, not a
full symbolic elimination test. If screening or the full checks accept no
transformation, the original presolver runs directly on its existing input copy.
A composed child is created only after a successful local reduction, and runs
the native passes directly so the automatic stage is never recursively applied.

`prefos_get_local_elimination_stats()` reports its work, accepted transformations,
budget/numerical rejections, generated rows, stored coefficients, and elapsed time.
The ordinary total presolve timer includes this stage and its adapter overhead.
Other ordinary pass counters describe the downstream native passes; local
eliminations have their own counters.

## Transformations

**Affine equality elimination.** A finite equality with a suitable box-variable
pivot gives `x_p = a + s*x`. The variable may have finite bounds, occur in several
linear rows, and participate in `Q`, `R`, or an affine cone image `G*x+h`.
The transformation applies the same substitution to every affected expression:

- `A` rows and their bounds;
- the symmetric quadratic matrix, linear objective, and objective constant;
- factor rows in `R`, with factor offsets retained until final emission;
- affine cone rows and offsets;
- the eliminated variable's finite bounds, emitted as one ranged linear row.

Direct cone coordinates are retained in this version; they may appear on the
right side of a substitution. The factored objective remains factored: offsets
are folded into the final linear objective and constant without forming `R' D R`.
All supported input Q storage conventions and unsorted sparse rows are accepted.
Legal duplicate entries in R are combined before local arithmetic.

Repeated scalar pivots provide sparse equality elimination without restricting
source equalities to singletons or doubletons. Candidate ordering favors lower
estimated sparse update cost, breaking ties by pivot magnitude. The relative
pivot and substitution-growth checks guard against excessive coefficient growth.
Defaults require a pivot at least 1% of the largest source-row coefficient and
an L1 substitution coefficient sum at most 64. These are numerical safeguards,
not a guarantee on the reduced problem's condition number.

**Auxiliary-variable projection.** A box variable with exactly zero linear
objective and no nonzero Q, R, or G participation can be projected out of A.
Every finite lower/upper row side and every finite variable-bound side participates.
For each positive/negative pivot pair the implementation forms a nonnegative
combination cancelling that variable (Fourier–Motzkin elimination).
Candidates with fewer estimated output pairs are tried first, and costs are
refreshed between rounds. All pairs are emitted together. One-sided variables can be removed without
adding a row; their primal value is recovered from an interval.

Projection can expose path-flow reductions, as well as unrelated sparse linear
blocks. It also works on eligible linear auxiliaries of a lifted conic model.
This version does not accept a separate QCQP constraint matrix or automatically
unlift arbitrary quadratic constraints. Dense projections can grow exponentially;
the budget is essential, and complete projection is not promised.

## Budgets and numerical behavior

Limits cover the number of eliminations, source-row width, candidate degree,
candidate sparse footprint, generated projection rows, positive row growth,
cumulative positive nonzero growth, estimated sparse work, and recovery-log
coefficients. The defaults allow at most 10,000 eliminations, 32 generated rows per
projection, and no positive row-count growth per projection. Work is an estimate
of sparse operations, not an exact instruction or allocation count.

A candidate is prepared independently and committed only after all resource and
numeric checks pass and all commit-time allocations have succeeded. A rejected
candidate leaves the current mathematical model unchanged. If the budget ends
partway through a block, the remaining variables and constraints are retained.
No inequality pair or finite bound is silently omitted. A zero elimination/work
budget skips workspace construction; disabling the stage avoids its adapter too.
The initial sparse workspace and final model copies have cost proportional to
the input size and are not covered by the local fill/log budgets.

Arithmetic uses double storage with long-double intermediates, rejects nonfinite
values and underflow to zero, and drops only exact stored zeros. This is floating
point presolve, not a rational equivalence proof. A final factor-offset overflow
causes fallback to the original model. Always assess the original-model residuals
with the existing postsolve verification APIs.

## Recovery and native-pass composition

Each accepted step stores its inverse and the information required for dual
recovery. Reverse replay restores primal variables, equality multipliers, bound
normals, and projected row multipliers. Infeasibility certificates use the same
linear dual map without objective terms. Unbounded rays use homogeneous
substitution and homogeneous projection intervals.

When at least one local transformation succeeds, the adapter runs the ordinary
presolver on that reduced model and composes both recovery maps. It keeps ownership explicit: the child owns the final reduced
model, and the parent exposes a borrowed view. Temporary sparse workspaces and
the intermediate input copy are released before solving; only the recovery log
and coordinate maps remain in the local stage.

Existing extended facial-reduction proofs contain original row/coordinate IDs.
If the downstream pass produces a face requiring these unmapped IDs, the adapter
reruns the ordinary presolver on the original model. The fallback counter records
this and accepted elimination counters are reset. Work, generated-row and log
counters still describe the attempted local pass. This preserves the existing
standard/extended recovery contract; it can erase the speed benefit for such
models.

The new stage currently runs on the CPU in both CPU and CUDA builds. CUDA passes
receive its smaller output through the existing backend. It introduces no new
GPU kernels, and no universal end-to-end speedup is implied.

## Code boundaries and validation

The implementation is contained in `src/prefos/local/`:

| Module | Responsibility |
| --- | --- |
| `PREFOS_LocalSparse.c` | Sorted sparse vectors, incidence, transactions |
| `PREFOS_LocalAffine.c` | Equality substitution and objective transforms |
| `PREFOS_LocalProjection.c` | Complete inequality pairing |
| `PREFOS_LocalStage.c` | Discovery, budgets, model emission |
| `PREFOS_LocalRecovery.c` | Reverse primal/dual/certificate/ray replay |
| `PREFOS_LocalPipeline.c` | Public configuration and native-pass adapter |

`ctest` includes `prefos_local_elimination_tests`, exercising the default entry
point and covering analytic KKT recovery,
R duplicates, unsorted input, projection rejection, certificates, rays, repeated
calls, and public configuration. The C++ smoke test includes the installed header. Native pass-isolation tests
explicitly disable this stage because they assert particular rows and per-pass
counters. Default end-to-end behavior is covered separately by the analytic and
solver-backed suites. Certificate/ray stress tests can also opt out to retain a
nontrivial reduced model instead of proving their simple instances infeasible or
unbounded during presolve.
The optional solver-backed suite runs with NumPy, SciPy, and Clarabel:

```bash
python tests/differential_local_elimination.py \
  --library build/libPreFOS.so --seeds 60 --output local-results.json
```

It exercises coupled Q/R objectives and affine cones, finite bounds, general
ranged-row projections, permuted/scaled path structures, budget stops, and the
existing conic/certificate/ray recovery suites with local elimination enabled.
Use `--gpu` with a CUDA build and an allocated GPU to exercise downstream GPU
passes. On Quest, run builds, tests, and benchmarks through Slurm.

## Measured validation (Quest, 2026-09-29)

CPU Release job `7840623` passed all five C/C++ test targets, the installed CMake
consumer, the license audit, the original three differential suites (100 seeds
each), and the new suite. The latter contains 185 optimization/budget cases plus
300 recovery compatibility cases, including 36 facial fallbacks. Its maximum
objective relative error was `1.78e-9`; maximum original stationarity residual was
`1.54e-9`. One of 60 general dense projection cases retained all variables because
its pivots failed the numerical guard; all 60 affine and 60 path cases reduced.
ASan/UBSan job `7840624` passed the same new suite and the C/C++ tests. Additional
zero-dimensional, one-sided, and repeated-infeasibility C regressions passed in
both Release and sanitizer builds in job `7840977`.

`benchmark_local_elimination.py` compares the same library with the stage disabled,
with its defaults, and with an intentionally restrictive 256-elimination cap.
The table shows five-run medians on `qnode0165`, with one solver thread, GCC 12.4,
Python 3.10.14, NumPy 2.2.6, SciPy 1.15.3, and OSQP 1.1.3. The generated QPs have
sparse coupling equalities and quadratic costs on both retained and eliminated
variables. Total time includes construction, presolve, reduced-model extraction,
OSQP setup/solve, and primal recovery; verification is outside the timer.

| Input variables | Setting | Output variables | Presolve ms | Solver setup/solve ms | Total ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,000 | disabled | 2,000 | 2.37 | 13.39 | 18.41 |
| 2,000 | defaults | 1,000 | 4.50 | 7.11 | 13.94 |
| 2,000 | cap 256 | 1,744 | 3.94 | 12.28 | 18.70 |
| 10,000 | disabled | 10,000 | 13.10 | 54.33 | 70.07 |
| 10,000 | defaults | 5,000 | 23.65 | 19.88 | 47.07 |
| 10,000 | cap 256 | 9,744 | 20.28 | 52.30 | 76.61 |

These are synthetic CPU measurements, not a production corpus or GPU speedup
claim. The restrictive cap demonstrates that too little elimination may not
amortize workspace construction. The default is therefore 10,000 eliminations,
with separate work, fill, row-growth and numerical limits still enforced.

CUDA 12.6.2 compilation of the initial version passed in CPU build job `7840694`.
The initial GPU runtime job `7840741` was superseded by the default-enabled
validation run; runtime correctness on an allocated GPU is not yet claimed. Machine-readable reports and Slurm logs
are retained under `/projects/p53143/tqd3850/prefos-research/reports/` and `logs/`.

### Default-enabled validation

The default-enabled implementation passed Release job `7863322`: all five C/C++
targets, the installed consumer, the 185 optimization/budget cases, 300 recovery
compatibility cases, the original differential scripts, and the license audit.
The affine/path cases now deliberately omit the configuration setter. ASan/UBSan
job `7863368` passed the C/C++ targets and the new differential suite. Job
`7863667` additionally checked repeated default-native recovery and explicit
opt-out on models screened by their linear cost, Q, or R in both builds.

On the same two equality-coupled synthetic QPs, five-run median total times in
job `7863322` were 12.59 vs 9.61 ms (2,000 variables, disabled vs automatic) and
49.13 vs 32.66 ms (10,000 variables). The separate screening experiment used
10,000-variable inequality QPs with no eligible pivot. Screening itself took
0.063 ms with nonzero linear costs and 0.109 ms when diagonal Q ruled out
zero-cost auxiliaries; no mutable sparse workspace or child presolver was built.
Total times in that experiment were 81.70 vs 82.23 ms and 38.14 vs 38.98 ms.
These small timing differences are observations on synthetic models, not a
universal overhead bound.

CUDA compilation passed in job `7863369`. GPU runtime job `7863387` supersedes
the initial pending job and is still queued as of this update.
