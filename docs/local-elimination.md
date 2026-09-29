<!-- Copyright 2026 Hongpei Li -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# General local elimination

`PreFOS/LocalElimination.h` exposes an optional CPU stage before the ordinary
presolver. It recognizes algebraic conditions rather than named model families,
path layouts, variable names, or a fixed strategy. It is disabled by default.
The existing `PreFOSSettings` layout and default behavior are unchanged.

```c
#include <PreFOS/LocalElimination.h>

PreFOSPresolver *presolver = NULL;
PreFOSStatus status = prefos_create_presolver(&problem, NULL, &presolver);
if (status == PREFOS_STATUS_OK)
{
    PreFOSLocalEliminationSettings local =
        prefos_default_local_elimination_settings();
    status = prefos_set_local_elimination_settings(presolver, &local);
    if (status == PREFOS_STATUS_OK) status = prefos_run_presolve(presolver);
    /* Use the usual reduced-model, postsolve and verification APIs. */
}
prefos_free_presolver(presolver);
```

Configure the stage before the first presolve attempt. The setter copies the
settings; passing `NULL` disables the stage. Repeated presolve calls rebuild the
stage from the original model and replace all prior recovery records.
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

The adapter runs the ordinary presolver on the locally reduced model and composes
both recovery maps. It keeps ownership explicit: the child owns the final reduced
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

`ctest` includes `prefos_local_elimination_tests`, covering analytic KKT recovery,
R duplicates, unsorted input, projection rejection, certificates, rays, repeated
calls, and public configuration. The C++ smoke test includes the installed header.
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

CUDA 12.6.2 compilation passed in CPU build job `7840694`. At the time of this
report the GPU runtime suite is queued as job `7840741`; runtime correctness on
an allocated GPU is not yet claimed. Machine-readable reports and Slurm logs
are retained under `/projects/p53143/tqd3850/prefos-research/reports/` and `logs/`.
