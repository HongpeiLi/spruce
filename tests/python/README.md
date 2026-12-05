<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

# PreFOS 2 test and benchmark harness (Python)

Differential tests and corpus benchmarks for PreFOS 2 against two reference presolvers,
PSLP and PreFOS v1. Every presolver runs the same pipeline

```
presolve -> solve the reduced LP with HiGHS -> postsolve -> audit on the original model
         -> compare the recovered objective with a direct HiGHS solve
```

which is what milestone M1 asks for (docs/design.md §17: reduced sizes match PSLP's and
recovered solutions pass the audit). PreFOS 2 is picked up automatically once its library
exports the presolve API; until then its records say `unavailable`.

## Files

| File | Content |
|---|---|
| `prefos2.py` | ctypes binding of `include/PreFOS/PreFOS.h`: structures, enums, prototypes; `Problem` (Model -> `PreFOSProblem`, arrays kept alive), `read_problem` (back to numpy/scipy), `Presolver` (create, presolve, reduced, release, recover, free), `evaluate` |
| `prefos_v1.py` | ctypes binding of PreFOS v1 (the oracle), layouts copied from PreFOS-general/tests and its header |
| `oracles.py` | PSLP binding; oracles `none`, `pslp`, `pslp-relax`, `v1-ipm`, `v1-fo`, `prefos2-ipm`, `prefos2-fo`; `run_pipeline` |
| `models.py` | `Model` (the PreFOS 2 problem form), MPS loading through HiGHS, seeded generators with a planted KKT point (LP, QP with `Q` or `R`/`D`, SOC/RSOC conic), `tiny_lp` |
| `solve.py` | HiGHS (LP, QP) and Clarabel (QP, cones) solves returning `x, y, z` in the PreFOS 2 convention |
| `audit.py` | numpy KKT measures, independent of the C library (definitions in its docstring) |
| `run_corpus.py` | corpus CLI: JSON lines per (model, presolver), Markdown summary, child process per model |
| `run_corpus.sbatch` | Slurm array job for corpus-wide runs |
| `build_pslp.sh` | builds upstream PSLP into `/scratch/tqd3850/prefos-v2/pslp/libPSLP.so` |
| `corpus_smoke.txt`, `corpus_regression.txt` | model lists (one path per line, `#` comments) |
| `header_probe.py` | header parser and `sizeof`/`offsetof` probe used by the layout tests |
| `test_*.py` | unit tests (`unittest`) |

## Setup

```sh
PY=/projects/p53143/tqd3850/prefos-research/env/bin/python   # numpy, scipy, highspy, clarabel
bash tests/python/build_pslp.sh                               # once: PSLP shared library
```

Libraries and how to point elsewhere:

| Library | Default | Override |
|---|---|---|
| PreFOS 2 | `/scratch/tqd3850/prefos-v2/release/libPreFOS.so` | `PREFOS2_LIB`, `--prefos2-lib` |
| PSLP | `/scratch/tqd3850/prefos-v2/pslp/libPSLP.so` | `PSLP_LIB`, `--pslp-lib` |
| PreFOS v1 | `/scratch/tqd3850/chainsdp-release/prefos-sos-cpu/libPreFOS.so` | `PREFOS_V1_LIB`, `--v1-lib` |

`prefos2.Library()` never fails: `available` says whether the presolve path is exported,
`complete` whether every header function is, and `reason()` lists what is missing.

## Unit tests

```sh
cd tests/python && $PY -m unittest discover -p "test_*.py" -v
```

About three seconds. They check the binding layout against the header (field names, enum
values and prototypes from the header text; sizes and offsets through a compiled probe when a
C compiler is found), the `Problem`/`read_problem` round trip, model loading (a hand-written
maximization MPS with RANGES and bound types, MPS round trips in both senses), the generators
(planted points audit to exactly zero), the HiGHS sign mapping (audit below 1e-9 for LPs and
1e-6 for QPs in both senses, in memory and from files), the audit itself, and the oracles on
tiny and planted LPs including infeasible and unbounded ones. Tests needing a library skip when
it is absent; `EvaluateAgainstAudit` activates when `prefos_evaluate` appears.

## Corpus runs

Interactive runs are for the smoke list only (10 models, about a minute):

```sh
$PY tests/python/run_corpus.py --list tests/python/corpus_smoke.txt \
    --out /scratch/$USER/prefos-v2/runs/smoke.jsonl --summary /scratch/$USER/prefos-v2/runs/smoke.md
```

Everything larger goes through Slurm:

```sh
mkdir -p /scratch/$USER/prefos-v2/runs/slurm
sbatch tests/python/run_corpus.sbatch                      # corpus_regression.txt, 8 shards
$PY tests/python/run_corpus.py --summarize /scratch/$USER/prefos-v2/runs/corpus_regression-<job>/shard-*.jsonl
```

Options: `--presolvers` (default `none,pslp,v1-ipm,v1-fo,prefos2-ipm,prefos2-fo`; `none` always
runs first, it is the reference), `--solve-time-limit` (HiGHS, per solve), `--model-timeout`
(wall clock per child process), `--threads` (HiGHS, default 1), `--objective-tolerance` and
`--audit-tolerance` (default 1e-6 each), `--shard-index/--shard-count`, `--models` for ad hoc
paths.

Each model runs in a child process; a hang or crash in a C library becomes a `timeout` or
`crash` record (with the stderr tail) and the remaining presolvers continue in a new child.

### Records

One JSON object per line and (model, presolver). Main fields:

| Field | Meaning |
|---|---|
| `outcome` | `pass`, `fail` (ran, but the objective or audit is off), `error`, `unavailable`, `timeout`, `crash` |
| `error` | why it is not a pass |
| `rows`, `cols`, `nnz` | original size |
| `reference_status`, `reference_objective` | direct HiGHS solve |
| `presolve_status` | `reduced`, `unchanged`, `infeasible`, `unbounded_or_infeasible` |
| `presolve_seconds` | wall time of create + presolve (`presolve_internal_seconds`: the library's own timer, PSLP and v1) |
| `reduced_rows`, `reduced_cols`, `reduced_nnz` | reduced size |
| `reduced_solve_status`, `reduced_solve_seconds`, `reduced_objective` | HiGHS on the reduced model |
| `postsolve_seconds` | |
| `recovered_objective`, `objective_rel_diff` | original objective at the recovered x; `abs(diff) / max(1, abs(reference))` |
| `audit_*` | audit of the recovered point on the original model; `audit_max_measure` is the largest relative measure |

A presolver that proves infeasibility or unboundedness passes when the direct solve agrees.
The summary has one row per model (sizes, time, objective agreement, audit, outcome per
presolver) and one aggregate row per presolver.

## Conventions

PreFOS 2, for the minimization each `Model` stores:
`grad f(x) + A'y + z = 0`, `y_i <= 0` at a lower side and `>= 0` at an upper side, and the same
for `z` at the bounds. A maximization source is stored negated (`objective_sign = -1`).

HiGHS reports `col_dual = grad f_native(x) - A' row_dual`, with `row_dual >= 0` at a lower side
and `col_dual >= 0` at a lower bound when minimizing, and the opposite signs when maximizing.
So `y = -row_dual`, `z = -col_dual` for minimization, and `y = row_dual`, `z = col_dual` for a
maximization of `-f`. `solve.highs_duals_to_prefos` implements this; `test_solve_signs.py`
checks it numerically.

PSLP's `postsolve(x, y, z)` takes and returns `z = c - A'y`, `z >= 0` at a lower bound,
`y >= 0` at a row's lhs: HiGHS' minimization convention, the negative of ours. The PSLP oracle
negates `y` and `z` on the way in and on the way out. `new_presolver` takes no objective
offset, so the reduced model's offset is `c0 + obj_offset`.

PreFOS v1 shares our convention. `v1-ipm` sets `propagated_bound_policy = 1`; `v1-fo` uses the
library defaults.

The audit measures (relative primal residual, dual residual, dual-cone residual,
complementarity, objective gap) are defined in `audit.py`'s docstring; the objective gap is the
header's `|primal - dual| / (1 + |primal| + |dual|)` with the dual objective
`c0 - 1/2 x'Hx - sum s(y_i) - sum s(z_j)`, `s(t) = t u` for `t > 0` and `t l` for `t < 0`.
