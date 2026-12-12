<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

# PreFOS 2 test and benchmark harness (Python)

Differential tests and corpus benchmarks for PreFOS 2 against two reference presolvers,
PSLP and PreFOS v1. Every presolver runs the same pipeline

```
presolve -> solve the reduced model -> postsolve -> audit on the original model
         -> compare the recovered objective with a direct solve of the original
```

LPs are solved with HiGHS; models with a quadratic objective with Clarabel (default) or
HiGHS (`--qp-solver`). This is what milestones M1 and M2 ask for (docs/design.md §17: M1,
reduced LP sizes match PSLP's; M2, reduced nnz(A) + nnz(Q) on QP sets no larger than
PreFOS v1's; recovered solutions pass the audit). PreFOS 2 is picked up automatically once
its library exports the presolve API; until then its records say `unavailable`. PSLP takes
LPs only and is `unavailable` on QPs.

## Files

| File | Content |
|---|---|
| `prefos2.py` | ctypes binding of `include/PreFOS/PreFOS.h`: structures, enums, prototypes; `Problem` (Model -> `PreFOSProblem`, arrays kept alive), `read_problem` (back to numpy/scipy), `Presolver` (create, presolve, reduced, release, recover, free), `evaluate` |
| `prefos_v1.py` | ctypes binding of PreFOS v1 (the oracle), layouts copied from PreFOS-general/tests and its header |
| `oracles.py` | PSLP binding; oracles `none`, `pslp`, `pslp-relax`, `v1-ipm`, `v1-fo`, `prefos2-ipm`, `prefos2-fo`; `run_pipeline` |
| `models.py` | `Model` (the PreFOS 2 problem form; `size()` with nnz(Q) of the upper triangle), `read_model_list`, `read_optima`, MPS loading through HiGHS (also `.QPS` and `.qps.gz` names, through an `.mps` symlink; the fixed-format parser when an RHS or RANGES set is named like a row, which HiGHS' free-format parser misreads), seeded generators with a planted KKT point (LP, QP with `Q` or `R`/`D`, SOC/RSOC conic), `tiny_lp` |
| `solve.py` | HiGHS (LP, QP) and Clarabel (QP, cones) solves returning `x, y, z` in the PreFOS 2 convention; `solve_model` picks the solver |
| `audit.py` | numpy KKT measures, independent of the C library (definitions in its docstring) |
| `run_corpus.py` | corpus CLI: JSON lines per (model, presolver), Markdown summary, child process per model |
| `run_corpus.sbatch` | Slurm array job for corpus-wide runs |
| `build_pslp.sh` | builds upstream PSLP into `/scratch/tqd3850/prefos-v2/pslp/libPSLP.so` |
| `corpus_smoke.txt`, `corpus_regression.txt` | LP model lists (one path per line, `#` comments) |
| `corpus_qp_mm.txt`, `corpus_qp_qplib.txt`, `corpus_qp_large.txt` | QP lists: Maros-Meszaros (134), QPLIB up to about 2e6 nonzeros (17), four QPLIB models of 5e6 to 2e7 nonzeros |
| `optima_mm.txt` | official optima of the Maros-Meszaros models (`NAME VALUE`, for `--optima`; see "Known optima") |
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
1e-6 for QPs in both senses, in memory and from files), the audit itself, the oracles on
tiny and planted LPs including infeasible and unbounded ones, and the outcomes against known
optima (`read_optima`, `optima_mm.txt`). Tests needing a library skip when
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
runs first, it is the reference), `--solve-time-limit` (per solve), `--model-timeout`
(wall clock per child process), `--threads` (HiGHS and Clarabel, default 1),
`--qp-solver` (`clarabel`, the default, or `highs`; LPs always go to HiGHS),
`--clarabel-tolerance` (default 1e-12), `--objective-tolerance` and `--audit-tolerance`
(default 1e-6 each), `--shard-index/--shard-count`, `--models` for ad hoc paths,
`--compare BASE:OTHER` (repeatable; also with `--summarize`) for a per-model size table of
two presolvers, `--optima FILE` (repeatable) for known optima (see "Known optima").

### QPs

The QP lists are `corpus_qp_mm.txt` (Maros-Meszaros, 134 models, up to 6.5e5 nonzeros),
`corpus_qp_qplib.txt` (17 QPLIB models up to 1.3e6) and `corpus_qp_large.txt` (twod, QPLIB
8547 and 9008, bdry3: 5e6 to 2e7). PSLP does not take QPs, so leave it out; M2 compares
PreFOS 2 with v1:

```sh
$PY tests/python/run_corpus.py --list tests/python/corpus_qp_qplib.txt \
    --presolvers none,v1-ipm,v1-fo,prefos2-ipm,prefos2-fo \
    --compare v1-ipm:prefos2-ipm --compare v1-fo:prefos2-fo --out ... --summary ...
$PY tests/python/run_corpus.py --list tests/python/corpus_qp_mm.txt \
    --optima tests/python/optima_mm.txt ...        # the same, against the official optima
```

QPs are solved with Clarabel (`solve.solve_clarabel_qp`): tolerance 1e-12, retried without
equilibration and then at Clarabel's default 1e-8 while Clarabel reports neither Solved nor
an infeasibility certificate (`reduced_solve_detail` lists the attempts). HiGHS 1.15
(`--qp-solver highs`) solves QPs with its active-set method only: slow on large models,
loose duals, and no solve when the null space exceeds 4000 columns. Clarabel does not reach
the 1e-6 audit on every model either; see the baseline in
`/projects/p53143/tqd3850/prefos-v2-qp-baseline/` for which ones.

Each model runs in a child process; a hang or crash in a C library becomes a `timeout` or
`crash` record (with the stderr tail) and the remaining presolvers continue in a new child.

### Records

One JSON object per line and (model, presolver). Main fields:

| Field | Meaning |
|---|---|
| `outcome` | `pass`, `fail` (ran, but the objective or audit is off), `inaccurate` (the same, but the reduced point already fails the audit on the reduced model, or, for the direct solve, misses the known optimum), `error`, `unsolved` (no reference to compare with, see below), `unavailable`, `timeout`, `crash` |
| `error` | why it is not a pass |
| `rows`, `cols`, `nnz`, `nnz_q`, `nnz_total` | original size: nnz(A), nnz(Q) of the upper triangle, their sum |
| `reference_status`, `reference_objective` | direct solve |
| `official_objective` | the known optimum from `--optima`, in the stored (minimization) sense; null without one |
| `reference_official_rel_diff` | the direct solve's deviation from it, as `objective_rel_diff` measures (only with a known optimum) |
| `presolve_status` | `reduced`, `unchanged`, `infeasible`, `unbounded_or_infeasible` |
| `presolve_seconds` | wall time of create + presolve (`presolve_internal_seconds`: the library's own timer, PSLP and v1) |
| `reduced_rows`, `reduced_cols`, `reduced_nnz`, `reduced_nnz_q`, `reduced_nnz_total` | reduced size |
| `reduced_solve_status`, `reduced_solve_seconds`, `reduced_objective` | solve of the reduced model (for `none`: the direct solve) |
| `reduced_solver`, `reduced_solve_detail` | `highs` or `clarabel`, and the solver's own status (Clarabel: every attempt) |
| `postsolve_seconds` | |
| `recovered_objective`, `objective_rel_diff` | original objective at the recovered x; `abs(diff) / max(1, abs(basis))` |
| `objective_basis` | what `objective_rel_diff` and `reduced_objective_rel_diff` compare with: `official` (the known optimum), `reference` (the direct solve), or null (neither) |
| `audit_*` | audit of the recovered point on the original model; `audit_max_measure` is the largest relative measure |
| `reduced_audit_max_measure` | the same measure for the reduced point on the reduced model |

### Known optima

A direct solve can pass the audit and still miss the optimum: on UBH1 Clarabel ends
AlmostSolved at 1.1166281, audit 5e-8, while the official optimum is 1.1160008, which the
presolved models reach with audits near 1e-10. `--optima optima_mm.txt` gives the harness the
official Maros-Meszaros values (the OPT column of the set's 00README.QP, BPMPD's, 8
significant digits); the file says where they come from and why HUES-MOD and HUESTIS, whose
listed values are 6.5e-6 above their exact optima, are left out. Where a model has one:

- the recovered objective (and the reduced one) is compared with it, `objective_basis` says
  so, and the direct solve's objective stays in `reference_objective` with its deviation in
  `reference_official_rel_diff`;
- the model counts as settled, so a presolver's record can pass, or fail, when the direct
  solve did not settle it, and a claim of infeasibility fails;
- a direct solve that misses it, audit passed or not, is `inaccurate`: the solver's miss.
  The summary lists these models. With the file: UBH1 (5.6e-4), and LISWET1, 7 to 12 and
  YAO, whose direct and reduced solves also fail the audit, so that their presolver records
  stay `inaccurate`.

Values are in the source's own sense; a maximization's is negated with the stored objective.

A presolver that proves infeasibility or unboundedness passes when the direct solve agrees.
A direct solve that ends neither optimal nor with a proof of infeasibility or unboundedness
(an error, an iteration or time limit) leaves the model *unsolved*: its `none` record says
`unsolved`, and so does every presolver record that cannot be judged without it. A
recovered point that fails the audit is still a `fail`; one that passes it is `unsolved`
(the objective cannot be compared). Two failed solves never make a pass. A failure whose
reduced point already fails the audit on the reduced model is `inaccurate`: the solver
missed the tolerance before recovery began, and recovery promises nothing for such a
point. Only a `fail` points at the presolver.

The summary has one row per model (sizes as `rows x cols (nnz(A)+nnz(Q))`, time, objective
agreement, audit, outcome per presolver) and one aggregate row per presolver; size ratios
are of nnz(A) + nnz(Q). `--compare v1-ipm:prefos2-ipm` adds rows, cols, nnz(A), nnz(Q), total,
outcome and presolve time of both per model, and lists the models where the second is
larger in total.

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
