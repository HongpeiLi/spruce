<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

# Spruce test and benchmark harness (Python)

Differential tests and corpus runs of Spruce, with two other presolvers, PSLP and PreFOS v1,
as optional oracles. Every presolver runs the same pipeline

```
presolve -> solve the reduced model -> postsolve -> audit on the original model
         -> compare the recovered objective with a direct solve of the original
```

LPs are solved with HiGHS; conic models with Clarabel; models with a quadratic objective
with Clarabel (default) or HiGHS (`--qp-solver`). A presolver whose library is not found
records `unavailable`; PSLP takes LPs only and is `unavailable` on other models. None of
this runs under ctest: the C tests in `tests/` are the library's own tests.

## Files

| File | Content |
|---|---|
| `spruce.py` | ctypes binding of `include/spruce/spruce.h`: structures, enums, prototypes; `Problem` (Model -> `SpruceProblem`, arrays kept alive), `read_problem` (back to numpy/scipy), `Presolver` (create, presolve, reduced, release, recover in every kind, faces, affine row map, free), `evaluate` (with faces: `spruce_evaluate_faces`) |
| `prefos_v1.py` | ctypes binding of PreFOS v1 (an oracle), layouts from its header; direct and affine cones both ways, full (and extended) conic recovery |
| `oracles.py` | PSLP binding; oracles `none`, `pslp`, `pslp-relax`, `v1-ipm`, `v1-fo`, `spruce-ipm`, `spruce-fo`; `run_pipeline` |
| `models.py` | `Model` (the Spruce problem form; `size()` with nnz(Q) of the upper triangle, nnz(G) and, for conic models, `cone_sizes()`), `read_model_list`, `read_optima`, `load_model` (picks the reader by name), CBF, SDPA and ChainSDP SOS readers (see "Conic models"), MPS loading through HiGHS (also `.QPS` and `.qps.gz` names, through an `.mps` symlink; the fixed-format parser when an RHS or RANGES set is named like a row, which HiGHS' free-format parser misreads), seeded generators with a planted KKT point (LP, QP with `Q` or `R`/`D`, SOC/RSOC conic), `tiny_lp` |
| `solve.py` | HiGHS (LP, QP) and Clarabel (QP; SOC, RSOC, PSD, EXP, POW, nonnegative cones, direct and affine) solves returning `x, y, z, affine_z` in the Spruce convention; `solve_model` picks the solver; `psd_load` |
| `audit.py` | numpy KKT measures, independent of the C library (definitions in its docstring); EXP and POW projections (ports of src/verify/cones.c) and dual-cone distances by Moreau; `chainsdp_audit`, ChainSDP's canonical measures |
| `run_corpus.py` | corpus CLI: JSON lines per (model, presolver), Markdown summary, child process per model |
| `chainsdp_bridge.py` | a reduced Model as ChainSDP's input NPZ (`write_npz`, GIPM apps/prefos_presolve.c's mapping) and ChainSDP's solution back to the reduced point (`read_solution`); `write_original_point` for GIPM's original_audit.py (see "ChainSDP end to end") |
| `chainsdp_e2e.py` | ChainSDP on an SOS model without presolve, through its v1 route, through Spruce and the bridge, and through v1 and the bridge; audited by original_audit.py; `--summarize` |
| `corpus_smoke.txt`, `corpus_regression.txt` | LP model lists (one path per line, `#` comments) |
| `corpus_qp_mm.txt`, `corpus_qp_qplib.txt`, `corpus_qp_large.txt` | QP lists: Maros-Meszaros (134), QPLIB up to about 2e6 nonzeros (17), four QPLIB models of 5e6 to 2e7 nonzeros |
| `corpus_conic_sos.txt`, `corpus_conic_sdplib.txt`, `corpus_conic_sdplib_lmi.txt`, `corpus_conic_cblib.txt` | conic lists: ChainSDP's PushT SOS models (7), SDPLIB (92) in the primal and in the LMI form, a continuous CBLIB subset (see "Conic models") |
| `optima_mm.txt`, `optima_sdplib.txt` | official optima of the Maros-Meszaros and SDPLIB models (`NAME VALUE`, for `--optima`; see "Known optima") |
| `header_probe.py` | header parser and `sizeof`/`offsetof` probe used by the layout tests |
| `test_*.py` | unit tests (`unittest`; `test_conic.py`: readers, conic solves, sizes, the conic pipeline) |

## Setup

Python 3 with numpy, scipy, highspy and clarabel. The libraries:

| Library | Default | Override |
|---|---|---|
| Spruce | the shared library in the repository's `build/` | `SPRUCE_LIB`, `--spruce-lib` |
| PSLP | none | `PSLP_LIB`, `--pslp-lib` |
| PreFOS v1 | `prefos_v1.DEFAULT_LIBRARY` | `PREFOS_V1_LIB`, `--v1-lib` |
| PreFOS v1 headers (layout tests) | `prefos_v1.HEADER_DIR` | `PREFOS_V1_INCLUDE` |

Build Spruce as a shared library (`-DBUILD_SHARED_LIBS=ON`), and PSLP the same way from its
source, to use them. The corpus lists name models by absolute paths. On another machine,
copy the files under one root with their absolute paths (`$ROOT/a/b/model.mps.gz` for
`/a/b/model.mps.gz`) and set `SPRUCE_DATA_ROOT=$ROOT`: a listed path that does not exist is
read from its copy under the root when the copy exists (`models.data_path`).

`spruce.Library()` never fails: `available` says whether the presolve path is exported,
`complete` whether every header function is, and `reason()` lists what is missing.

## Unit tests

```sh
cd tests/python && python -m unittest discover -p "test_*.py" -v
```

They check the binding layout against the header (field names, enum values and prototypes
from the header text; sizes and offsets through a compiled probe when a C compiler is
found), the `Problem`/`read_problem` round trip, model loading (a hand-written
maximization MPS with RANGES and bound types, MPS round trips in both senses), the
generators (planted points audit to exactly zero), the HiGHS sign mapping (audit below
1e-9 for LPs and 1e-6 for QPs in both senses, in memory and from files), the audit itself,
the oracles on tiny and planted LPs including infeasible and unbounded ones, and the
outcomes against known optima (`read_optima`, `optima_mm.txt`). Tests needing a library or
a data file skip when it is absent.

## Corpus runs

```sh
python tests/python/run_corpus.py --list tests/python/corpus_smoke.txt \
    --out smoke.jsonl --summary smoke.md
```

The smoke list (10 models) takes about a minute. Run larger lists in shards
(`--shard-index/--shard-count`, one process per shard) and merge them with
`run_corpus.py --summarize shard-*.jsonl`.

Options: `--presolvers` (default `none,pslp,v1-ipm,v1-fo,spruce-ipm,spruce-fo`; `none` always
runs first, it is the reference), `--solve-time-limit` (per solve), `--model-timeout`
(wall clock per child process), `--threads` (HiGHS and Clarabel, default 1),
`--qp-solver` (`clarabel`, the default, or `highs`; LPs always go to HiGHS),
`--clarabel-tolerance` (default 1e-12), `--objective-tolerance` and `--audit-tolerance`
(default 1e-6 each), `--shard-index/--shard-count`, `--models` for ad hoc paths,
`--compare BASE:OTHER` (repeatable; also with `--summarize`) for a per-model size table of
two presolvers, `--optima FILE` (repeatable) for known optima (see "Known optima"),
`--no-solve` (presolve only: sizes and times, outcome `sized`), `--max-psd-load` (no solve
of a model whose PSD cones give Clarabel dense blocks of more entries than this, see
"Conic models"; outcome `sized`). Each record names its `corpus`, the stem of its `--list`
file; summaries of records from several corpora aggregate per corpus and presolver.

Each model runs in a child process; a hang or crash in a C library becomes a `timeout` or
`crash` record (with the stderr tail) and the remaining presolvers continue in a new child.

### QPs

The QP lists are `corpus_qp_mm.txt` (Maros-Meszaros), `corpus_qp_qplib.txt` (QPLIB up to
about 2e6 nonzeros) and `corpus_qp_large.txt` (5e6 to 2e7 nonzeros, best run with
`--no-solve`). Leave PSLP out:

```sh
python tests/python/run_corpus.py --list tests/python/corpus_qp_mm.txt \
    --presolvers none,spruce-ipm,spruce-fo --optima tests/python/optima_mm.txt \
    --out ... --summary ...
```

QPs are solved with Clarabel (`solve.solve_clarabel_qp`): tolerance 1e-12, retried without
equilibration and then at Clarabel's default 1e-8 while Clarabel reports neither Solved nor
an infeasibility certificate (`reduced_solve_detail` lists the attempts). HiGHS
(`--qp-solver highs`) solves QPs with its active-set method only: slow on large models and
with loose duals.

### Conic models

`models.load_model` reads a file by its name:

| Reader | Files | Form |
|---|---|---|
| `read_cbf` | `.cbf`, `.cbf.gz` (CBF 1 to 3) | variable cones are direct cones, constraint cones affine cones `Gx + h in K` |
| `read_sdpa` | `.dat-s` | `max <F0, X> s.t. <Fi, X> = ci, X psd` (SDPA's dual: the problem SDPLIB's values and ChainSDP's parser refer to), one direct cone per block |
| `read_sdpa(form='lmi')` | `.lmi.dat-s` (a symlink to the `.dat-s`) | `min c'x s.t. sum_i x_i Fi - F0 psd` (SDPA's primal), one affine cone per block; named `NAME.lmi` |
| `read_sos_npz` | `.npz` | ChainSDP's SOS models as its PreFOS route reads them: free columns, then each block's svec |

CBF: F, L+, L-, L= variables become bounds, Q, QR, EXP and three-dimensional POW (two
parameters) direct cones, PSD variables PSD cones; constraints L+, L-, L= become rows,
Q, QR, EXP, POW and PSDCON affine cones, F rows are dropped. EXP is reversed (CBF's
`(t, s, r)`, `t >= s exp(r/s)`, is Spruce's `(x, y, z) = (r, s, t)`). EXP* and POW*
become affine cones of the primal type through the map that takes the dual cone into the
cone (`models.dual_cone_map`). Q of dimension 1 and QR of dimension 2 become bounds or
rows. Skipped (`Unsupported`, recorded as `skipped` with the reason): integer variables,
generalized power cones (dimension other than 3 or other than two parameters), hotstart
`CHANGE` blocks, unknown domains. PSD coefficients (FCOORD, OBJFCOORD, HCOORD, DCOORD and
SDPA and SOS entries) are given once for `(i, j)` and `(j, i)`: an off-diagonal one is
`sqrt(2)` times the entry in svec coordinates. Blocks of order 1 and SDPA's diagonal
blocks are nonnegative cones.

Sizes. The ranking measure is `nnz(A) + nnz(Q upper) + nnz(G)` (`nnz_total`); conic
records add `nnz_g` and the cone sizes faces and PSD splitting shrink:
`cone_dim` (direct cones other than the nonnegative orthant; PSD of order 1 counts as
nonnegative), `affine_dim` (rows of G), `psd_order_sum` and `psd_order_sq_sum` (PSD cones
of order 2 or more, direct and affine). The summary adds a table of these totals per
corpus and presolver, and `--compare` shows nnz(G) and cone sizes per model.

Certificates. On an infeasible or unbounded model Clarabel's certificate (a Farkas
certificate `y, z, affine_z` in the Spruce convention, or a ray) is kept in the solution,
recovered through the presolver and audited on the original model: the residuals within the
audit tolerance and the support value or slope negative beyond them
(`audit.certificate_passes`; weakly infeasible models such as CBLIB's Liu-Pataki SDPs have
values of 1e-7 to 1e-9 of the certificate's length). A recovered certificate that fails is a `fail`,
or `inaccurate` when the reduced one already fails on the reduced model.
`models.planted_conic_certificate(seed, kind, cone)` appends to `planted_conic` a block that
is infeasible or unbounded through an SOC, RSOC, PSD, EXP or POW affine cone or a direct
SOC, past a fixed column and a substitution that the presolve makes.

Solves and audits. Clarabel takes every cone type in the Spruce conventions
(`solve.clarabel_cone`); `affine_z` runs through solve, recovery and audit. Clarabel factors
one dense block per PSD cone, of the cone's svec dimension squared (`solve.psd_load`):
order 100 gives 2.6e7 entries, order 500 1.6e10. `--max-psd-load` leaves such models
unsolved (`sized`), so that only sizes are recorded. EXP and POW are not self-dual: the
audit measures `-z` and `-affine_z` against the dual cones by Moreau's decomposition. A
model in ChainSDP's form (equality rows, free columns, direct PSD and nonnegative cones:
SDPA and SOS models) also gets `chainsdp_audit` of the recovered `(x, y)`, the canonical
measures of GIPM `tools/original_audit.py` with `S` derived from `y` as ChainSDP writes it,
in the `chainsdp_*` fields (`chainsdp_max` the largest); the summary counts those below
the audit tolerance.

```sh
python tests/python/run_corpus.py --list tests/python/corpus_conic_sdplib.txt \
    --presolvers none,spruce-ipm,spruce-fo --clarabel-tolerance 1e-9 --threads 2 \
    --max-psd-load 6.1e7 --solve-time-limit 900 --optima tests/python/optima_sdplib.txt \
    --out ... --summary ...
```

v1 takes direct cones as blocks on their columns (nonnegative ones as box bounds) and
affine cones as its affine-cone matrix; its conventions are Spruce's (prefos_v1.py's
docstring). Conic points are recovered with `prefos_postsolve_full_primal_dual`; after a
facial reduction v1 declines that and `prefos_postsolve_full_extended_dual` returns normals
to the exposed face (`postsolve_variant` 'extended'), which, being normals of the face and
not points of the dual cone, can fail the audit's dual-cone check. v1's cone counters are in
`presolver_stats`.

### Records

One JSON object per line and (model, presolver). Main fields:

| Field | Meaning |
|---|---|
| `outcome` | `pass`, `fail` (ran, but the objective or audit is off), `inaccurate` (the same, but the reduced point already fails the audit on the reduced model, or, for the direct solve, misses the known optimum), `error`, `unsolved` (no reference to compare with, see below), `unavailable`, `timeout`, `crash`, `skipped` (the reader cannot represent the model), `sized` (presolved, not solved: `--no-solve` or `--max-psd-load`) |
| `error` | why it is not a pass |
| `rows`, `cols`, `nnz`, `nnz_q`, `nnz_total` | original size: nnz(A), nnz(Q) of the upper triangle, their sum with nnz(G) |
| `nnz_g`, `cone_dim`, `affine_dim`, `psd_order_sum`, `psd_order_sq_sum` | conic models: see "Conic models" (also `reduced_*`) |
| `corpus`, `model_meta` | the list the model came from; the reader's notes (format, dual cones converted, free rows dropped) |
| `reference_status`, `reference_objective`, `reference_audit_max_measure` | direct solve, and its audit |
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
| `chainsdp_*` | ChainSDP's audit of the recovered point (models in its form) |
| `postsolve_variant`, `presolver_stats` | v1 on conic models: 'full' or 'extended' recovery, its cone counters |
| `certificate_*` | an infeasible or unbounded reduced solve with Clarabel's certificate (`oracles.check_certificate`): `certificate_kind` ('farkas' or 'ray'), the measures of `audit.farkas_audit` or `audit.ray_audit` (`_residual`, `_cone_residual`, `_value`) of the reduced certificate on the reduced model (`certificate_reduced_*`) and of the recovered one on the original (Spruce: `spruce_recover` FARKAS or RAY; `certificate_variant` 'face' when it needs face normals, measured by `spruce_evaluate_faces`), `certificate_passed`, `certificate_error` |

### Known optima

A direct solve can pass the audit and still miss the optimum. `--optima optima_mm.txt`
gives the harness the official Maros-Meszaros values (the OPT column of the set's
00README.QP, 8 significant digits; the file says where they come from and which values are
left out), and `optima_sdplib.txt` SDPLIB's. Where a model has one:

- the recovered objective (and the reduced one) is compared with it, `objective_basis` says
  so, and the direct solve's objective stays in `reference_objective` with its deviation in
  `reference_official_rel_diff`;
- the model counts as settled, so a presolver's record can pass, or fail, when the direct
  solve did not settle it, and a claim of infeasibility fails;
- a direct solve that misses it, audit passed or not, is `inaccurate`: the solver's miss.
  The summary lists these models.

Values are in the source's own sense; a maximization's is negated with the stored objective.

A presolver that proves infeasibility or unboundedness passes when the direct solve agrees.
A direct solve that ends neither optimal nor with a proof of infeasibility or unboundedness
(an error, an iteration or time limit) leaves the model *unsolved*: its `none` record says
`unsolved`, and so does every presolver record that cannot be judged without it. A
recovered point that fails the audit is still a `fail`; one that passes it is `unsolved`
(the objective cannot be compared). Two failed solves never make a pass. A failure whose
reduced point already fails the audit on the reduced model is `inaccurate`: the solver
missed the tolerance before recovery began, and recovery promises nothing for such a
point. A direct solve that fails its own audit is no basis either: a recovered point that
passes the audit and differs from it only in the objective is `unsolved`. Only a `fail`
points at the presolver.

The summary has one row per model (sizes as `rows x cols (nnz(A)+nnz(Q)+G nnz(G))`, time, objective
agreement, audit, outcome per presolver) and one aggregate row per presolver; size ratios
are of nnz(A) + nnz(Q). `--compare v1-ipm:spruce-ipm` adds rows, cols, nnz(A), nnz(Q), total,
outcome and presolve time of both per model, and lists the models where the second is
larger in total.

### ChainSDP end to end

`chainsdp_bridge.py` hands a reduced Spruce model to the ChainSDP solver as a file:
PSD blocks, one order-one block per side of a bounded column and per inequality slack,
rows s + t = u - l for two-sided bounds and ranged rows, free columns as ChainSDP's free
variables, rows equilibrated to unit norm, b and the cost to norm at most one (bs, cs).
`read_solution` maps ChainSDP's point back with its SeDuMi signs (y = -cs D y_chainsdp,
z = -cs s on the PSD cones, stationarity on the bounded columns).
`test_chainsdp_bridge.py` solves the written files with Clarabel through an independent
reader of ChainSDP's format (and with ChainSDP itself when `CHAINSDP_BIN` names a binary).
`chainsdp_e2e.py` runs one SOS model through ChainSDP with and without a presolve and
audits every point with ChainSDP's own audit script (`--gipm-tools`); its docstring lists
the routes.

ChainSDP's tolerance applies to the equilibrated reduced problem, whose objective is the
original's divided by cs: the original relative gap comes out near cs times ChainSDP's.

## Conventions

Spruce, for the minimization each `Model` stores:
`grad f(x) + A'y + z = 0`, `y_i <= 0` at a lower side and `>= 0` at an upper side, and the same
for `z` at the bounds. A maximization source is stored negated (`objective_sign = -1`).

HiGHS reports `col_dual = grad f_native(x) - A' row_dual`, with `row_dual >= 0` at a lower side
and `col_dual >= 0` at a lower bound when minimizing, and the opposite signs when maximizing.
So `y = -row_dual`, `z = -col_dual` for minimization, and `y = row_dual`, `z = col_dual` for a
maximization of `-f`. `solve.highs_duals_to_spruce` implements this; `test_solve_signs.py`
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
