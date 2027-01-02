<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

<p align="center">
  <img alt="Spruce" src="docs/assets/spruce-wordmark.svg" width="620">
</p>

# Spruce

Spruce is a presolver for linear, quadratic and conic optimization problems. It reduces
a problem before it reaches a solver, removing redundant rows and columns, tightening
bounds, eliminating variables and restricting cones to the faces their constraints
expose, and maps the solver's solution, or its certificate of infeasibility or
unboundedness, back to the original problem. Spruce is written in C11 and has no
dependencies.

## Problem class

```text
minimize    ½ xᵀQx + ½ (Rx)ᵀD(Rx) + cᵀx + c₀
subject to  ℓ_A ≤ Ax ≤ u_A
            ℓ_x ≤  x ≤ u_x
            x_k ∈ K_k              for each direct cone k
            Gx + h ∈ K_G           affine cones
```

The cones are the nonnegative orthant, the second-order and rotated second-order cones,
the positive semidefinite cone, and the exponential and power cones. Linear, quadratic,
second-order cone and semidefinite programs are special cases.

## Features

- **Reductions.** Fixed, empty and singleton rows and columns; doubleton equations, and
  doubleton inequalities that one of their columns makes equations; dual fixing; bound
  propagation; redundant rows; parallel rows and columns; elimination of variables
  through equality rows, with controlled fill, and of blocks of columns that reduce the
  problem only together; Fourier–Motzkin projection; removal of linearly dependent
  equality rows; folding of the rows, the columns and the cones that nothing in the
  problem tells apart, which shrinks symmetric problems by orders of magnitude.
  For cones: restriction to the faces exposed by forcing rows, among them the faces Xu =
  0 of semidefinite cones that rows ⟨uuᵀ, X⟩ = 0 expose, which lower the order by one,
  and the merging of semidefinite indices i, j whose fixed entries hold the 2×2
  principal minor X_ii X_jj − X_ij² at zero; sections, splitting of semidefinite cones
  into blocks, and reduction of affine cone rows that vanish identically.
- **Recovery.** Every reduction is recorded with its inverse. Spruce maps primal and
  primal–dual solutions of the reduced problem back to the original problem, together
  with Farkas certificates of infeasibility and recession directions that certify
  unboundedness. Where a cone was restricted to a proper face, recovery returns either
  standard multipliers or normals to the face; on a face Xu = 0 and after merged indices
  it returns standard multipliers, within the request's tolerance.
- **Presets.** `SPRUCE_PRESET_IPM` and `SPRUCE_PRESET_FIRST_ORDER` tune the reductions to
  interior-point and first-order solvers.
- **Threads.** Large problems are presolved on a pool of threads. The results are
  identical, bit for bit, for any number of threads.
- **Verification.** `spruce_evaluate` measures the residuals of a primal–dual point, a
  Farkas certificate or a ray on any problem, so that recovered points can be checked
  against the original problem.

## Building

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

| CMake option | Default | Meaning |
|---|---|---|
| `BUILD_SHARED_LIBS` | `ON` | build `libspruce` as a shared library |
| `SPRUCE_THREADS` | `ON` (`OFF` on Windows) | build the thread pool on POSIX threads |
| `SPRUCE_BUILD_TESTING` | `ON` | build the unit tests |
| `SPRUCE_WARNINGS_AS_ERRORS` | `OFF` | treat compiler warnings as errors |

To use Spruce from another CMake project:

```cmake
add_subdirectory(spruce)
target_link_libraries(my_app PRIVATE Spruce::spruce)
```

## Usage

The interface is declared in [`include/spruce/spruce.h`](include/spruce/spruce.h). A
problem is given in compressed sparse row form; `spruce_presolve` reduces it, and
`spruce_recover` maps a point of the reduced problem back.

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "spruce/spruce.h"

int main(void)
{
    /* minimize x0 + 2 x1 + 3 x2
     * subject to x0 + x1 + x2 = 1,   x0 - x2 >= -1,   0 <= x <= 10 */
    const int64_t row_start[] = {0, 3, 5};
    const int32_t col[] = {0, 1, 2, 0, 2};
    const double val[] = {1, 1, 1, 1, -1};
    const double row_lower[] = {1, -1}, row_upper[] = {1, INFINITY};
    const double col_lower[] = {0, 0, 0}, col_upper[] = {10, 10, 10};
    const double c[] = {1, 2, 3};

    SpruceProblem problem = {0};
    problem.n = 3;
    problem.A = (SpruceSparse){2, 3, 5, row_start, col, val};
    problem.row_lower = row_lower;
    problem.row_upper = row_upper;
    problem.col_lower = col_lower;
    problem.col_upper = col_upper;
    problem.c = c;

    SpruceOptions *options = spruce_options_create(SPRUCE_PRESET_IPM);
    SprucePresolver *presolver = NULL;
    SpruceStatus status = spruce_create(&problem, options, &presolver);
    spruce_options_free(options);
    if (status == SPRUCE_OK) status = spruce_presolve(presolver);
    if (status != SPRUCE_OK)
    {
        fprintf(stderr, "spruce: %s\n", spruce_status_string(status));
        spruce_free(presolver);
        return 1;
    }

    const SpruceProblem *reduced = spruce_reduced(presolver);
    printf("reduced: %d rows, %d columns\n", reduced->A.rows, reduced->n);

    /* Pass the reduced problem to a solver and recover its solution. This one has
     * no rows or columns left: the presolve solved it outright, and the solution
     * of the reduced problem is empty. */
    double *rx = calloc((size_t) reduced->n + 1, sizeof(double));
    double *ry = calloc((size_t) reduced->A.rows + 1, sizeof(double));
    double *rz = calloc((size_t) reduced->n + 1, sizeof(double));
    double x[3], y[2], z[3];
    const SpruceRequest request = {.kind = SPRUCE_PRIMAL_DUAL, .tolerance = 1e-8};
    const SprucePointView reduced_point = {rx, ry, rz, NULL};
    SprucePoint point = {x, y, z, NULL};
    status = spruce_recover(presolver, &request, &reduced_point, &point);
    if (status == SPRUCE_OK)
        printf("x = (%g, %g, %g), y = (%g, %g)\n", x[0], x[1], x[2], y[0], y[1]);

    free(rx);
    free(ry);
    free(rz);
    spruce_free(presolver);
    return status == SPRUCE_OK ? 0 : 1;
}
```

This prints

```text
reduced: 0 rows, 0 columns
x = (1, 0, 0), y = (-1, 0)
```

Duals follow the convention ∇f(x) + Aᵀy + z + Gᵀz_G = 0, with y a normal to the row
interval at Ax and z a normal to the bounds at x; the header states it in full.

The request's `tolerance` is absolute. Where a cone was reduced to a face Xu = 0 or
indices were merged, recovery repairs the multipliers so that the least eigenvalue of
each semidefinite multiplier is at least −tolerance; it cannot repair reduced
multipliers that lie farther than that outside their cones. A first-order solver's
reduced point is dual feasible only to its own accuracy, so set the tolerance by the
problem's scale: at least the distance of the reduced multipliers to their cones
(−λ_min of each semidefinite one), with room above it, and in proportion to the size
of the multipliers. Below that the repair fails with `SPRUCE_NUMERICAL`. Where a
reduced multiplier has several eigenvalues at zero, as at an optimum of higher rank,
the repaired multipliers grow like 1/tolerance.

Folding gives the columns that it joins one value and shares their multipliers out
evenly: it finds the symmetric solution among the optimal ones, which is in general not
a vertex. A caller that needs a basic solution sets `rule_folding` to 0. Folding assumes
no convexity: a column of Q joins others only where its diagonal entry dominates its
row.

## Python

The package is distributed as source code and compiled during installation, which
requires a C and C++17 compiler. It runs on Python 3.9 or newer, with NumPy and SciPy.

```sh
pip install spruce-presolve
```

```python
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from spruce_presolve import Presolver, Problem

# Two plants, with at most 20 and 30 units, supply three customers, who need 10, 15 and 20.
problem = Problem(
    c=[4, 6, 9, 5, 3, 8],
    A=[[1, 1, 1, 0, 0, 0],
       [0, 0, 0, 1, 1, 1],
       [1, 0, 0, 1, 0, 0],
       [0, 1, 0, 0, 1, 0],
       [0, 0, 1, 0, 0, 1]],
    row_lower=[-np.inf, -np.inf, 10, 15, 20],
    row_upper=[20, 30, 10, 15, 20],
    col_lower=np.zeros(6),
)
presolver = Presolver(problem, preset="IPM")
reduced = presolver.reduced
print(presolver.status, reduced.A.shape)

# Pass the reduced problem to a solver, here HiGHS, and recover its solution.
solution = milp(
    reduced.c,
    constraints=LinearConstraint(reduced.A, reduced.row_lower, reduced.row_upper),
    bounds=Bounds(reduced.col_lower, reduced.col_upper),
)
point = presolver.recover("PRIMAL", solution.x, tolerance=1e-8)
print(point.x)
```

This prints

```text
OK (1, 3)
[10.  0.  5.  0. 15. 15.]
```

A `Problem` holds NumPy arrays, SciPy sparse matrices and lists of `Cone` under the
names of the C interface; what is absent is `None`. Options are keyword arguments, as in
`Presolver(problem, preset="FIRST_ORDER", time_limit=60)`. `recover` maps points of the
kinds `"PRIMAL"`, `"PRIMAL_DUAL"`, `"FARKAS"` and `"RAY"`, and `evaluate` measures the
residuals of a point on a problem.

## Options

Options are set by name with `spruce_options_set` on top of a preset.

| Option | IPM | First order | Meaning |
|---|---|---|---|
| `feasibility_tolerance` | 1e-7 | 1e-6 | relative tolerance of bound and side comparisons |
| `time_limit` | ∞ | ∞ | wall-clock limit of `spruce_presolve`, in seconds |
| `threads` | 0 | 0 | threads of the pool; 0 chooses automatically, 1 runs serially |
| `parallel_min_nonzeros` | 3e5 | 3e5 | problem size below which the presolve runs on one thread |
| `expose_new_bounds` | 0 | 1 | let propagation give an infinite bound a finite value |
| `remove_dependent_rows` | 1 | 0 | remove linearly dependent equality rows |
| `relax_bounds` | 1 | 0 | remove bounds that the rows imply |
| `hessian_growth` | 400 | 64 | growth of the Hessian's entries a substitution may cause |
| `elimination_fill` | 8 | 0 | nonzeros an elimination may add per entry of the row it removes |
| `elimination_growth` | 64 | 64 | largest sum of the coefficients of a substitution, relative to its pivot |
| `projection_rows` | 0 | 1 | rows a projection may add per row it removes |
| `proper_faces` | 1 | 1 | restrict cones to proper faces |
| `rule_kernel_faces` | 1 | 0 | reduce a PSD cone to the face Xu = 0 that a row ⟨uuᵀ, X⟩ ≤ 0 forces, one order less |
| `kernel_face_fill` | 1 | 1 | nonzeros of A and c such a reduction may add, net, per entry of the row it removes |
| `rule_psd_merges` | 1 | 1 | merge PSD indices i, j whose fixed X_ii, X_jj and X_ij have X_ij² = X_ii X_jj: row j of X is a multiple of row i |
| `psd_merge_input_rows` | 1 | 1 | merge only pairs whose three rows are rows of the input, unchanged, so that no merge rests on another reduction's repair |
| `rule_folding` | 1 | 1 | fold rows, columns and cones that nothing in the problem tells apart, before the other reductions and after them |
| `verbose` | 0 | 0 | 0 quiet, 1 summary, 2 every round |

Each reduction can be switched off with its `rule_*` option, for example
`rule_parallel_rows`. [`src/options/options.def`](src/options/options.def) lists every
option with its range, together with every other tolerance, limit and budget of Spruce;
the few values that cannot be set are listed there too.

## Testing

`ctest` runs the unit tests of the library: every rule, primitive and recovery, the
certificates, the cone geometry, the thread pool, and the public API. `python -m pytest`
runs those of the Python package, once `pip install ".[test]"` has installed it.

## Acknowledgements

Parts of Spruce draw on [PSLP](https://github.com/dance858/PSLP), a presolver for linear
programs by Daniel Cederberg and Stephen Boyd.

## Citation and license

If you use Spruce in your work, please cite it as described in
[CITATION.cff](CITATION.cff). Spruce is licensed under the Apache License 2.0; see
[LICENSE](LICENSE) and [NOTICE](NOTICE).
