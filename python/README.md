<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

# Spruce

Spruce is a presolver for linear, quadratic and conic optimization problems. It reduces
a problem before it reaches a solver, and maps the solver's solution, or its certificate
of infeasibility or unboundedness, back to the original problem.

```text
minimize    ½ xᵀQx + ½ (Rx)ᵀD(Rx) + cᵀx + c₀
subject to  ℓ_A ≤ Ax ≤ u_A
            ℓ_x ≤  x ≤ u_x
            x_k ∈ K_k              for each direct cone k
            Gx + h ∈ K_G           affine cones
```

The cones are the nonnegative orthant, the second-order and rotated second-order cones,
the positive semidefinite cone, and the exponential and power cones.

Source code and documentation: [github.com/HongpeiLi/spruce](https://github.com/HongpeiLi/spruce)

## Installation

The package is distributed as source code and compiled during installation, which
requires a C and C++17 compiler. It runs on Python 3.9 or newer, with NumPy and SciPy.

```sh
pip install spruce-presolve
```

## Quick start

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

The [documentation](https://github.com/HongpeiLi/spruce#options) describes the options.

## License

Apache License 2.0
