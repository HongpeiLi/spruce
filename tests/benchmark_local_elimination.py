#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

"""A/B timings on reproducible equality-coupled QPs; includes OSQP setup/solve."""

import argparse
import ctypes as ct
import json
import statistics
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from differential_local_elimination import configure
from differential_conic_prefos import Model, make_c_problem, read_reduced_model
from differential_prefos import solve_box_qp, ptr, PostsolveKktVerification


def model_for(size):
    rng = np.random.default_rng(17)
    coupling = sp.eye(size, format="csr") + sp.diags(np.full(size - 1, 0.4), 1, shape=(size, size))
    a = sp.hstack((-coupling, sp.eye(size)), format="csr")
    rhs = rng.uniform(-0.2, 0.2, size)
    n = 2 * size
    return Model(n, a, rhs, rhs, sp.diags(rng.uniform(0.5, 2.0, n), format="csr"),
        sp.csr_matrix((0, n)), np.empty(0), rng.normal(size=n), 0.0, np.arange(n),
        np.r_[np.full(size, -2.0), np.full(size, -np.inf)],
        np.r_[np.full(size, 2.0), np.full(size, np.inf)], [])


def measure(lib, model, mode):
    problem, keepalive = make_c_problem(model)
    p = ct.c_void_p()
    native = lib.prefos_strict_settings()
    start = time.perf_counter()
    assert lib.prefos_create_presolver(ct.byref(problem), ct.byref(native), ct.byref(p)) == 0
    try:
        if mode == "disabled":
            assert lib.prefos_set_local_elimination_settings(p, None) == 0
        elif mode == "cap-256":
            local = lib.prefos_default_local_elimination_settings()
            local.max_eliminations = 256
            assert lib.prefos_set_local_elimination_settings(p, ct.byref(local)) == 0
        assert lib.prefos_run_presolve(p) in (0, 1)
        presolve_ms = (time.perf_counter() - start) * 1000
        reduced = read_reduced_model(lib.prefos_get_reduced_problem(p).contents)
        solve_start = time.perf_counter()
        x, objective, y, box_dual = solve_box_qp(reduced.A, reduced.lower, reduced.upper,
            reduced.Q, reduced.R, reduced.D, reduced.c, reduced.box_indices,
            reduced.box_lower, reduced.box_upper, reduced.offset)
        solve_ms = (time.perf_counter() - solve_start) * 1000
        z = np.zeros(reduced.n)
        z[reduced.box_indices] = box_dual
        restored = np.empty(model.n)
        recovery_start = time.perf_counter()
        assert lib.prefos_postsolve_primal(p, ptr(x, ct.c_double), ptr(restored, ct.c_double)) == 0
        recovery_ms = (time.perf_counter() - recovery_start) * 1000
        total_ms = (time.perf_counter() - start) * 1000
        verification = PostsolveKktVerification()
        assert lib.prefos_verify_postsolve_kkt(p, ptr(x, ct.c_double), ptr(y, ct.c_double),
            ptr(z, ct.c_double), 5e-5, ct.byref(verification)) == 0 and verification.passed
        stats = lib.prefos_get_local_elimination_stats(p).contents
        return dict(mode=mode, input_n=model.n, output_n=reduced.n, output_rows=reduced.A.shape[0],
            A_nnz=reduced.A.nnz, Q_nnz=reduced.Q.nnz, objective=objective,
            affine_steps=stats.affine_eliminations, presolve_ms=presolve_ms, solve_ms=solve_ms,
            recovery_ms=recovery_ms, total_ms=total_ms, local_ms=stats.milliseconds)
    finally:
        lib.prefos_free_presolver(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 5000])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    lib = configure(args.library)
    # Warm the Python solver imports and each code path outside the measurements.
    for mode in ("disabled", "default", "cap-256"):
        measure(lib, model_for(20), mode)
    measurements, summaries = [], []
    for size in args.sizes:
        model = model_for(size)
        for repeat in range(args.repeats):
            modes = ("disabled", "default", "cap-256")
            if repeat % 2:
                modes = modes[::-1]
            samples = [measure(lib, model, mode) for mode in modes]
            objective = samples[0]["objective"]
            assert all(abs(s["objective"] - objective) < 1e-6 * (1 + abs(objective)) for s in samples)
            measurements.extend(samples)
        for mode in ("disabled", "default", "cap-256"):
            samples = [s for s in measurements if s["input_n"] == model.n and s["mode"] == mode]
            summary = dict(samples[0])
            for key in ("presolve_ms", "solve_ms", "recovery_ms", "total_ms", "local_ms"):
                summary[key] = statistics.median(s[key] for s in samples)
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
    args.output.write_text(json.dumps(dict(summary=summaries, samples=measurements), indent=2) + "\n")


if __name__ == "__main__":
    main()
