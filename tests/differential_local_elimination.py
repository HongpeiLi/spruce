#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

"""Solver-backed equivalence checks for optional general local elimination."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from differential_conic_prefos import (
    AffineConeSpec, Model, SOC, configure_conic_library, make_c_problem,
    read_reduced_model, solve_conic_qp, run_seed as conic_seed,
)
from differential_prefos import PostsolveKktVerification, as_csr, ptr
from differential_certificates import (
    configure_certificate_api, run_certificate_seed, run_ray_seed,
)


class LocalSettings(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("affine_elimination", "auxiliary_projection")] + [
        (name, ct.c_size_t) for name in (
            "max_eliminations", "max_row_terms", "max_column_degree",
            "max_candidate_nonzeros", "max_generated_rows", "max_row_growth",
            "max_fill", "max_work", "max_log_nonzeros",
        )
    ] + [(name, ct.c_double) for name in ("min_relative_pivot", "max_substitution_growth")]


class LocalStats(ct.Structure):
    _fields_ = [(name, ct.c_size_t) for name in (
        "affine_eliminations", "projected_variables", "generated_rows",
        "budget_rejections", "numerical_rejections", "work", "added_nonzeros",
        "log_nonzeros", "facial_reduction_fallbacks",
    )] + [("milliseconds", ct.c_double)]


def configure(path):
    lib = configure_conic_library(path)
    lib.prefos_default_local_elimination_settings.restype = LocalSettings
    lib.prefos_set_local_elimination_settings.argtypes = [ct.c_void_p, ct.POINTER(LocalSettings)]
    lib.prefos_set_local_elimination_settings.restype = ct.c_int
    lib.prefos_get_local_elimination_stats.argtypes = [ct.c_void_p]
    lib.prefos_get_local_elimination_stats.restype = ct.POINTER(LocalStats)
    return lib


def affine_case(seed):
    rng = np.random.default_rng(seed)
    n, m = 8 + seed % 4, 7
    witness = rng.uniform(-0.4, 0.4, n)
    a = rng.normal(size=(m, n))
    a[rng.random(a.shape) < 0.4] = 0.0
    a[np.arange(3), np.arange(3)] += 3.0
    b = a @ witness
    lower, upper = b - 0.5, b + 0.5
    lower[:3] = upper[:3] = b[:3]
    factor = rng.normal(size=(n, n)) * 0.2
    q = factor.T @ factor + np.eye(n) * 0.4
    r = rng.normal(size=(3, n)) * 0.3
    g = rng.normal(size=(3, n)) * 0.2
    h = np.r_[1.0, 0.0, 0.0] - g @ witness
    return Model(n, sp.csr_matrix(a), lower, upper, sp.csr_matrix(q), sp.csr_matrix(r),
        rng.uniform(0.2, 1.0, 3), rng.normal(size=n), 0.37, np.arange(n),
        np.full(n, -1.5), np.full(n, 1.5), [], sp.csr_matrix(g), h, [AffineConeSpec(SOC, 3)])


def projection_case(seed):
    rng = np.random.default_rng(10000 + seed)
    n, retained = 7, 4
    witness = rng.uniform(-0.3, 0.3, n)
    a = rng.normal(size=(6, n))
    b = a @ witness
    # Permutations and signed column scales hide any preferred graph/pivot order.
    scale = rng.choice([-2.0, -0.5, 0.5, 2.0], n)
    order = rng.permutation(n)
    a = (a * scale)[..., order]
    q = np.diag(np.r_[rng.uniform(0.5, 2.0, retained), np.zeros(n - retained)] * scale**2)
    c = np.r_[rng.normal(size=retained), np.zeros(n - retained)] * scale
    bounds = 2.0 / abs(scale)
    return Model(n, sp.csr_matrix(a), b - 0.7, b + 0.7,
        sp.csr_matrix(q[np.ix_(order, order)]), sp.csr_matrix((0, n)), np.empty(0), c[order],
        -0.13, np.arange(n), -bounds[order], bounds[order], [])


def path_case(seed):
    rng = np.random.default_rng(20000 + seed)
    n = 2 + seed % 12
    d = np.zeros((n, n - 1))
    for i in range(n - 1):
        d[i, i], d[i + 1, i] = 1.0, -1.0
    a = np.block([[np.zeros((n, n)), d, -0.2 * abs(d)],
                  [np.diag(rng.uniform(-0.3, 0.5, n)), np.zeros_like(d), d]])
    columns = a.shape[1]
    q = np.diag(np.r_[np.ones(n), np.zeros(columns - n)])
    scale = rng.choice([-2.0, -0.5, 0.5, 2.0], columns)
    order = rng.permutation(columns)
    row_order = rng.permutation(2 * n)
    row_scale = rng.uniform(0.5, 2.0, 2 * n)
    bounds = np.r_[np.full(n, 3.0), np.full(columns - n, np.inf)] / abs(scale)
    return Model(columns, sp.csr_matrix((a * scale)[row_order][:, order] * row_scale[:, None]),
        np.full(2 * n, -0.5)[row_order] * row_scale, np.full(2 * n, np.inf),
        sp.csr_matrix((q * scale[:, None] * scale)[np.ix_(order, order)]),
        sp.csr_matrix((0, columns)), np.empty(0),
        (np.r_[rng.normal(size=n), np.zeros(columns - n)] * scale)[order], 0.0,
        np.arange(columns), -bounds[order], bounds[order], [])


def check_case(lib, model, local, seed, family, gpu=False):
    _, expected, _, _, _ = solve_conic_qp(model)
    problem, keepalive = make_c_problem(model)
    # Exercise all public Q storage conventions and unsorted input rows.
    if seed % 3:
        q = sp.tril(model.Q, format="csr") if seed % 3 == 1 else model.Q.copy()
        problem.Q, extra = as_csr(q)
        keepalive = (keepalive, extra)
        problem.q_storage = seed % 3
    native = lib.prefos_strict_settings()
    if gpu:
        native.linear_propagation_gpu = native.structural_reductions_gpu = 1
        native.event_queue_max_average_column_degree = 0.0
    p = ct.c_void_p()
    assert lib.prefos_create_presolver(ct.byref(problem), ct.byref(native), ct.byref(p)) == 0
    try:
        if local is not None:
            assert lib.prefos_set_local_elimination_settings(p, ct.byref(local)) == 0
        outcomes = []
        for repeat in range(2 if seed == 0 else 1):
            status = lib.prefos_run_presolve(p)
            assert status in (0, 1), (family, seed, "presolve", status)
            reduced = read_reduced_model(lib.prefos_get_reduced_problem(p).contents)
            x, value, y, z, g = solve_conic_qp(reduced)
            residual = abs(value - expected) / (1 + abs(expected))
            assert residual < 3e-6, (family, seed, "objective", residual)
            check = PostsolveKktVerification()
            status = lib.prefos_verify_postsolve_full_extended_kkt(p, ptr(x, ct.c_double),
                ptr(y, ct.c_double), ptr(z, ct.c_double), ptr(g, ct.c_double), 5e-5, ct.byref(check))
            assert status == 0 and check.passed, (family, seed, "KKT", status,
                {key: getattr(check.original, key) for key, _ in check.original._fields_},
                {key: getattr(check.reduced, key) for key, _ in check.reduced._fields_},
                check.objective_absolute_error)
            stats = lib.prefos_get_local_elimination_stats(p).contents
            outcomes.append((stats.affine_eliminations, stats.projected_variables, reduced.n))
        assert len(set(outcomes)) == 1, "rerun changed the result"
        assert lib.prefos_set_local_elimination_settings(p, None) == 3
        return dict(family=family, seed=seed, input_n=model.n, reduced_n=reduced.n,
            reduced_rows=reduced.A.shape[0], objective_relative_error=residual,
            stationarity=check.original.stationarity_violation,
            **{name: getattr(stats, name) for name, _ in LocalStats._fields_})
    finally:
        lib.prefos_free_presolver(p)


class EnabledLibrary:
    """Run the existing recovery suites with this optional stage enabled."""

    def __init__(self, library, settings):
        self.library = library
        self.settings = settings
        self.stats = []

    def __getattr__(self, name):
        return getattr(self.library, name)

    def prefos_create_presolver(self, problem, native, output):
        status = self.library.prefos_create_presolver(problem, native, output)
        if status == 0:
            p = ct.cast(output, ct.POINTER(ct.c_void_p))[0]
            assert self.library.prefos_set_local_elimination_settings(p, ct.byref(self.settings)) == 0
        return status

    def prefos_free_presolver(self, p):
        stats = self.library.prefos_get_local_elimination_stats(p).contents
        self.stats.append({name: getattr(stats, name) for name, _ in LocalStats._fields_})
        self.library.prefos_free_presolver(p)


def recovery_suites(lib, seeds, gpu):
    configure_certificate_api(lib)
    settings = lib.prefos_default_local_elimination_settings()
    settings.max_eliminations = 1
    enabled = EnabledLibrary(lib, settings)
    for seed in range(seeds):
        run_certificate_seed(enabled, seed, gpu, enable_local=True)
        run_ray_seed(enabled, seed, gpu, bounded=False, enable_local=True)
        run_ray_seed(enabled, seed, gpu, bounded=True, enable_local=True)
    settings.affine_elimination = 0
    projected = EnabledLibrary(lib, settings)
    for seed in range(seeds):
        run_certificate_seed(projected, seed, gpu, enable_local=True)
    mixed = EnabledLibrary(lib, lib.prefos_default_local_elimination_settings())
    for seed in range(seeds):
        conic_seed(mixed, seed, use_gpu=gpu)
    assert sum(s["affine_eliminations"] for s in enabled.stats) > 0
    assert sum(s["projected_variables"] for s in projected.stats) > 0
    assert sum(s["facial_reduction_fallbacks"] for s in mixed.stats) > 0
    return dict(cases=5 * seeds, affine_steps=sum(s["affine_eliminations"] for s in enabled.stats),
        projection_steps=sum(s["projected_variables"] for s in projected.stats),
        facial_fallbacks=sum(s["facial_reduction_fallbacks"] for s in mixed.stats))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=60)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    lib = configure(args.library)
    results = []
    for seed in range(args.seeds):
        for family, factory in (("affine", affine_case), ("projection", projection_case), ("path", path_case)):
            settings = lib.prefos_default_local_elimination_settings()
            if family == "projection":
                settings.affine_elimination = 0
                settings.max_row_growth = 64
                settings.max_generated_rows = 64
            result = check_case(lib, factory(seed), settings if family == "projection" else None, seed, family, args.gpu)
            accepted = result["affine_eliminations" if family == "affine" else "projected_variables"]
            assert accepted > 0 or (family == "projection" and result["numerical_rejections"] > 0), result
            assert result["work"] <= settings.max_work and result["log_nonzeros"] <= settings.max_log_nonzeros
            results.append(result)
    for field in ("max_eliminations", "max_work", "max_candidate_nonzeros", "max_log_nonzeros"):
        settings = lib.prefos_default_local_elimination_settings()
        setattr(settings, field, 0)
        result = check_case(lib, affine_case(0), settings, 0, field, args.gpu)
        assert result["affine_eliminations"] == result["projected_variables"] == 0, result
        results.append(result)
    settings = lib.prefos_default_local_elimination_settings()
    settings.max_eliminations = 1
    result = check_case(lib, affine_case(0), settings, 0, "partial", args.gpu)
    assert result["affine_eliminations"] == 1, result
    results.append(result)
    recovery = recovery_suites(lib, args.seeds, args.gpu)
    summary = dict(recovery=recovery, cases=len(results), max_objective_relative_error=max(
        r["objective_relative_error"] for r in results), max_stationarity=max(r["stationarity"] for r in results),
        affine_eliminations=sum(r["affine_eliminations"] for r in results),
        projected_variables=sum(r["projected_variables"] for r in results))
    print(json.dumps(summary, indent=2), flush=True)
    if args.output:
        args.output.write_text(json.dumps(dict(summary=summary, cases=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
