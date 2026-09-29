#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Paired host-input to host-reduced-model timings on identical LPs."""
import argparse
import ctypes as ct
import json
import time
from pathlib import Path

from benchmark_lp_pslp import parse_lp_highs, prefos_problem
from benchmark_cbf_prefos import PreFOSStats
from differential_prefos import Settings, configure_library


def run(library, data, gpu):
    problem, keepalive = prefos_problem(data)
    settings = library.prefos_default_settings()
    settings.linear_propagation_gpu = int(gpu)
    settings.structural_reductions_gpu = int(gpu)
    handle = ct.c_void_p()
    start = time.perf_counter()
    status = library.prefos_create_presolver(ct.byref(problem), ct.byref(settings), ct.byref(handle))
    if status != 0:
        raise RuntimeError(f"constructor status {status}")
    initialized = time.perf_counter()
    try:
        status = library.prefos_run_presolve(handle)
        finish = time.perf_counter()
        if status not in (0, 1):
            raise RuntimeError(f"presolve status {status}")
        reduced = library.prefos_get_reduced_problem(handle).contents
        stats = library.prefos_get_stats(handle).contents
        result = dict(status=status, rows=int(reduced.A.rows), columns=int(reduced.n), nnz=int(reduced.A.nnz),
                      constructor_ms=1000 * (initialized - start), presolve_ms=1000 * (finish - initialized),
                      total_ms=1000 * (finish - start))
        for name, _ in PreFOSStats._fields_:
            result[name] = getattr(stats, name)
        return result
    finally:
        library.prefos_free_presolver(handle)
        del keepalive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--optimized', required=True)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('models', nargs='+', type=Path)
    args = parser.parse_args()
    libraries = {}
    for label in ('baseline', 'optimized'):
        library = configure_library(Path(getattr(args, label)))
        library.prefos_default_settings.restype = Settings
        library.prefos_get_stats.argtypes = [ct.c_void_p]
        library.prefos_get_stats.restype = ct.POINTER(PreFOSStats)
        libraries[label] = library
    for path in args.models:
        data = parse_lp_highs(path)
        for repeat in range(args.repeats):
            for label in (('baseline', 'optimized') if repeat % 2 == 0 else ('optimized', 'baseline')):
                result = run(libraries[label], data, args.gpu)
                result.update(model=path.name, variant=label, repeat=repeat, gpu=args.gpu,
                              input_rows=data['rows'], input_columns=data['columns'], input_nnz=data['nnz'])
                print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
