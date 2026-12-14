#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""ChainSDP end to end on an SOS model, with and without a presolve, audited by ChainSDP.

Routes (one JSON record each, appended to --jsonl):

  none       chainsdp -f MODEL                       (no presolve)
  v1         chainsdp --presolve prefos -f MODEL     (ChainSDP's PreFOS v1 route, as released)
  prefos2    PreFOS 2 (IPM preset) -> chainsdp_bridge.write_npz -> chainsdp -f REDUCED
             -> chainsdp_bridge.read_solution -> prefos_recover (PRIMAL_DUAL)
             -> chainsdp_bridge.write_original_point
  v1-bridge  the prefos2 route with v1 as ChainSDP configures it (oracles.PreFOSv1Oracle
             'chainsdp') in place of PreFOS 2, recovered with v1's prefos_postsolve_primal_dual
             as ChainSDP does: a check that the file bridge gives ChainSDP what its own route
             gives it, and v1's reduced nnz
  brisk      chainsdp --presolve brisk -f MODEL      (BRISK's presolve and scaling around the
             solve, postsolved inside ChainSDP; GIPM's committed route, so its own binary:
             --brisk-chainsdp, a build with SOS_WITH_BRISK)

Every point is audited on the original model by GIPM's tools/original_audit.py (canonical
measures, pass below --audit-tolerance). ChainSDP runs in regress.py's environment (no SOS_*
variables, MKL_THREADING_LAYER=GNU, MKL_NUM_THREADS=1; OMP_NUM_THREADS as given).

Times: presolve_seconds (the presolver's create and presolve; brisk: BRISK's presolve and its
numerical scaling), conversion_seconds (v1: the route's in-memory mapping; prefos2: write_npz
in Python; brisk: marshalling and ChainSDP's conversion), solve_seconds (ChainSDP's IPM,
runtime_sec of its point, chainsdp_seconds of PREFOS_JSON or chainsdp_native_solve_seconds of
BRISK_JSON), postsolve_seconds,
core_seconds = presolve + solve + postsolve, and wall_seconds of the ChainSDP process.
``--summarize`` prints a Markdown table of records (medians over repetitions).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainsdp_bridge as bridge  # noqa: E402
import prefos2  # noqa: E402
from audit import audit  # noqa: E402
from models import data_path, read_sos_npz  # noqa: E402

ROUTES = ("none", "v1", "prefos2", "v1-bridge", "brisk")


def load_original_audit(tools):
    spec = importlib.util.spec_from_file_location("original_audit", Path(tools) / "original_audit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def chainsdp_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("SOS_")}
    env.update(MKL_THREADING_LAYER="GNU", MKL_NUM_THREADS="1")
    return env


def run_chainsdp(command, log):
    start = time.perf_counter()
    with open(log, "w") as stream:
        result = subprocess.run([str(c) for c in command], env=chainsdp_env(), stdout=stream,
                                stderr=subprocess.STDOUT)
    wall = time.perf_counter() - start
    return result.returncode, wall, Path(log).read_text(errors="replace")


CHECK = re.compile(r"\[chk\] \|E1\|=(\S+) \|E2\|=(\S+) \|E3\|=(\S+) \|E4\|=(\S+) \|E5\|=(\S+)")


def newton_checks(log):
    """ChainSDP's -v 3 direction checks (src/ipm/ipm_solver.c: E1 the primal equation's
    residual, E3 the gap equation's, E4 the complementarity equation's, per iteration) as
    the maxima, the iterations with E3 above 1e-3 and the per-iteration E1 and E3."""
    rows = [[float(v) for v in match.groups()] for match in CHECK.finditer(log)]
    if not rows:
        return {}
    e = np.array(rows)
    return dict(chk_count=len(rows), chk_max_e1=float(e[:, 0].max()),
                chk_max_e3=float(e[:, 2].max()), chk_e3_gt_1e3=int(np.sum(e[:, 2] > 1e-3)),
                chk_max_e4=float(e[:, 3].max()), chk_e1=e[:, 0].tolist(), chk_e3=e[:, 2].tolist())


def point_scalars(path):
    point = bridge.read_chainsdp_point(path)
    return {key: point[key] for key in ("status", "iters", "pobj", "dobj", "rel_primal_res",
                                        "rel_dual_res", "rel_obj_gap", "runtime_sec")
            if key in point}


def original_size(path):
    with np.load(path, allow_pickle=False) as data:
        A = np.asarray(data["A"]).reshape(-1, 5)
        a = np.asarray(data["a"]).reshape(-1, 3) if "a" in data.files else np.zeros((0, 3))
        orders = np.asarray(data["tI_size"]).ravel().astype(np.int64)
        m = int(np.asarray(data["b"]).size)
        n_free = int(np.asarray(data["c"]).size) if "c" in data.files else 0
    return dict(rows=m, nnz=int(len(A) + len(a)), psd_blocks=int(np.sum(orders >= 2)),
                scalar_blocks=int(np.sum(orders == 1)), free=n_free,
                psd_order_sq_sum=int(np.sum(orders[orders >= 2] ** 2)))


class Auditor:
    def __init__(self, tools, model_path, tolerance, batch_bytes=1 << 28):
        self.module = load_original_audit(tools)
        self.model = self.module.original_model(model_path)
        self.tolerance = tolerance
        self.batch_bytes = batch_bytes

    def __call__(self, point):
        result = self.module.evaluate_original(self.model, point, self.batch_bytes)
        canonical = result["canonical"]
        with np.load(point, allow_pickle=False) as data:
            x_lin = np.asarray(data["x_lin"]).ravel() if "x_lin" in data.files else np.zeros(0)
            y = np.asarray(data["y"]).ravel()
        out = {f"audit_{key}": float(value) for key, value in canonical.items()}
        out["audit_max"] = max(float(v) for v in canonical.values())
        out["audit_pass"] = bool(self.module.passed(canonical, self.tolerance))
        out["audit_primal_min_eig"] = result["primal_min_eig"]
        out["audit_dual_min_eig"] = result["dual_min_eig"]
        out["objective"] = float(self.model["c"] @ x_lin)  # the SOS maximization's value
        out["dual_objective"] = float(self.model["b"] @ -y)
        return out


def route_none(args, out, auditor):
    point = out / "none_point.npz"
    code, wall, log = run_chainsdp([args.chainsdp, "-f", args.model, *args.solve, "-o", point],
                                   out / "none.log")
    record = dict(exit=code, wall_seconds=wall, presolve_seconds=0.0, postsolve_seconds=0.0,
                  conversion_seconds=0.0, **{f"reduced_{k}": v for k, v in
                                             original_size(args.model).items()})
    if code == 0 and point.exists():
        scalars = point_scalars(point)
        record.update(native_status=scalars.get("status"), iterations=scalars.get("iters"),
                      solve_seconds=scalars.get("runtime_sec"),
                      native_primal_residual=scalars.get("rel_primal_res"),
                      native_dual_residual=scalars.get("rel_dual_res"),
                      native_gap=scalars.get("rel_obj_gap"))
        record["core_seconds"] = record["solve_seconds"]
        record.update(auditor(point))
    else:
        record["error"] = log[-2000:]
    return record


def route_brisk(args, out, auditor):
    point = out / "brisk_point.npz"
    code, wall, log = run_chainsdp([args.brisk_chainsdp, "--presolve", "brisk", "-f", args.model,
                                    *args.solve, "-o", point], out / "brisk.log")
    record = dict(exit=code, wall_seconds=wall, brisk_chainsdp_sha256=sha256(args.brisk_chainsdp))
    match = re.search(r"^BRISK_JSON (\{.*\})$", log, re.M)
    if match:
        report = json.loads(match.group(1))
        record["brisk_json"] = report
        presolve = report["brisk_presolve_seconds"] + report["brisk_numeric_prepare_seconds"]
        record.update(presolve_seconds=presolve,
                      conversion_seconds=report["marshal_seconds"]
                      + report["chainsdp_conversion_seconds"],
                      solve_seconds=report["chainsdp_native_solve_seconds"],
                      postsolve_seconds=report["postsolve_seconds"],
                      input_seconds=report["input_seconds"],
                      native_status=report["native_status"], iterations=report["iterations"],
                      reduced_rows=report["reduced_rows"], reduced_brisk_blocks=report["reduced_blocks"],
                      reduced_triplets=report["reduced_triplets"],
                      core_seconds=presolve + report["chainsdp_native_solve_seconds"]
                      + report["postsolve_seconds"])
    if code == 0 and point.exists():
        record.update(auditor(point))
    else:
        record["error"] = log[-2000:]
    return record


def route_v1(args, out, auditor):
    point = out / "v1_point.npz"
    code, wall, log = run_chainsdp([args.chainsdp, "--presolve", "prefos", "-f", args.model,
                                    *args.solve, "-o", point], out / "v1.log")
    record = dict(exit=code, wall_seconds=wall)
    match = re.search(r"^PREFOS_JSON (\{.*\})$", log, re.M)
    if match:
        report = json.loads(match.group(1))
        record["prefos_json"] = report
        record.update(presolve_seconds=report["presolve_seconds"],
                      conversion_seconds=report["conversion_seconds"],
                      solve_seconds=report["chainsdp_seconds"],
                      postsolve_seconds=report["postsolve_seconds"],
                      input_seconds=report["input_seconds"],
                      native_status=report["native_status"], iterations=report["iterations"],
                      native_primal_residual=report["primal_residual"],
                      native_dual_residual=report["dual_residual"],
                      native_gap=report["relative_gap"],
                      reduced_rows=report["reduced_rows"], reduced_psd_blocks=None,
                      reduced_scalar_blocks=report["scalar_cones"],
                      reduced_free=report["free_variables"], dependent_rows=report["dependent_rows"])
        psd = re.search(r"-> \d+ rows \(\d+ dependent removed\), (\d+) PSD cones", log)
        record["reduced_psd_cones"] = int(psd.group(1)) if psd else report["psd_cones"]
        record["core_seconds"] = (report["presolve_seconds"] + report["chainsdp_seconds"]
                                  + report["postsolve_seconds"])
    if code == 0 and point.exists():
        record.update(auditor(point))
    else:
        record["error"] = log[-2000:]
    return record


def solve_reduced(args, out, tag, reduced, auditor, recover, sos, presolve_seconds, extra):
    """write_npz -> chainsdp -> read_solution -> recover -> write_original_point -> audit."""
    npz, solution = out / f"{tag}_reduced.npz", out / f"{tag}_reduced_point.npz"
    start = time.perf_counter()
    layout = bridge.write_npz(reduced, npz)
    conversion = time.perf_counter() - start
    record = dict(presolve_seconds=presolve_seconds, conversion_seconds=conversion,
                  prefos_rows=int(reduced.m), prefos_cols=int(reduced.n),
                  prefos_nnz=int(reduced.A.nnz), bs=layout.bs, cs=layout.cs, **extra,
                  **{f"reduced_{k}": v for k, v in layout.meta.items()})
    permuted = args.permute_rows is not None or args.permute_blocks is not None
    if permuted:
        orders = bridge.permute_npz(npz, args.permute_rows, args.permute_blocks)
        record.update(permute_rows=args.permute_rows, permute_blocks=args.permute_blocks)
    code, wall, log = run_chainsdp([args.chainsdp, "-f", npz, *args.solve, "-o", solution],
                                   out / f"{tag}.log")
    record.update(exit=code, wall_seconds=wall)
    if code != 0 or not solution.exists():
        record["error"] = log[-2000:]
        return record
    if permuted:
        bridge.unpermute_solution(solution, *orders)
    scalars = point_scalars(solution)
    record.update(native_status=scalars.get("status"), iterations=scalars.get("iters"),
                  solve_seconds=scalars.get("runtime_sec"),
                  native_primal_residual=scalars.get("rel_primal_res"),
                  native_dual_residual=scalars.get("rel_dual_res"),
                  native_gap=scalars.get("rel_obj_gap"))
    start = time.perf_counter()
    try:
        xr, yr, zr = bridge.read_solution(layout, solution)
        x, y = recover(xr, yr, zr)
    except Exception as error:  # a failed recovery is a result, not a crash
        record["error"] = f"recovery: {error}"
        return record
    record["postsolve_seconds"] = time.perf_counter() - start
    record["core_seconds"] = presolve_seconds + record["solve_seconds"] + record["postsolve_seconds"]
    reduced_audit = audit(reduced, xr, yr, zr)
    record["reduced_audit_max"] = reduced_audit.max_measure()
    record["reduced_objective"] = reduced.objective(xr)
    orders, n_free = bridge.sos_layout(args.model)
    point = out / f"{tag}_point.npz"
    bridge.write_original_point(point, sos, orders, n_free, x, y)
    record.update(auditor(point))
    if args.exact_free_dual and layout.n_free:
        fix_free(args, out, tag, layout, sos, recover, auditor, record, xr, yr, zr)
    if not args.keep_files:
        npz.unlink(missing_ok=True)
    return record


def fix_free(args, out, tag, layout, sos, recover, auditor, record, xr, yr, zr):
    """The same point with the reduced free columns' stationarity made exact, audited
    (fix_*): by PreFOS 2's recovery with free_stationarity (--exact-free-dual c, where
    the route's recover supports it: prefos2; fix_report_* its report) or by
    chainsdp_bridge.exact_free_dual before recovery (python, every route). 'both'
    records C's as fix_* and Python's as pyfix_*, and their largest differences in the
    recovered y and x relative to max(1, |Python's|) (fix_vs_python_y, _x)."""
    orders, n_free = bridge.sos_layout(args.model)
    method = args.exact_free_dual
    use_c = method in ("c", "both") and getattr(recover, "free_stationarity", False)
    points = {}
    if use_c:
        start = time.perf_counter()
        x2, y2o, report = recover(xr, yr, zr, free=True)
        record["fix_seconds"] = time.perf_counter() - start
        record.update({f"fix_report_{key}": value for key, value in report.items()})
        points["fix"] = (x2, y2o)
    if not use_c or method == "both":
        prefix = "pyfix" if use_c else "fix"
        start = time.perf_counter()
        y2, z_all = bridge.exact_free_dual(layout, yr)
        z2 = np.array(zr)
        bounded = layout.kind >= bridge.LOWER
        z2[bounded] = z_all[bounded]
        x2, y2o = recover(xr, y2, z2)
        record[f"{prefix}_seconds"] = time.perf_counter() - start
        record[f"{prefix}_dy_norm"] = float(np.linalg.norm(y2 - yr))
        points[prefix] = (x2, y2o)
    record["fix_method"] = "c" if use_c else "python"
    for prefix, (x2, y2o) in points.items():
        fixed = out / f"{tag}_point_{prefix}.npz"
        bridge.write_original_point(fixed, sos, orders, n_free, x2, y2o)
        record.update({f"{prefix}_{key}": value for key, value in auditor(fixed).items()})
        if not args.keep_files:
            fixed.unlink(missing_ok=True)
    if "fix" in points and "pyfix" in points:
        (xc, yc), (xp, yp) = points["fix"], points["pyfix"]
        record["fix_vs_python_y"] = float(np.max(np.abs(yc - yp), initial=0.0)
                                          / max(1.0, float(np.max(np.abs(yp), initial=0.0))))
        record["fix_vs_python_x"] = float(np.max(np.abs(xc - xp), initial=0.0)
                                          / max(1.0, float(np.max(np.abs(xp), initial=0.0))))


def cost_shift(reduced, spec):
    """An equivalent cost for a reduced model: c' = c + A_E' delta with delta on its equality
    rows E (c'x = c x + delta'b_E on the feasible set), so that y = y' + delta maps the dual
    of the shifted model back. ``spec``: 'lsq' (delta of least ||c'||_2) or 'point:PATH'
    (delta = the reduced y of a ChainSDP point of the unshifted model: c' is then its dual
    slack, the cost a solver sees after the dual shift). Returns (model, delta)."""
    import copy
    import tempfile
    import scipy.sparse.linalg as spla
    A = reduced.A.tocsr()
    equality = np.flatnonzero(reduced.row_lower == reduced.row_upper)
    delta = np.zeros(reduced.m)
    if spec == "lsq":
        AE = A[equality]
        N = (AE @ AE.T).tocsc()
        delta[equality] = -spla.spsolve(N + 1e-12 * sp_identity(N.shape[0]), AE @ reduced.c)
    elif spec.startswith("point:"):
        with tempfile.TemporaryDirectory() as tmp:
            layout = bridge.write_npz(reduced, Path(tmp) / "unshifted.npz")
            _, y, _ = bridge.read_solution(layout, spec.split(":", 1)[1])
        delta[equality] = y[equality]
    else:
        raise ValueError(f"cost shift {spec}")
    shifted = copy.copy(reduced)
    shifted.c = reduced.c + A.T @ delta
    shifted.c0 = float(reduced.c0 - delta[equality] @ reduced.row_lower[equality])
    return shifted, delta


def free_split(reduced):
    """The reduced model with each free column x_j split as x_j = p_j - q_j, p, q >= 0 (q
    appended as a negated copy): ChainSDP then gets order-one blocks for them, not its free
    SOC. Returns (model, map back (x, y, z) -> the reduced model's)."""
    import copy
    import scipy.sparse as sp
    free = np.flatnonzero(np.isinf(reduced.col_lower) & np.isinf(reduced.col_upper))
    in_cone = np.zeros(reduced.n, dtype=bool)
    for cone in reduced.cones:
        in_cone[cone.index] = True
    free = free[~in_cone[free]]
    n = reduced.n
    split = copy.copy(reduced)
    A = reduced.A.tocsc()
    split.A = sp.hstack([A, -A[:, free]]).tocsr()
    split.c = np.concatenate([reduced.c, -reduced.c[free]])
    lower = reduced.col_lower.copy()
    lower[free] = 0.0
    split.col_lower = np.concatenate([lower, np.zeros(len(free))])
    split.col_upper = np.concatenate([reduced.col_upper, np.full(len(free), np.inf)])

    def back(x, y, z):
        x2 = np.array(x[:n])
        x2[free] -= x[n:]
        z2 = np.array(z[:n])
        z2[free] = 0.0
        return x2, y, z2

    return split, back


def sp_identity(n):
    import scipy.sparse as sp
    return sp.identity(n, format="csc")


def route_prefos2(args, out, auditor, sos):
    library = prefos2.Library(args.prefos2_lib)
    options = dict((key, float(value)) for key, value in
                   (item.split("=") for item in args.prefos2_options.split(",") if item))
    with prefos2.Presolver(library, sos, prefos2.Preset.IPM, options=options or None) as presolver:
        code = presolver.presolve()
        seconds = presolver.create_seconds + presolver.presolve_seconds
        if code != prefos2.Status.OK:
            return dict(error=f"prefos_presolve: {library.status_string(code)}",
                        presolve_seconds=seconds)
        reduced = presolver.reduced()
        delta = np.zeros(reduced.m)
        if args.cost_shift:
            reduced, delta = cost_shift(reduced, args.cost_shift)

        back = None
        if args.free_split:
            reduced, back = free_split(reduced)

        def recover(x, y, z, free=False):
            if back is not None:
                x, y, z = back(x, y, z)
            point = presolver.recover(x=x, y=y + delta, z=z, kind=prefos2.Recovery.PRIMAL_DUAL,
                                      tolerance=args.recover_tolerance,
                                      free_stationarity=free)
            if free:
                return point["x"], point["y"], point["free_report"]
            return point["x"], point["y"]

        recover.free_stationarity = True

        stats = {f"prefos2_{key}": presolver.stat(key)
                 for key in ("faces", "records", "rounds", "seconds")}
        stats["prefos2_options"] = args.prefos2_options
        stats["cost_shift"] = args.cost_shift
        stats["cost_shift_norm"] = float(np.linalg.norm(delta))
        return solve_reduced(args, out, "prefos2", reduced, auditor, recover, sos, seconds,
                             {"prefos2_lib_sha256": sha256(library.path), **stats})


def route_v1_bridge(args, out, auditor, sos):
    import oracles
    oracle = oracles.PreFOSv1Oracle("chainsdp", args.v1_lib)
    run = oracle.presolve(sos)
    reduced, delta = run.reduced, np.zeros(run.reduced.m)
    if args.cost_shift:
        reduced, delta = cost_shift(reduced, args.cost_shift)
    back = None
    if args.free_split:
        reduced, back = free_split(reduced)
    try:
        def recover(x, y, z):
            if back is not None:
                x, y, z = back(x, y, z)
            code, x, y, z = run.presolver.postsolve(x, y + delta, z, 1e-6)
            if code != 0:
                raise RuntimeError(f"prefos_postsolve_primal_dual: {code}")
            return x, y

        return solve_reduced(args, out, "v1-bridge", reduced, auditor, recover, sos,
                             run.seconds, dict(cost_shift=args.cost_shift,
                                               cost_shift_norm=float(np.linalg.norm(delta))))
    finally:
        run.close()


def _median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def summarize(paths):
    """A Markdown table of JSON-lines records: per model, tolerance and route the medians
    over repetitions of the times, the iterations and statuses seen, the worst audit and
    the passes, and the sizes ChainSDP solved."""
    records = [json.loads(line) for path in paths for line in Path(path).read_text().splitlines()
               if line.strip()]
    groups = {}
    for record in records:
        route = record["route"] + ("-gpu" if record.get("gpu") else "")
        groups.setdefault((record["model"], float(record["eps"]), route), []).append(record)
    order = {route: k for k, route in enumerate(ROUTES)}
    fixed = any("fix_audit_max" in record for record in records)
    lines = ["| model | eps | route | runs | rows | nnz | PSD | free | iters | status | "
             "presolve s | IPM s | postsolve s | core s | wall s | audit max | pass |"
             + (" fix audit max | fix pass | fix s |" if fixed else ""),
             "|" + "---|" * (20 if fixed else 17)]
    for (model, eps, route), group in sorted(groups.items(),
                                             key=lambda item: (item[0][0], item[0][1],
                                                               item[0][2].endswith("-gpu"),
                                                               order[item[0][2].removesuffix("-gpu")])):
        first = dict(group[0])
        if route.startswith("v1") and "reduced_nnz" not in first:
            # ChainSDP's route reports no nnz: v1-bridge maps the same reduced model.
            twin = groups.get((model, eps, route.replace("v1", "v1-bridge", 1)), [{}])[0]
            first["reduced_nnz"] = twin.get("reduced_nnz", "")
        if route.startswith("brisk"):
            # BRISK reports its reduced rows, blocks (its PSD blocks and one diagonal LP block, if
            # any) and upper-triangle triplets with the objective's; ChainSDP gets no free columns.
            first.update(reduced_nnz=first.get("reduced_triplets", ""), reduced_free=0,
                         reduced_psd_blocks=first.get("reduced_brisk_blocks"))
        psd = first.get("reduced_psd_blocks") or first.get("reduced_psd_cones")
        iters = sorted({r.get("iterations") for r in group if r.get("iterations") is not None})
        status = sorted({str(r.get("native_status")) for r in group})
        audits = [r["audit_max"] for r in group if "audit_max" in r]
        wall = [r.get("wall_seconds", 0) + (r.get("presolve_seconds") or 0)
                + (r.get("conversion_seconds") or 0) + (r.get("postsolve_seconds") or 0)
                if route.startswith(("prefos2", "v1-bridge")) else r.get("wall_seconds")
                for r in group]

        def fmt(value, digits=3):
            return "" if value is None else f"{value:.{digits}g}"

        lines.append("| " + " | ".join([
            model.replace("PushT_MF_", "").replace("_stage.npz", ""), f"{eps:g}", route,
            str(len(group)), str(first.get("reduced_rows", "")), str(first.get("reduced_nnz", "")),
            str(psd or ""), str(first.get("reduced_free", "")),
            "/".join(str(i) for i in iters), "/".join(status),
            fmt(_median(r.get("presolve_seconds") for r in group)),
            fmt(_median(r.get("solve_seconds") for r in group)),
            fmt(_median(r.get("postsolve_seconds") for r in group)),
            fmt(_median(r.get("core_seconds") for r in group)),
            fmt(_median(wall)),
            fmt(max(audits) if audits else None, 2),
            f"{sum(bool(r.get('audit_pass')) for r in group)}/{len(group)}"]
            + ([fmt(max((r["fix_audit_max"] for r in group if "fix_audit_max" in r),
                        default=None), 2),
                f"{sum(bool(r.get('fix_audit_pass')) for r in group)}/"
                f"{sum('fix_audit_max' in r for r in group)}",
                fmt(_median(r.get("fix_seconds") for r in group))] if fixed else [])) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summarize", nargs="+", metavar="JSONL",
                        help="print a Markdown table of these records and exit")
    parser.add_argument("--model")
    parser.add_argument("--chainsdp")
    parser.add_argument("--brisk-chainsdp", help="a ChainSDP built with SOS_WITH_BRISK (route brisk)")
    parser.add_argument("--gipm-tools", help="directory of original_audit.py")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jsonl", type=Path)
    parser.add_argument("--routes", default="none,v1,prefos2")
    parser.add_argument("--eps", default="1e-7")
    parser.add_argument("--iters", default="100")
    parser.add_argument("--time-limit", default="3600")
    parser.add_argument("--audit-tolerance", type=float, default=1e-6)
    parser.add_argument("--recover-tolerance", type=float, default=1e-6)
    parser.add_argument("--prefos2-lib")
    parser.add_argument("--prefos2-options", default="",
                        help="PreFOS 2 options for the prefos2 route, key=value,...")
    parser.add_argument("--v1-lib")
    parser.add_argument("--keep-files", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--gpu", action="store_true", help="ChainSDP's CUDA backend (-g)")
    parser.add_argument("--permute-rows", type=int, metavar="SEED",
                        help="prefos2 and v1-bridge: hand ChainSDP the rows in a random order")
    parser.add_argument("--permute-blocks", type=int, metavar="SEED",
                        help="prefos2 and v1-bridge: hand ChainSDP the blocks in a random order")
    parser.add_argument("--cost-shift", metavar="lsq|point:PATH",
                        help="prefos2 and v1-bridge: hand ChainSDP the equivalent cost c + A_E'delta "
                             "(cost_shift)")
    parser.add_argument("--exact-free-dual", nargs="?", const="python",
                        choices=("python", "c", "both"),
                        help="prefos2 and v1-bridge: also audit the point whose reduced free "
                             "columns' stationarity is made exact (fix_*): python "
                             "(chainsdp_bridge.exact_free_dual, the default), c (PreFOS 2's "
                             "recovery with free_stationarity; prefos2 only, v1-bridge falls back "
                             "to python) or both (C as fix_*, Python as pyfix_*, compared)")
    parser.add_argument("--free-split", action="store_true",
                        help="prefos2 and v1-bridge: hand ChainSDP each free column as a pair of "
                             "nonnegative ones (free_split), not as its free SOC")
    parser.add_argument("--checks", action="store_true",
                        help="run ChainSDP at -v 3 and record its Newton direction checks "
                             "(chk_*); times are then not comparable with -v 1")
    args = parser.parse_args()
    if args.summarize:
        print(summarize(args.summarize))
        return
    if not (args.model and args.chainsdp and args.gipm_tools and args.out):
        parser.error("--model, --chainsdp, --gipm-tools and --out are required")
    args.model = str(data_path(args.model))
    args.solve = ["-e", args.eps, "-i", args.iters, "-t", args.time_limit, "-v",
                  "3" if args.checks else "1"]
    if args.gpu:
        args.solve.append("-g")
    if args.tag:
        args.out = args.out / args.tag
    args.out.mkdir(parents=True, exist_ok=True)
    routes = args.routes.split(",")
    unknown = set(routes) - set(ROUTES)
    if unknown:
        parser.error(f"unknown routes {sorted(unknown)}")
    if "brisk" in routes and not args.brisk_chainsdp:
        parser.error("route brisk needs --brisk-chainsdp")

    auditor = Auditor(args.gipm_tools, args.model, args.audit_tolerance)
    common = dict(model=Path(args.model).name, host=socket.gethostname(), cpu=cpu_model(),
                  omp_threads=os.environ.get("OMP_NUM_THREADS"),
                  slurm_job=os.environ.get("SLURM_JOB_ID"), eps=args.eps, iters=args.iters,
                  chainsdp_sha256=sha256(args.chainsdp), tag=args.tag, gpu=args.gpu,
                  original=original_size(args.model))
    sos = None
    for route in routes:
        start = time.perf_counter()
        try:
            if route == "none":
                record = route_none(args, args.out, auditor)
            elif route == "v1":
                record = route_v1(args, args.out, auditor)
            elif route == "brisk":
                record = route_brisk(args, args.out, auditor)
            else:
                if sos is None:
                    read_start = time.perf_counter()
                    sos = read_sos_npz(args.model)
                    common["python_read_seconds"] = time.perf_counter() - read_start
                handler = route_prefos2 if route == "prefos2" else route_v1_bridge
                record = handler(args, args.out, auditor, sos)
        except Exception as error:  # record and go on with the next route
            import traceback
            record = dict(error=f"{type(error).__name__}: {error}",
                          traceback=traceback.format_exc()[-3000:])
        if args.checks:
            log = args.out / f"{route}.log"
            if log.exists():
                record.update(newton_checks(log.read_text(errors="replace")))
        record = dict(common, route=route, route_seconds=time.perf_counter() - start, **record)
        line = json.dumps(record, default=float)
        print(line, flush=True)
        if args.jsonl:
            with open(args.jsonl, "a") as stream:
                stream.write(line + "\n")


if __name__ == "__main__":
    main()
