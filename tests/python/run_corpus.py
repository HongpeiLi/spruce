#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Run presolvers over a list of models and record sizes, times and correctness.

For each model: the original size, the direct solve (presolver 'none', the
reference), and for each presolver the reduced size, the presolve time, the agreement of
the recovered objective with the reference, and the audit of the recovered point on the
original model (oracles.run_pipeline). With --optima, the recovered objective is compared
with the model's known (official) optimum where the file has one, and the record keeps the
direct solve's deviation from it. One JSON record per (model, presolver) goes to
--out; a Markdown summary goes to --summary and stdout. Sizes count nnz(A) and nnz(Q)
(upper triangle) and are ranked by their sum. LPs are solved with HiGHS; models with a
quadratic objective with Clarabel (--qp-solver clarabel, the default) or HiGHS.

Each model runs in a child process with a wall-clock limit (--model-timeout), so a hang
or a crash inside a C library is recorded (outcome 'timeout' or 'crash') and the run goes
on with the remaining presolvers in a fresh child. PreFOS 2 records say 'unavailable'
until its library exports the API.

Examples:
    python run_corpus.py --list corpus_smoke.txt --out /scratch/$USER/smoke.jsonl
    python run_corpus.py --list corpus_regression.txt --shard-index 3 --shard-count 8 ...
    python run_corpus.py --list corpus_qp_mm.txt --optima optima_mm.txt ...
    python run_corpus.py --summarize results-*.jsonl
    python run_corpus.py --summarize results-*.jsonl --compare v1-ipm:prefos2-ipm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MARK = "@@PREFOS-HARNESS@@ "
DEFAULT_PRESOLVERS = "none,pslp,v1-ipm,v1-fo,prefos2-ipm,prefos2-fo"


def _json_default(value):
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    return str(value)


def _clean(value):
    """JSON has no NaN or infinity; write them as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def emit(payload):
    print(MARK + json.dumps(_clean(payload), default=_json_default), flush=True)


# ---- worker ---------------------------------------------------------------------------


def worker(args):
    from models import load_mps
    from oracles import make_oracle, run_pipeline

    start = time.perf_counter()
    model = load_mps(args.model)
    load_seconds = time.perf_counter() - start
    reference = json.loads(args.reference_json) if args.reference_json else None
    solve_options = {"time_limit": args.solve_time_limit, "threads": args.threads,
                     "qp_solver": args.qp_solver,
                     "clarabel_tolerance": args.clarabel_tolerance}
    if args.highs_solver:
        solve_options["solver"] = args.highs_solver
    for name in args.presolvers.split(","):
        emit({"event": "begin", "presolver": name})
        oracle = make_oracle(name, args.pslp_lib, args.v1_lib, args.prefos2_lib,
                             args.v1_tolerance, args.prefos2_tolerance)
        record = run_pipeline(oracle, model, reference, solve_options, args.objective_tolerance,
                              args.audit_tolerance, args.optimum)
        record.update(model_path=str(args.model), load_seconds=load_seconds,
                      integer_markers_dropped=model.n_integer,
                      objective_sign=model.objective_sign)
        emit({"event": "record", "record": record})
        if name == "none":
            reference = {"status": record.get("reference_status"),
                         "objective": record.get("reference_objective")}
    return 0


# ---- driver -----------------------------------------------------------------------------


def _worker_command(args, model, presolvers, reference, optimum=None):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--model", str(model),
               "--presolvers", ",".join(presolvers), "--threads", str(args.threads),
               "--qp-solver", args.qp_solver,
               "--clarabel-tolerance", repr(args.clarabel_tolerance),
               "--objective-tolerance", repr(args.objective_tolerance),
               "--audit-tolerance", repr(args.audit_tolerance),
               "--v1-tolerance", repr(args.v1_tolerance),
               "--prefos2-tolerance", repr(args.prefos2_tolerance)]
    if args.solve_time_limit is not None:
        command += ["--solve-time-limit", repr(args.solve_time_limit)]
    for flag, value in (("--pslp-lib", args.pslp_lib), ("--v1-lib", args.v1_lib),
                        ("--prefos2-lib", args.prefos2_lib), ("--highs-solver", args.highs_solver)):
        if value:
            command += [flag, value]
    if reference is not None:
        command += ["--reference-json", json.dumps(_clean(reference))]
    if optimum is not None:
        command += ["--optimum", repr(optimum)]
    return command


def _parse(text):
    events = []
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    for line in (text or "").splitlines():
        if line.startswith(MARK):
            try:
                events.append(json.loads(line[len(MARK):]))
            except json.JSONDecodeError:
                pass  # a line cut by a kill
    return events


def _tail(text, lines=15):
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    return "\n".join((text or "").strip().splitlines()[-lines:])


def run_model(args, model_path, presolvers, write, optima=None):
    """Run one model through the presolvers in child processes; write each record.
    ``optima`` maps model names to known optimal objectives (read_optima)."""
    from models import model_name

    name = model_name(model_path)  # as load_mps names the model
    optimum = (optima or {}).get(name)
    remaining = list(presolvers)
    reference = None
    while remaining:
        command = _worker_command(args, model_path, remaining, reference, optimum)
        timed_out = False
        start = time.perf_counter()
        try:
            process = subprocess.run(command, capture_output=True, timeout=args.model_timeout)
            stdout, stderr, code = process.stdout, process.stderr, process.returncode
        except subprocess.TimeoutExpired as expired:
            stdout, stderr, code, timed_out = expired.stdout, expired.stderr, None, True
        elapsed = time.perf_counter() - start
        current = None
        for event in _parse(stdout):
            if event.get("event") == "begin":
                current = event["presolver"]
            elif event.get("event") == "record":
                record = event["record"]
                write(record)
                if record["presolver"] == "none":
                    reference = {"status": record.get("reference_status"),
                                 "objective": record.get("reference_objective")}
                if record["presolver"] in remaining:
                    remaining.remove(record["presolver"])
                current = None
        if not remaining:
            break
        failed = current or remaining[0]
        base = {"model": name, "presolver": failed, "model_path": str(model_path)}
        if reference:
            base.update(reference_status=reference.get("status"),
                        reference_objective=reference.get("objective"))
        if timed_out:
            write({**base, "outcome": "timeout",
                   "error": f"no result within {args.model_timeout:.0f} s (child killed)",
                   "stderr_tail": _tail(stderr)})
        elif code != 0:
            write({**base, "outcome": "crash", "error": f"child exited with {code}",
                   "stderr_tail": _tail(stderr), "child_seconds": elapsed})
        else:
            write({**base, "outcome": "error", "error": "child ended without a record",
                   "stderr_tail": _tail(stderr)})
        remaining.remove(failed)
        if failed == "none":  # without a model or reference the rest cannot run
            for other in list(remaining):
                write({**base, "presolver": other, "outcome": "error",
                       "error": "skipped: the model could not be loaded or solved"})
            break


# ---- summary ----------------------------------------------------------------------------


def _fmt(value, spec):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return format(value, spec)


def _total(record, prefix=""):
    """nnz(A) + nnz(Q) of a record (``prefix`` 'reduced_' for the reduced model); records
    written before nnz_q was recorded count nnz(A) only."""
    total = record.get(f"{prefix}nnz_total")
    if total is None and record.get(f"{prefix}nnz") is not None:
        total = record[f"{prefix}nnz"] + (record.get(f"{prefix}nnz_q") or 0)
    return total


def _size(record, prefix=""):
    """rows x cols (nnz(A)), or (nnz(A)+nnz(Q)) when the original model has a Q."""
    rows, cols, nnz = (record.get(f"{prefix}rows"), record.get(f"{prefix}cols"),
                       record.get(f"{prefix}nnz"))
    if rows is None:
        return "-"
    if record.get("nnz_q"):
        return f"{rows}x{cols} ({nnz}+{record.get(f'{prefix}nnz_q', '?')})"
    return f"{rows}x{cols} ({nnz})"


def _group(records):
    by_model, order = {}, []
    for record in records:
        key = record["model"]
        if key not in by_model:
            by_model[key] = {}
            order.append(key)
        by_model[key][record["presolver"]] = record
    return by_model, order


def summarize(records, presolvers=None):
    """Markdown: one row per model (sizes, times, objective agreement, audit), then one
    aggregate row per presolver. Size ratios are of nnz(A) + nnz(Q)."""
    by_model, order = _group(records)
    if presolvers is None:
        presolvers = []
        for record in records:
            if record["presolver"] not in presolvers:
                presolvers.append(record["presolver"])
    shown = [p for p in presolvers if p != "none"]
    header = ["model", "original", "ref objective", "direct audit"]
    for p in shown:
        header += [f"{p} reduced", f"{p} time s", f"{p} dobj", f"{p} audit", f"{p}"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for key in order:
        group = by_model[key]
        ref = group.get("none", {})
        anyrec = next(iter(group.values()))
        row = [key, _size(anyrec), _fmt(ref.get("reference_objective"), ".10g"),
               _fmt(ref.get("audit_max_measure"), ".1e")]
        for p in shown:
            r = group.get(p)
            if r is None:
                row += ["", "", "", "", ""]
                continue
            row += [_size(r, "reduced_"), _fmt(r.get("presolve_seconds"), ".3f"),
                    _fmt(r.get("objective_rel_diff"), ".1e"),
                    _fmt(r.get("audit_max_measure"), ".1e"), r.get("outcome", "?")]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "| presolver | pass | fail | inaccurate | error | unsolved | timeout/crash | "
              "unavailable | mean reduced/original nnz(A+Q) | total reduced/original nnz(A+Q) | "
              "total presolve s | max audit | max dobj |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in presolvers:
        recs = [g[p] for g in by_model.values() if p in g]
        count = lambda *names: sum(1 for r in recs if r.get("outcome") in names)
        sized = [r for r in recs if _total(r, "reduced_") is not None and _total(r)]
        mean_ratio = (sum(_total(r, "reduced_") / _total(r) for r in sized) / len(sized)
                      if sized else None)
        total_ratio = (sum(_total(r, "reduced_") for r in sized) / sum(_total(r) for r in sized)
                       if sized else None)
        times = [r["presolve_seconds"] for r in recs if r.get("presolve_seconds") is not None]
        audits = [r["audit_max_measure"] for r in recs if r.get("audit_max_measure") is not None]
        dobj = [r["objective_rel_diff"] for r in recs if r.get("objective_rel_diff") is not None]
        lines.append("| " + " | ".join([
            p, str(count("pass")), str(count("fail")), str(count("inaccurate")),
            str(count("error")),
            str(count("unsolved")), str(count("timeout", "crash")), str(count("unavailable")),
            _fmt(mean_ratio, ".3f"), _fmt(total_ratio, ".3f"),
            _fmt(sum(times) if times else None, ".2f"),
            _fmt(max(audits) if audits else None, ".1e"),
            _fmt(max(dobj) if dobj else None, ".1e")]) + " |")
    off = []
    for key in order:
        ref = by_model[key].get("none", {})
        deviation = ref.get("reference_official_rel_diff")
        if deviation is not None and not deviation <= ref.get("objective_tolerance", 1e-6):
            off.append(f"{key} ({deviation:.1e})")
    if off:
        lines += ["", "Direct solves off the official optimum (objective_basis 'official' "
                  f"judges the others against it): {', '.join(off)}."]
    return "\n".join(lines) + "\n"


def compare(records, base, other):
    """Markdown comparison of two presolvers' reduced sizes per model: rows, cols, nnz(A),
    nnz(Q), their total, outcome and presolve time, and other's total minus base's. Ends
    with the models where ``other`` is larger in total (the M2 acceptance asks for none)."""
    by_model, order = _group(records)
    header = ["model", "original rows", "cols", "nnz(A)", "nnz(Q)", "total"]
    for p in (base, other):
        header += [f"{p} rows", "cols", "nnz(A)", "nnz(Q)", "total", "outcome", "time s"]
    header.append(f"{other} - {base} total")
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    smaller = equal = larger = 0
    larger_models = []
    for key in order:
        group = by_model[key]
        if base not in group and other not in group:
            continue
        anyrec = next(iter(group.values()))
        row = [key] + [_fmt(anyrec.get(k), "d") for k in ("rows", "cols", "nnz", "nnz_q")]
        row.append(_fmt(_total(anyrec), "d"))
        totals = []
        for p in (base, other):
            r = group.get(p, {})
            total = _total(r, "reduced_")
            totals.append(total)
            row += [_fmt(r.get(f"reduced_{k}"), "d") for k in ("rows", "cols", "nnz", "nnz_q")]
            row += [_fmt(total, "d"), r.get("outcome", "-"),
                    _fmt(r.get("presolve_seconds"), ".3f")]
        if None in totals:
            row.append("-")
        else:
            difference = totals[1] - totals[0]
            row.append(f"{difference:+d}")
            if difference < 0:
                smaller += 1
            elif difference == 0:
                equal += 1
            else:
                larger += 1
                larger_models.append(f"{key} ({difference:+d})")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", f"{other} against {base}, total nnz(A)+nnz(Q): smaller on {smaller}, "
              f"equal on {equal}, larger on {larger} models."]
    if larger_models:
        lines.append(f"Larger: {', '.join(larger_models)}.")
    return "\n".join(lines) + "\n"


def read_records(paths):
    records = []
    for path in paths:
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


# ---- main --------------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="append", default=[], help="corpus list file(s)")
    parser.add_argument("--models", nargs="*", default=[], help="model paths")
    parser.add_argument("--presolvers", default=DEFAULT_PRESOLVERS,
                        help=f"comma-separated (default {DEFAULT_PRESOLVERS}; "
                        "pslp-relax is PSLP with relax_bounds)")
    parser.add_argument("--out", help="JSON lines output (default: stdout only)")
    parser.add_argument("--append", action="store_true", help="append to --out")
    parser.add_argument("--summary", help="write the Markdown summary here too")
    parser.add_argument("--summarize", nargs="+", metavar="JSONL",
                        help="only print the summary of existing results")
    parser.add_argument("--compare", action="append", default=[], metavar="BASE:OTHER",
                        help="also print a size comparison of two presolvers, e.g. "
                        "v1-ipm:prefos2-ipm (repeatable)")
    parser.add_argument("--solve-time-limit", type=float, default=600.0,
                        help="HiGHS time limit per solve, seconds")
    parser.add_argument("--model-timeout", type=float, default=3600.0,
                        help="wall-clock limit per child process, seconds")
    parser.add_argument("--threads", type=int, default=1, help="HiGHS threads")
    parser.add_argument("--highs-solver", help="HiGHS 'solver' option (default: choose)")
    parser.add_argument("--qp-solver", choices=("clarabel", "highs"), default="clarabel",
                        help="solver for models with a quadratic objective (default "
                        "clarabel; LPs always go to HiGHS)")
    parser.add_argument("--clarabel-tolerance", type=float, default=1e-12,
                        help="Clarabel's gap and feasibility tolerances in its first attempt "
                        "(solve.solve_clarabel_qp)")
    parser.add_argument("--objective-tolerance", type=float, default=1e-6)
    parser.add_argument("--audit-tolerance", type=float, default=1e-6)
    parser.add_argument("--optima", action="append", default=[], metavar="FILE",
                        help="known optimal objectives, NAME VALUE per line (repeatable; "
                        "optima_mm.txt: the official Maros-Meszaros values); the objective "
                        "check uses them where they exist")
    parser.add_argument("--v1-tolerance", type=float, default=1e-6,
                        help="tolerance passed to v1 primal-dual postsolve")
    parser.add_argument("--prefos2-tolerance", type=float, default=1e-7,
                        help="PreFOSRequest.tolerance for PreFOS 2 recovery")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--pslp-lib")
    parser.add_argument("--v1-lib")
    parser.add_argument("--prefos2-lib")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--reference-json", help=argparse.SUPPRESS)
    parser.add_argument("--optimum", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        return worker(args)
    comparisons = []
    for pair in args.compare:
        if pair.count(":") != 1:
            parser.error(f"--compare takes BASE:OTHER, not {pair!r}")
        comparisons.append(tuple(pair.split(":")))
    if args.summarize:
        records = read_records(args.summarize)
        print(summarize(records), end="")
        for base, other in comparisons:
            print("\n" + compare(records, base, other), end="")
        return 0

    from models import read_model_list, read_optima

    optima = {}
    for optima_file in args.optima:
        for name, value in read_optima(optima_file).items():
            if name in optima and optima[name] != value:
                parser.error(f"{name} has two optima: {optima[name]!r} and {value!r}")
            optima[name] = value
    paths = [Path(p) for p in args.models]
    for list_file in args.list:
        paths += read_model_list(list_file)
    if not paths:
        parser.error("no models: give --list or --models")
    paths = paths[args.shard_index::args.shard_count]
    presolvers = [p for p in args.presolvers.split(",") if p]
    presolvers = ["none"] + [p for p in presolvers if p != "none"]

    records = []
    out = open(args.out, "a" if args.append else "w") if args.out else None
    if out:
        meta = {"host": socket.gethostname(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "python": sys.executable, "presolvers": presolvers, "models": [str(p) for p in paths],
                "argv": sys.argv, "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "optima": [str(Path(p).resolve()) for p in args.optima]}
        Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=1))

    def write(record):
        record = _clean(record)
        records.append(record)
        if out:
            out.write(json.dumps(record, default=_json_default) + "\n")
            out.flush()
        bits = [record["model"], record["presolver"], record.get("outcome", "?")]
        if record.get("reduced_nnz") is not None:
            bits.append(f"{record.get('reduced_rows')}x{record.get('reduced_cols')}"
                        f" nnz {record.get('reduced_nnz')}")
            if record.get("nnz_q"):
                bits.append(f"nnz(Q) {record.get('reduced_nnz_q')}")
        if record.get("presolve_seconds") is not None:
            bits.append(f"{record['presolve_seconds']:.3f}s")
        if record.get("audit_max_measure") is not None:
            bits.append(f"audit {record['audit_max_measure']:.1e}")
        if record.get("error"):
            bits.append(str(record["error"])[:120])
        print("  ".join(bits), file=sys.stderr, flush=True)

    for index, path in enumerate(paths):
        print(f"[{index + 1}/{len(paths)}] {path}", file=sys.stderr, flush=True)
        run_model(args, path, presolvers, write, optima)
    if out:
        out.close()
    summary = summarize(records, presolvers)
    for base, other in comparisons:
        summary += "\n" + compare(records, base, other)
    if args.summary:
        Path(args.summary).write_text(summary)
    print(summary, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
