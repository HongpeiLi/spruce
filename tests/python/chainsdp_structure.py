#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Structure of the problem ChainSDP solves after a presolve, as the bridge writes it.

For each reduction (v1 as ChainSDP configures it, or PreFOS 2's IPM preset with options) the
reduced model is mapped by chainsdp_bridge.write_npz and the written arrays are measured:
row norms before equilibration, coefficient spread within rows, free columns, bounded and
inequality slacks, PSD block orders, rows per block, cs and bs, and where the cost lies.

    $PY tests/python/chainsdp_structure.py --model MF30.npz --v1-lib ... --prefos2-lib ... \
        --variant v1 --variant p2 --variant p2:elimination_fill=0 [--json out.jsonl]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainsdp_bridge as bridge  # noqa: E402
import prefos2  # noqa: E402
from models import data_path, read_sos_npz  # noqa: E402

SQRT2 = math.sqrt(2.0)


def quantiles(values, qs=(0.5, 0.9, 0.99, 1.0)):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [None] * len(qs)
    return [float(np.quantile(values, q)) for q in qs]


def measure(npz, layout):
    """Measures of a written ChainSDP NPZ (and its layout)."""
    with np.load(npz, allow_pickle=False) as data:
        A = np.asarray(data["A"]).reshape(-1, 5)
        a = np.asarray(data["a"]).reshape(-1, 3) if "a" in data.files else np.zeros((0, 3))
        C = np.asarray(data["C"]).reshape(-1, 4)
        b = np.asarray(data["b"]).ravel()
        c = np.asarray(data["c"]).ravel() if "c" in data.files else np.zeros(0)
        orders = np.asarray(data["tI_size"]).ravel().astype(np.int64)
    rows = len(b)
    row = np.concatenate([A[:, 0], a[:, 0]]).astype(np.int64)
    svec = np.where(A[:, 2] != A[:, 3], A[:, 4] * SQRT2, A[:, 4])
    mag = np.abs(np.concatenate([svec, a[:, 2]]))
    keep = mag > 0
    row, mag = row[keep], mag[keep]
    big = np.full(rows, 0.0)
    small = np.full(rows, np.inf)
    np.maximum.at(big, row, mag)
    np.minimum.at(small, row, mag)
    count = np.bincount(row, minlength=rows)
    spread = np.where(count > 0, big / np.where(np.isfinite(small), small, 1.0), 1.0)
    norm = 1.0 / layout.row_scale
    norm_rel = norm / np.median(norm)
    out = dict(rows=rows, m=layout.m, extra_rows=rows - layout.m, nnz=int(keep.sum()),
               bs=layout.bs, cs=layout.cs)
    out["row_norm_q50_q90_q99_max"] = quantiles(norm)
    out["row_norm_min"] = float(norm.min())
    out["row_norm_spread"] = float(norm.max() / norm.min())
    out["rows_norm_off_1e2"] = int(np.sum((norm_rel > 1e2) | (norm_rel < 1e-2)))
    out["row_coef_spread_q50_q90_q99_max"] = quantiles(spread)
    out["rows_coef_spread_gt_1e2"] = int(np.sum(spread > 1e2))
    out["rows_coef_spread_gt_1e4"] = int(np.sum(spread > 1e4))
    out["rows_coef_spread_gt_1e6"] = int(np.sum(spread > 1e6))
    out["row_len_q50_q99_max"] = quantiles(count, (0.5, 0.99, 1.0))

    # Free columns: ChainSDP's SOC of length n_free + 1.
    n_free = layout.n_free
    out["free"] = n_free
    out["free_soc_len"] = n_free + 1 if n_free else 0
    out["free_nnz"] = len(a)
    if n_free:
        fcol = a[:, 1].astype(np.int64)
        fnorm = np.sqrt(np.bincount(fcol, weights=a[:, 2] ** 2, minlength=n_free))
        out["free_col_norm_q50_max_min"] = [float(np.median(fnorm)), float(fnorm.max()),
                                            float(fnorm.min())]
        out["free_col_len_q50_max"] = quantiles(np.bincount(fcol, minlength=n_free), (0.5, 1.0))
        out["rows_with_free"] = int(len(np.unique(a[:, 0])))
        out["rows_free_only"] = int(np.sum(np.bincount(a[:, 0].astype(np.int64), minlength=rows)
                                           == count))
    out["kinds"] = layout.meta["kinds"]
    out["inequality_rows"] = layout.meta["inequality_rows"]
    out["ranged_rows"] = layout.meta["ranged_rows"]
    out["boxed_rows"] = int(layout.meta["kinds"]["boxed"])

    # Blocks.
    psd = orders >= 2
    out["blocks"] = len(orders)
    out["scalar_blocks"] = int(np.sum(~psd))
    out["psd_blocks"] = int(psd.sum())
    hist = np.bincount(orders[psd]) if psd.any() else np.zeros(0)
    out["psd_orders"] = {int(k): int(v) for k, v in enumerate(hist) if v}
    out["psd_svec_dim"] = int(np.sum(orders[psd] * (orders[psd] + 1) // 2))
    out["psd_order_sq_sum"] = int(np.sum(orders[psd] ** 2))
    out["psd_order_cube_sum"] = int(np.sum(orders[psd] ** 3))
    blk = A[:, 1].astype(np.int64)
    pairs = np.unique(np.column_stack([blk, A[:, 0].astype(np.int64)]), axis=0)
    rows_per_block = np.bincount(pairs[:, 0], minlength=len(orders))
    out["rows_per_psd_block_mean_q99_max"] = (
        [float(rows_per_block[psd].mean())] + quantiles(rows_per_block[psd], (0.99, 1.0))
        if psd.any() else None)
    out["rows_per_scalar_block_mean_max"] = (
        [float(rows_per_block[~psd].mean()), int(rows_per_block[~psd].max())]
        if (~psd).any() else None)
    blocks_per_row = np.bincount(pairs[:, 1], minlength=rows)
    out["psd_blocks_per_row_mean_q99_max"] = [float(blocks_per_row.mean())] + quantiles(
        blocks_per_row, (0.99, 1.0))
    # Schur sparsity estimate: sum over blocks of (rows touching it)^2.
    out["schur_pairs_est"] = int(np.sum(rows_per_block.astype(np.float64) ** 2))

    # Cost.
    cblk = C[:, 0].astype(np.int64)
    cval = np.where(C[:, 1] != C[:, 2], C[:, 3] * SQRT2, C[:, 3])
    on_psd = psd[cblk]
    out["cost_norm2_free_psd_scalar"] = [float(np.sum(c ** 2)), float(np.sum(cval[on_psd] ** 2)),
                                         float(np.sum(cval[~on_psd] ** 2))]
    out["cost_nnz_free_psd_scalar"] = [int(np.sum(c != 0)), int(np.sum(on_psd & (cval != 0))),
                                       int(np.sum(~on_psd & (cval != 0)))]
    out["cost_psd_blocks"] = int(len(np.unique(cblk[on_psd & (cval != 0)])))
    out["cost_psd_offdiag_nnz"] = int(np.sum(on_psd & (C[:, 1] != C[:, 2]) & (cval != 0)))
    allc = np.abs(np.concatenate([c[c != 0], cval[cval != 0]]))
    out["cost_abs_min_max"] = [float(allc.min()), float(allc.max())] if allc.size else None
    out["b_norm"] = float(np.linalg.norm(b))
    return out


def reduce(variant, sos, args):
    """(reduced Model, presolve seconds, extra) of a variant: 'v1' or 'p2[:k=v,...]'."""
    if variant == "v1":
        import oracles
        run = oracles.PreFOSv1Oracle("chainsdp", args.v1_lib).presolve(sos)
        return run.reduced, run.seconds, {}, run
    name, _, spec = variant.partition(":")
    if name != "p2":
        raise ValueError(variant)
    options = dict((k, float(v)) for k, v in (item.split("=") for item in spec.split(",") if item))
    library = prefos2.Library(args.prefos2_lib)
    pre = prefos2.Presolver(library, sos, prefos2.Preset.IPM, options=options or None)
    code = pre.presolve()
    if code != prefos2.Status.OK:
        raise RuntimeError(library.status_string(code))
    stats = {k: pre.stat(k) for k in ("faces", "records", "rounds")}
    return pre.reduced(), pre.create_seconds + pre.presolve_seconds, stats, pre


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--v1-lib")
    parser.add_argument("--prefos2-lib")
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--write-dir", type=Path, help="keep the written NPZ files here")
    args = parser.parse_args()
    path = str(data_path(args.model))
    sos = read_sos_npz(path)
    for variant in args.variant:
        start = time.perf_counter()
        reduced, seconds, stats, handle = reduce(variant, sos, args)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "reduced.npz"
            if args.write_dir:
                args.write_dir.mkdir(parents=True, exist_ok=True)
                target = args.write_dir / (Path(path).stem + "__" + variant.replace(":", "_")
                                           .replace(",", "_") + ".npz")
            layout = bridge.write_npz(reduced, target)
            record = dict(model=Path(path).name, variant=variant, presolve_seconds=seconds,
                          reduced_rows=int(reduced.m), reduced_cols=int(reduced.n),
                          reduced_nnz=int(reduced.A.nnz), **stats, **measure(target, layout))
        record["seconds"] = time.perf_counter() - start
        line = json.dumps(record)
        print(line, flush=True)
        if args.json:
            with open(args.json, "a") as stream:
                stream.write(line + "\n")
        if hasattr(handle, "close"):
            handle.close()


if __name__ == "__main__":
    main()
