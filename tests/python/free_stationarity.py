#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""The free columns' share of the original audit of a PreFOS 2 + ChainSDP point, and what
exact stationarity of the free columns would change.

The point is recovered as chainsdp_e2e.py's prefos2 route does (write_npz's layout,
read_solution, prefos_recover PRIMAL_DUAL, write_original_point, original_audit.py). With
lam = y (PreFOS 2's sign; write_original_point writes y_chainsdp = -y and S = c + A'y on the
blocks), the audit's complementarity splits as

    X.S = lam'(G X) = (dobj - pobj) - rdf'x + lam'rp,   rdf = F'lam - c,  rp = F x + G X - b

(the gap, the free columns' term and the primal residual's term). Variants of y:

  recovered  prefos_recover's y
  kept       y + dy, dy of least norm with F_K'(y + dy) = c_K on the original free columns
             that stay free in the reduced model (normal equations of size n_free)
  all        the same on every original free column (eliminated ones keep F'y = c)
  reduced    in the reduced model, dyr of least norm with A_f'(yr + dyr) + c_f = 0 on its free
             columns, then prefos_recover again (what a recovery option could do); z of the
             bounded columns from yr + dyr, of the PSD cones ChainSDP's
  reduced_exact_z  the same with z = -(c + A'(yr + dyr)) on every column not free

Each is written as ChainSDP's route writes a point (S recomputed from y) and audited.

    $PY tests/python/free_stationarity.py --model NON10.npz --prefos2-lib ... --gipm-tools ... \
        --point OUT/prefos2_reduced_point.npz [--options k=v,...] [--npz OUT/prefos2_reduced.npz]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainsdp_bridge as bridge  # noqa: E402
import prefos2  # noqa: E402
from chainsdp_e2e import load_original_audit  # noqa: E402
from models import data_path, read_sos_npz  # noqa: E402


def least_norm(Ft, rhs):
    """dy of least 2-norm with Ft dy = rhs (Ft: k x m, sparse), through the normal equations
    (Ft Ft') w = rhs, dy = Ft' w; a tiny diagonal shift if Ft has dependent rows."""
    Ft = sp.csr_matrix(Ft)
    N = (Ft @ Ft.T).tocsc()
    shift = 1e-14 * max(1.0, float(N.diagonal().max())) if N.shape[0] else 0.0
    if N.shape[0] == 0:
        return np.zeros(Ft.shape[1]), 0.0
    try:
        w = spla.spsolve(N, rhs)
    except Exception:
        w = spla.spsolve(N + shift * sp.identity(N.shape[0], format="csc"), rhs)
    if not np.isfinite(w).all():
        w = spla.spsolve(N + shift * sp.identity(N.shape[0], format="csc"), rhs)
    dy = Ft.T @ w
    return dy, float(np.linalg.norm(Ft @ dy - rhs))


def decompose(model, original, point):
    """The split of X.S of a written point (decompose.py)."""
    F, G, b, c = original["F"], original["G"], original["b"], original["c"]
    with np.load(point) as data:
        X, S, y = data["X"], data["s"], data["y"]
        x = data["x_lin"] if "x_lin" in data.files else np.zeros(0)
    lam = -y
    rp = F @ x + G @ X - b
    rdf = F.T @ lam - c
    pobj, dobj = float(c @ x), float(b @ lam)
    scale = 1 + abs(pobj) + abs(dobj)
    return dict(xs=float(X @ S) / scale, gap=(dobj - pobj) / scale, free=-float(rdf @ x) / scale,
                rp=float(lam @ rp) / scale, rdf_norm=float(np.linalg.norm(rdf)),
                rdf_inf=float(np.abs(rdf).max()) if rdf.size else 0.0,
                x_free_inf=float(np.abs(x).max()) if x.size else 0.0,
                rp_norm=float(np.linalg.norm(rp)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefos2-lib")
    parser.add_argument("--gipm-tools", required=True)
    parser.add_argument("--point", required=True, help="ChainSDP's solution of the reduced NPZ")
    parser.add_argument("--npz", help="the reduced NPZ ChainSDP solved (checked byte for byte)")
    parser.add_argument("--options", default="")
    parser.add_argument("--recover-tolerance", type=float, default=1e-6)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    path = str(data_path(args.model))
    sos = read_sos_npz(path)
    audit_module = load_original_audit(args.gipm_tools)
    original = audit_module.original_model(path)
    orders, n_free = bridge.sos_layout(path)
    options = dict((k, float(v)) for k, v in
                   (item.split("=") for item in args.options.split(",") if item))
    library = prefos2.Library(args.prefos2_lib)
    records = []
    with prefos2.Presolver(library, sos, prefos2.Preset.IPM, options=options or None) as pre, \
            tempfile.TemporaryDirectory() as tmp:
        if pre.presolve() != prefos2.Status.OK:
            raise RuntimeError("presolve failed")
        reduced = pre.reduced()
        npz = Path(tmp) / "reduced.npz"
        layout = bridge.write_npz(reduced, npz)
        same = None
        if args.npz:
            digest = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (npz, args.npz)]
            same = digest[0] == digest[1]
        xr, yr, zr = bridge.read_solution(layout, args.point)
        columns, _ = pre.reduced_indices()
        free_red = np.flatnonzero(layout.kind == bridge.FREE)
        kept = columns[free_red]
        kept_orig_free = kept[kept < n_free]

        def recover(y_red, exact_z=False):
            z = np.array(zr)
            kinds = layout.kind != bridge.FREE if exact_z else layout.kind >= bridge.LOWER
            z[kinds] = -(layout.c + layout.A.T @ y_red)[kinds]
            point = pre.recover(x=xr, y=y_red, z=z, kind=prefos2.Recovery.PRIMAL_DUAL,
                                tolerance=args.recover_tolerance)
            return point["x"], point["y"]

        def evaluate(name, x, y, extra=None):
            target = Path(tmp) / f"{name}.npz"
            bridge.write_original_point(target, sos, orders, n_free, x, y)
            result = audit_module.evaluate_original(original, str(target), 1 << 28)
            canonical = result["canonical"]
            record = dict(variant=name, audit_max=max(canonical.values()),
                          audit_pass=bool(audit_module.passed(canonical, 1e-6)),
                          dual_min_eig=result["dual_min_eig"],
                          **{k.replace("relative_", ""): v for k, v in canonical.items()},
                          **decompose(sos, original, target), **(extra or {}))
            records.append(record)
            print(json.dumps(record), flush=True)

        x, y = recover(yr)
        common = dict(model=Path(path).name, options=args.options, npz_identical=same,
                      reduced_free=int(len(free_red)), kept_original_free=int(len(kept_orig_free)),
                      cs=layout.cs, bs=layout.bs)
        print(json.dumps(common), flush=True)
        evaluate("recovered", x, y)

        F = original["F"]  # rows x original free columns; lam = y
        c = original["c"]
        rdf = F.T @ y - c
        Ft = F.T.tocsr()
        dy, res = least_norm(Ft[kept_orig_free], -rdf[kept_orig_free])
        evaluate("kept", x, y + dy, dict(dy_norm=float(np.linalg.norm(dy)), solve_residual=res))
        dy, res = least_norm(Ft, -rdf)
        evaluate("all", x, y + dy, dict(dy_norm=float(np.linalg.norm(dy)), solve_residual=res))

        # Reduced space: the reduced free columns' stationarity c_f + A_f'y = 0 made exact.
        A = reduced.A.tocsc()
        Af_t = A[:, free_red].T.tocsr()
        r_red = reduced.c[free_red] + Af_t @ yr
        dyr, res = least_norm(Af_t, -r_red)
        extra = dict(dy_norm=float(np.linalg.norm(dyr)), solve_residual=res,
                     reduced_rdf_norm=float(np.linalg.norm(r_red)))
        x2, y2 = recover(yr + dyr)
        evaluate("reduced", x2, y2, extra)
        x2, y2 = recover(yr + dyr, exact_z=True)
        evaluate("reduced_exact_z", x2, y2, extra)
    if args.json:
        with open(args.json, "a") as stream:
            for record in records:
                stream.write(json.dumps(dict(common, **record)) + "\n")


if __name__ == "__main__":
    main()
