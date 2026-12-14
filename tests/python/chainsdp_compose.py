#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Write ChainSDP files of composed reductions, to locate what in a reduction ChainSDP's
late Newton steps react to (no recovery: the files are for chainsdp -v 3 and its checks).

A variant is a chain of stages joined by '+': 'v1' (v1 as ChainSDP configures it) or
'p2[:k=v,...]' (PreFOS 2's IPM preset); 'v1+p2' runs PreFOS 2 on v1's reduced model.

    $PY tests/python/chainsdp_compose.py --model MF30.npz --v1-lib ... --prefos2-lib ... \
        --variant v1+p2 --variant p2+v1 --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainsdp_bridge as bridge  # noqa: E402
from chainsdp_structure import measure  # noqa: E402
import oracles  # noqa: E402
import prefos2  # noqa: E402
from models import data_path, read_sos_npz  # noqa: E402


def stage(spec, model, args, keep):
    if spec == "v1":
        run = oracles.PreFOSv1Oracle("chainsdp", args.v1_lib).presolve(model)
        keep.append(run)
        return run.reduced
    name, _, opts = spec.partition(":")
    if name != "p2":
        raise ValueError(spec)
    options = dict((k, float(v)) for k, v in (item.split("=") for item in opts.split(",") if item))
    pre = prefos2.Presolver(prefos2.Library(args.prefos2_lib), model, prefos2.Preset.IPM,
                            options=options or None)
    keep.append(pre)
    if pre.presolve() != prefos2.Status.OK:
        raise RuntimeError(f"{spec}: presolve failed")
    return pre.reduced()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--v1-lib")
    parser.add_argument("--prefos2-lib")
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = str(data_path(args.model))
    sos = read_sos_npz(path)
    args.out.mkdir(parents=True, exist_ok=True)
    for variant in args.variant:
        keep = []
        model = sos
        for spec in variant.split("+"):
            model = stage(spec, model, args, keep)
        target = args.out / (variant.replace(":", "_").replace(",", "_").replace("+", "__") + ".npz")
        layout = bridge.write_npz(model, target)
        print(json.dumps(dict(variant=variant, file=str(target), **measure(target, layout))),
              flush=True)
        for handle in keep:
            handle.close()


if __name__ == "__main__":
    main()
