#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""ChainSDP at -v 3 on written files, each in its own order and in random row orders: the
iterations and the Newton checks (chainsdp_e2e.newton_checks) per file and order.

    $PY tests/python/chainsdp_checks.py --chainsdp BIN --eps 1e-8 --orders none,r1,r2 \
        --jsonl OUT.jsonl FILE.npz ...
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chainsdp_bridge as bridge  # noqa: E402
from chainsdp_e2e import newton_checks, point_scalars, run_chainsdp  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--chainsdp", required=True)
    parser.add_argument("--eps", default="1e-8")
    parser.add_argument("--orders", default="none")
    parser.add_argument("--jsonl", type=Path)
    args = parser.parse_args()
    for path in args.files:
        for order in args.orders.split(","):
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "in.npz"
                shutil.copy(path, target)
                if order.startswith("r"):
                    bridge.permute_npz(target, row_seed=int(order[1:]))
                elif order.startswith("b"):
                    bridge.permute_npz(target, block_seed=int(order[1:]))
                solution = Path(tmp) / "out.npz"
                code, wall, log = run_chainsdp([args.chainsdp, "-f", target, "-e", args.eps,
                                                "-i", "100", "-t", "3600", "-v", "3", "-o",
                                                solution], Path(tmp) / "log")
                record = dict(file=Path(path).name, order=order, eps=args.eps, exit=code,
                              wall=wall)
                if code == 0 and solution.exists():
                    scalars = point_scalars(solution)
                    record.update(iterations=scalars.get("iters"), status=scalars.get("status"))
                record.update(newton_checks(log))
            line = json.dumps(record)
            print(line[:300], flush=True)
            if args.jsonl:
                with open(args.jsonl, "a") as stream:
                    stream.write(line + "\n")


if __name__ == "__main__":
    main()
