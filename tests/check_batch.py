#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""The limits that keep the batch stage (src/batch) and its engines (src/engine) small and apart:
the stage takes no memory and starts no thread by itself, its thresholds are options, a device is
known to the file of its engine alone, and the passes and lines stay few enough to be read."""

import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
DEVICE = SRC / "engine" / "engine_cuda.cu"
MOST_SWEEPS, MOST_PASSES, MOST_LINES, MOST_DEVICE_LINES = 12, 30, 2500, 500


def code(path):
    """The text of a source file without its comments."""
    text = path.read_text(encoding="utf-8")
    return re.sub(r"/\*.*?\*/|//[^\n]*", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)


def main():
    wrong = []
    batch = sorted((SRC / "batch").glob("*.[ch]"))
    for path in batch:
        for number, line in enumerate(code(path).splitlines(), 1):
            where = f"{path.relative_to(SRC.parent)}:{number}"
            if re.search(r"\b(malloc|calloc|realloc|pthread\w*|sp_pool_\w+)\s*\(", line):
                wrong.append(f"{where}: memory or threads outside of the engine")
            if re.search(r"\b\d+\.?\d*[eE][-+]?\d+\b", line):
                wrong.append(f"{where}: a threshold that is not an option")
    for path in sorted(SRC.rglob("*.[ch]*")):
        if path != DEVICE and re.search(r"\bcub?::|\bcuda[A-Z]\w*\s*\(|<cuda|<cub", code(path)):
            wrong.append(f"{path.relative_to(SRC.parent)}: a device outside of its engine")
    bodies = code(SRC / "batch" / "bodies.h").replace("\\\n", " ")
    passes = {name: len(re.findall(r"\bX\(\w+\)", row)) for name, row in
              re.findall(r"#define (SP_(?:EACHES|SWEEPS|LISTS|PACKINGS))\(X\)([^\n]*)", bodies)}
    if len(passes) != 4 or not all(passes.values()):
        wrong.append(f"the lists of passes in bodies.h cannot be read: {passes}")
    elif passes["SP_SWEEPS"] > MOST_SWEEPS or sum(passes.values()) > MOST_PASSES:
        wrong.append(f"too many passes: {passes}")
    lines = sum(len(path.read_text(encoding="utf-8").splitlines()) for path in batch)
    if lines > MOST_LINES:
        wrong.append(f"src/batch has {lines} lines, more than {MOST_LINES}")
    if DEVICE.exists() and len(DEVICE.read_text(encoding="utf-8").splitlines()) > MOST_DEVICE_LINES:
        wrong.append(f"{DEVICE.name} has more than {MOST_DEVICE_LINES} lines")
    for text in wrong:
        print(text)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
