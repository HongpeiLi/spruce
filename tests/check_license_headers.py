#!/usr/bin/env python3
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Every source file starts with the copyright and SPDX lines."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".c", ".h", ".cpp", ".cu", ".cuh", ".py", ".cmake", ".in", ".toml", ".yml", ".md",
            ".txt"}
REQUIRED = ("Copyright 2026 Hongpei Li", "SPDX-License-Identifier: Apache-2.0")


def main():
    # tracked and new files of the working tree; a tracked file deleted there is skipped
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    missing = []
    for name in files:
        path = ROOT / name
        if path.suffix not in SUFFIXES and path.name != "CMakeLists.txt":
            continue
        if not path.exists():
            continue
        if path.name in ("LICENSE", "NOTICE"):
            continue
        head = "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[:6])
        if not all(text in head for text in REQUIRED):
            missing.append(name)
    for name in missing:
        print(f"missing license header: {name}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
