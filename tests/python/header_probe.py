# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""Compare ctypes bindings with a C header: parse struct fields, enums and prototypes,
and compile a probe that prints sizeof and offsetof for every bound field."""

from __future__ import annotations

import ctypes as ct
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def _strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def struct_fields(header_text):
    """{struct name: [field names in order]} for every ``typedef struct {...} Name;``."""
    text = _strip_comments(header_text)
    out = {}
    for body, name in re.findall(r"typedef\s+struct\s*\w*\s*\{([^{}]*)\}\s*(\w+)\s*;", text):
        fields = []
        for declaration in body.split(";"):
            declaration = " ".join(declaration.split())
            if not declaration:
                continue
            # "const double *a, *b" -> type part, then comma-separated declarators
            first, *rest = declaration.split(",")
            match = re.match(r"(.*?)([\s*]+)(\w+)\s*$", first)
            if not match:
                raise ValueError(f"cannot parse declaration {declaration!r} in {name}")
            fields.append(match.group(3))
            fields += [re.sub(r"[\s*]", "", part) for part in rest]
        out[name] = fields
    return out


def enums(header_text):
    """{enum name: {enumerator: value}} for every ``typedef enum {...} Name;``."""
    text = _strip_comments(header_text)
    out = {}
    for body, name in re.findall(r"typedef\s+enum\s*\w*\s*\{([^{}]*)\}\s*(\w+)\s*;", text):
        values, value = {}, -1
        for item in body.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                key, expression = (part.strip() for part in item.split("=", 1))
                value = int(eval(expression, {}, dict(values)))  # small integer expressions
            else:
                key, value = item, value + 1
            values[key] = value
        out[name] = values
    return out


def prototypes(header_text, marker="SPRUCE_API"):
    """{function name: number of parameters} for declarations starting with ``marker``."""
    text = _strip_comments(header_text)
    out = {}
    for match in re.finditer(marker + r"\s+[^;(]*?(\w+)\s*\(([^)]*)\)\s*;", text):
        params = " ".join(match.group(2).split())
        out[match.group(1)] = 0 if params in ("", "void") else params.count(",") + 1
    return out


def find_compiler():
    """A C compiler for the probe: $PROBE_CC, gcc, cc or clang (None if there is none)."""
    for candidate in (os.environ.get("PROBE_CC"), "gcc", "cc", "clang"):
        if candidate and shutil.which(candidate):
            return shutil.which(candidate)
    return None


def probe_layout(structs, includes, include_dirs, compiler=None):
    """Compile and run a program printing ``Struct size N`` and ``Struct.field offset N``
    for the ctypes structures in ``structs`` ({C name: ctypes class}). Returns
    {"Struct": size, "Struct.field": offset}."""
    compiler = compiler or find_compiler()
    if compiler is None:
        raise RuntimeError("no C compiler")
    lines = ["#include <stdio.h>", "#include <stddef.h>"]
    lines += [f"#include <{name}>" for name in includes]
    lines.append("int main(void) {")
    for c_name, py_type in structs.items():
        lines.append(f'  printf("{c_name} %zu\\n", sizeof({c_name}));')
        for field, _ in py_type._fields_:
            lines.append(f'  printf("{c_name}.{field} %zu\\n", offsetof({c_name}, {field}));')
    lines += ["  return 0;", "}"]
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "probe.c"
        binary = Path(directory) / "probe"
        source.write_text("\n".join(lines) + "\n")
        flags = [f"-I{path}" for path in include_dirs]
        subprocess.run([compiler, *flags, str(source), "-o", str(binary)], check=True,
                       capture_output=True, text=True)
        output = subprocess.run([str(binary)], check=True, capture_output=True,
                                text=True).stdout
    layout = {}
    for line in output.splitlines():
        key, value = line.split()
        layout[key] = int(value)
    return layout


def ctypes_layout(structs):
    layout = {}
    for c_name, py_type in structs.items():
        layout[c_name] = ct.sizeof(py_type)
        for field, _ in py_type._fields_:
            layout[f"{c_name}.{field}"] = getattr(py_type, field).offset
    return layout
