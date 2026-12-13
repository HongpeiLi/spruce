# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
"""The PreFOS v1 oracle binding against the v1 headers it was built from."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import header_probe  # noqa: E402
import prefos_v1  # noqa: E402

HEADER = Path(prefos_v1.HEADER_DIR) / "PreFOS" / "PreFOS.h"


@unittest.skipUnless(HEADER.exists(), f"v1 header {HEADER} not found")
class V1Layout(unittest.TestCase):
    def test_field_names(self):
        text = "".join((HEADER.parent / name).read_text()
                       for name in ("PreFOS.h", "DependentRows.h", "LocalElimination.h"))
        fields = header_probe.struct_fields(text)
        for name, py_type in prefos_v1.STRUCTS.items():
            self.assertEqual([f for f, _ in py_type._fields_], fields[name], name)

    @unittest.skipIf(header_probe.find_compiler() is None, "no C compiler")
    def test_sizes_and_offsets(self):
        probed = header_probe.probe_layout(
            prefos_v1.STRUCTS, ["PreFOS/PreFOS.h", "PreFOS/DependentRows.h",
                                "PreFOS/LocalElimination.h"],
            [prefos_v1.HEADER_DIR])
        bound = header_probe.ctypes_layout(prefos_v1.STRUCTS)
        mismatches = {key: (probed[key], bound[key]) for key in probed if probed[key] != bound[key]}
        self.assertEqual(mismatches, {})


V1_LIB = os.environ.get("PREFOS_V1_LIB") or prefos_v1.DEFAULT_LIBRARY


@unittest.skipUnless(os.path.exists(V1_LIB), "v1 library not found")
class V1Library(unittest.TestCase):
    def test_default_settings(self):
        library = prefos_v1.Library()
        settings = library.default_settings()
        self.assertEqual(settings.propagated_bound_policy, prefos_v1.POLICY_FIRST_ORDER)
        self.assertGreater(settings.feasibility_tolerance, 0.0)
        ipm = library.default_settings(prefos_v1.POLICY_INTERIOR_POINT, dual_fixing=0)
        self.assertEqual(ipm.propagated_bound_policy, 1)
        self.assertEqual(ipm.dual_fixing, 0)
        with self.assertRaises(KeyError):
            library.default_settings(no_such_setting=1)


if __name__ == "__main__":
    unittest.main()
