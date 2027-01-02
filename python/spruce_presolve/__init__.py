# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

"""Spruce: a presolver for linear, quadratic and conic optimization problems."""

from ._core import __version__
from .presolver import Face, Point, Presolver, RecoveryError, evaluate
from .problem import Cone, Problem

__all__ = ["Cone", "Face", "Point", "Presolver", "Problem", "RecoveryError", "evaluate", "__version__"]
