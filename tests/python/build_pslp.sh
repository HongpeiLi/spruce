#!/usr/bin/env bash
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
#
# Build the upstream PSLP as a shared library for the harness oracles (oracles.py).
#   PSLP_SRC    source tree   (default /projects/p53143/tqd3850/prefos-research/upstream/PSLP)
#   PSLP_BUILD  build tree    (default /scratch/tqd3850/prefos-v2/pslp; gives libPSLP.so)
#   ENV_SH      toolchain env (default: the ChainSDP release env with gcc 12 and cmake 3.30)
# The env loads NVHPC, which sets CC=nvc; PSLP's flags need gcc, so gcc is named explicitly.
set -eo pipefail
SRC=${PSLP_SRC:-/projects/p53143/tqd3850/prefos-research/upstream/PSLP}
BUILD=${PSLP_BUILD:-/scratch/tqd3850/prefos-v2/pslp}
ENV_SH=${ENV_SH:-/projects/p53143/tqd3850/GIPM/experiments/quest_20261204_chainsdp_release/env.sh}
if [ -f "$ENV_SH" ]; then
    # shellcheck disable=SC1090
    source "$ENV_SH" || true
fi
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DPSLP_BUILD_TESTING=OFF -DCMAKE_C_COMPILER="$(command -v gcc)" \
    -DCMAKE_CXX_COMPILER="$(command -v g++)"
cmake --build "$BUILD" --parallel 8
ls -l "$BUILD/libPSLP.so"
