#!/bin/bash
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
#
# chainsdp_e2e.py on one SOS model: every route, at each tolerance, REPS times (routes
# interleaved within a repetition, so that a slow spell of the node hits them alike).
#
#   sbatch --export=ALL,MODEL=/path/PushT_MF_MF_N_10_stage.npz tests/python/chainsdp_e2e.sbatch
#
# sbatch --export splits its list at commas, so ROUTES=v1,prefos2 inside it keeps only v1 (and
# no error is raised); put such values in the environment instead:
#
#   ROUTES=v1,prefos2 MODEL=... sbatch --export=ALL tests/python/chainsdp_e2e.sbatch
#
# The environment file (ENV_FILE) sets PY, CHAINSDP, GIPM_TOOLS, PREFOS2_LIB, PREFOS_V1_LIB
# and the library path of ChainSDP's build, and BRISK_CHAINSDP (a build with SOS_WITH_BRISK)
# for the brisk route; OUT is where records and points go. One node type
# (quest12) and one core count for every run; EXTRA is passed to chainsdp_e2e.py (--gpu,
# with a GPU build in ENV_FILE and sbatch -p gengpu --gres=gpu:a100:1).
#SBATCH --account=p53143
#SBATCH --partition=short
#SBATCH --constraint=quest12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=chainsdp-e2e
#SBATCH --output=%x-%j.out
set -uo pipefail
ENV_FILE=${ENV_FILE:-/scratch/tqd3850/prefos-v2-chainsdp-e2e/env.sh}
source "$ENV_FILE"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
MODEL=${MODEL:?MODEL}
OUT=${OUT:-$E/runs/e2e}
REPS=${REPS:-2}
EPS_LIST=${EPS_LIST:-1e-7 1e-8}
ROUTES=${ROUTES:-none,v1,prefos2,v1-bridge}
NAME=$(basename "$MODEL" .npz)
HERE=${HERE:-$E/src/tests/python}
mkdir -p "$OUT"
lscpu | grep -E "Model name|^CPU\(s\)|NUMA node\(s\)"
for eps in $EPS_LIST; do
  for rep in $(seq 1 "$REPS"); do
    "$PY" -B "$HERE/chainsdp_e2e.py" --model "$MODEL" --chainsdp "$CHAINSDP" \
      --gipm-tools "$GIPM_TOOLS" --v1-lib "$PREFOS_V1_LIB" --prefos2-lib "$PREFOS2_LIB" \
      --out "$OUT/$NAME" --tag "eps${eps}_rep${rep}" --eps "$eps" --routes "$ROUTES" \
      --jsonl "$OUT/$NAME.jsonl" ${BRISK_CHAINSDP:+--brisk-chainsdp "$BRISK_CHAINSDP"} ${EXTRA:-} \
      | cut -c1-400
  done
done
