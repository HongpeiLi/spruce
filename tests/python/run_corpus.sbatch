#!/bin/bash
# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0
#
# Corpus-wide harness run on Slurm: one array task per shard of a corpus list. Never run
# the regression corpus on a login node.
#
#   mkdir -p /scratch/$USER/prefos-v2/runs/slurm          # once: Slurm writes logs there
#   sbatch tests/python/run_corpus.sbatch                  # regression corpus, 8 shards
#   CORPUS=tests/python/corpus_smoke.txt sbatch --array=0 tests/python/run_corpus.sbatch
#   PRESOLVERS=none,pslp,prefos2-ipm,prefos2-fo sbatch tests/python/run_corpus.sbatch
#   CORPUS=tests/python/corpus_qp_mm.txt PRESOLVERS=none,v1-ipm,v1-fo,prefos2-ipm,prefos2-fo \
#       sbatch tests/python/run_corpus.sbatch              # QPs: Clarabel unless QP_SOLVER=highs
#
# Afterwards:  python tests/python/run_corpus.py --summarize $OUT/shard-*.jsonl
#
# Environment knobs: HARNESS (tests/python of a checkout), PY, CORPUS, OUT, PRESOLVERS,
# SOLVE_TIME_LIMIT, MODEL_TIMEOUT, HIGHS_THREADS, QP_SOLVER, PREFOS2_LIB, PSLP_LIB,
# PREFOS_V1_LIB.
#SBATCH --account=p53143
#SBATCH --partition=short
#SBATCH --job-name=prefos2-corpus
#SBATCH --array=0-7
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/tqd3850/prefos-v2/runs/slurm/%x-%A_%a.out

set -eo pipefail

if [ -z "${HARNESS:-}" ]; then
    if [ -f "$SLURM_SUBMIT_DIR/run_corpus.py" ]; then
        HARNESS=$SLURM_SUBMIT_DIR
    elif [ -f "$SLURM_SUBMIT_DIR/tests/python/run_corpus.py" ]; then
        HARNESS=$SLURM_SUBMIT_DIR/tests/python
    else
        echo "submit from a PreFOS 2 checkout or set HARNESS to its tests/python" >&2
        exit 2
    fi
fi
PY=${PY:-/projects/p53143/tqd3850/prefos-research/env/bin/python}
CORPUS=${CORPUS:-$HARNESS/corpus_regression.txt}
INDEX=${SLURM_ARRAY_TASK_ID:-0}
SHARDS=${SLURM_ARRAY_TASK_COUNT:-$(( ${SLURM_ARRAY_TASK_MAX:-0} - ${SLURM_ARRAY_TASK_MIN:-0} + 1 ))}
OUT=${OUT:-/scratch/$USER/prefos-v2/runs/$(basename "$CORPUS" .txt)-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}
mkdir -p "$OUT"

# One HiGHS thread (deterministic); no BLAS threading in numpy.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "host $(hostname)  shard $INDEX/$SHARDS  corpus $CORPUS  out $OUT"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
    "$PY" "$HARNESS/run_corpus.py" \
    --list "$CORPUS" --shard-index "$INDEX" --shard-count "$SHARDS" \
    --presolvers "${PRESOLVERS:-none,pslp,v1-ipm,v1-fo,prefos2-ipm,prefos2-fo}" \
    --solve-time-limit "${SOLVE_TIME_LIMIT:-900}" \
    --model-timeout "${MODEL_TIMEOUT:-2700}" \
    --threads "${HIGHS_THREADS:-1}" \
    --qp-solver "${QP_SOLVER:-clarabel}" \
    --out "$OUT/shard-$INDEX.jsonl" --summary "$OUT/shard-$INDEX.md"
