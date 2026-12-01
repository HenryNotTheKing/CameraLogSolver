#!/usr/bin/env bash
set -euo pipefail

# Stage 3 (v2): Train unbiased Pillar A v2 (QuerySoftMax + candidate-agnostic scorer) & blind-eval all 5 subsets.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export CUDA_GPU_IDS="${CUDA_GPU_IDS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-12}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"

cd "${PROJECT_ROOT}"
mkdir -p "${DATA_ROOT}/runs/checkpoints_v2" "${DATA_ROOT}/runs/eval_gbdt_v2"

echo "[03_v2] Step 1/2: Training PhysicsGBDTSolver v2 on features_cache_v2..."
uv run --no-sync python -m cameralog_solver.models.gbdt_ranker \
  --cache-dir "${DATA_ROOT}/features_cache_v2" \
  --out-model "${DATA_ROOT}/runs/checkpoints_v2/gbdt_solver_v2.pkl" \
  --iterations 1000 \
  --depth 6 \
  --workers "${NUM_WORKERS}"

echo "[03_v2] Step 2/2: Blind-evaluating picr-gbdt-v2 on all 5 CameraLogBench subsets..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode gbdt \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints_v2/gbdt_solver_v2.pkl" \
  --val-cache "${DATA_ROOT}/features_cache_v2/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache_v2/bench_k3_reps_v2.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_scene.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/reencode.jsonl" \
  --out-dir "${DATA_ROOT}/runs/eval_gbdt_v2" \
  --model-name "picr-gbdt-v2" \
  --frames k3 \
  --rotations 2 \
  --workers 10 \
  --run-scorer

echo "[03_v2] Completed!"
