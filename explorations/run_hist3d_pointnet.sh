#!/usr/bin/env bash
set -euo pipefail

# Exploratory variant: 3D RGB Code-Value Histogram CNN + Unordered Radiometric PointNet (`ZeroSemanticPICRNet`).
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export CUDA_GPU_IDS="${CUDA_GPU_IDS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-12}"

cd "${PROJECT_ROOT}"
BENCH_ROOT="${DATA_ROOT}/benchmark/CameraLogBench"

uv run --no-sync python -m cameralog_solver.models.neural_set_hist \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --out-ckpt "${DATA_ROOT}/runs/checkpoints/neural_picr.pt" \
  --epochs 45 --batch-size 32 --lr 1.2e-3 --workers "${NUM_WORKERS}"

uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode neural \
  --neural-model "${DATA_ROOT}/runs/checkpoints/neural_picr.pt" \
  --val-cache "${DATA_ROOT}/features_cache/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache/bench_k3_reps.pkl" \
  --bench-root "${BENCH_ROOT}" \
  --annotations \
    "${BENCH_ROOT}/annotations/real.jsonl" \
    "${BENCH_ROOT}/annotations/real_chart.jsonl" \
    "${BENCH_ROOT}/annotations/synth_scene.jsonl" \
    "${BENCH_ROOT}/annotations/synth_chart.jsonl" \
    "${BENCH_ROOT}/annotations/reencode.jsonl" \
  --out-dir "${DATA_ROOT}/runs/eval_neural_hist3d" \
  --model-name "picr-neural-hist3d" \
  --frames k3 --rotations 2 --workers 10 --run-scorer
