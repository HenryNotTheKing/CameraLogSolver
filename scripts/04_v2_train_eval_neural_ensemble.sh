#!/usr/bin/env bash
set -euo pipefail

# Stage 4 (v2): Train unbiased Pillar B v2 (EquivariantInversePICRNet) & blind-eval neural + ensemble on all 5 subsets.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export CUDA_GPU_IDS="${CUDA_GPU_IDS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-12}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"

cd "${PROJECT_ROOT}"
mkdir -p "${DATA_ROOT}/runs/checkpoints_v2" "${DATA_ROOT}/runs/eval_neural_v2" "${DATA_ROOT}/runs/eval_ensemble_v2"

echo "[04_v2] Step 1/3: Training EquivariantInversePICRNet v2 on GPU ${CUDA_GPU_IDS}..."
uv run --no-sync python -m cameralog_solver.models.neural_set_hist \
  --cache-dir "${DATA_ROOT}/features_cache_v2" \
  --out-ckpt "${DATA_ROOT}/runs/checkpoints_v2/neural_picr_v2.pt" \
  --epochs 45 \
  --batch-size 32 \
  --lr 1.2e-3 \
  --workers "${NUM_WORKERS}"

echo "[04_v2] Step 2/3: Blind-evaluating picr-neural-v2..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode neural \
  --neural-model "${DATA_ROOT}/runs/checkpoints_v2/neural_picr_v2.pt" \
  --val-cache "${DATA_ROOT}/features_cache_v2/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache_v2/bench_k3_reps_v2.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_scene.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/reencode.jsonl" \
  --out-dir "${DATA_ROOT}/runs/eval_neural_v2" \
  --model-name "picr-neural-v2" \
  --frames k3 \
  --rotations 2 \
  --workers 10 \
  --run-scorer

echo "[04_v2] Step 3/3: Blind-evaluating picr-ensemble-v2..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode ensemble \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints_v2/gbdt_solver_v2.pkl" \
  --neural-model "${DATA_ROOT}/runs/checkpoints_v2/neural_picr_v2.pt" \
  --val-cache "${DATA_ROOT}/features_cache_v2/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache_v2/bench_k3_reps_v2.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_scene.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/reencode.jsonl" \
  --out-dir "${DATA_ROOT}/runs/eval_ensemble_v2" \
  --model-name "picr-ensemble-v2" \
  --frames k3 \
  --rotations 2 \
  --workers 10 \
  --run-scorer

echo "[04_v2] Completed!"
