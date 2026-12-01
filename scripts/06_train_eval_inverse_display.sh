#!/usr/bin/env bash
set -euo pipefail

# Stage 6: Train InverseDisplayNaturalnessNet (15-way Rec.709 inverse critic) & evaluate single + fusion with GBDT.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export CUDA_GPU_IDS="${CUDA_GPU_IDS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-12}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"

cd "${PROJECT_ROOT}"
mkdir -p "${DATA_ROOT}/runs/checkpoints_v2" "${DATA_ROOT}/runs/eval_inv_display_v1" "${DATA_ROOT}/runs/eval_inv_ensemble_v1"

echo "[06] Step 1/3: Building 64x64 patch cache & training InverseDisplayNaturalnessNet on GPU ${CUDA_GPU_IDS}..."
uv run --no-sync python -m cameralog_solver.models.inverse_display_net \
  --synth-root "${DATA_ROOT}/synth_clips_v2" \
  --cache-dir "${DATA_ROOT}/features_cache_v2" \
  --out-ckpt "${DATA_ROOT}/runs/checkpoints_v2/inv_display_v1.pt" \
  --epochs 45 \
  --batch-size 64 \
  --lr 1.2e-3 \
  --workers "${NUM_WORKERS}"

echo "[06] Step 2/3: Blind-evaluating inv-display-v1 on all 5 CameraLogBench subsets..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode inv_display \
  --inv-display-model "${DATA_ROOT}/runs/checkpoints_v2/inv_display_v1.pt" \
  --val-cache "${DATA_ROOT}/features_cache_v2/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache_v2/bench_k3_reps_v2.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_scene.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/reencode.jsonl" \
  --out-dir "${DATA_ROOT}/runs/eval_inv_display_v1" \
  --model-name "inv-display-v1" \
  --frames k3 \
  --rotations 2 \
  --workers "${NUM_WORKERS}" \
  --run-scorer

echo "[06] Step 3/3: Blind-evaluating picr-inv-ensemble (GBDT + inv-display-v1) on all 5 subsets..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode ensemble \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints_v2/gbdt_solver_v2_1.pkl" \
  --inv-display-model "${DATA_ROOT}/runs/checkpoints_v2/inv_display_v1.pt" \
  --val-cache "${DATA_ROOT}/features_cache_v2/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache_v2/bench_k3_reps_v2.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_scene.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/reencode.jsonl" \
  --out-dir "${DATA_ROOT}/runs/eval_inv_ensemble_v1" \
  --model-name "picr-inv-ensemble" \
  --frames k3 \
  --rotations 2 \
  --workers "${NUM_WORKERS}" \
  --run-scorer

echo "[06] Completed!"
