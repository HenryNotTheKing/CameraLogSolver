#!/usr/bin/env bash
set -euo pipefail

# Step 4: Evaluate the optimal gated fusion (`picr-v1-inv-gated`, w_rk=0.85, w_nl=0.55)
# across all 5 official CameraLogBench subsets (`k3`, `rotations=2`).
# Usage: DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=10 bash scripts/evaluate.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export CUDA_GPU_IDS="${CUDA_GPU_IDS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-10}"

cd "${PROJECT_ROOT}"
BENCH_ROOT="${DATA_ROOT}/benchmark/CameraLogBench"
OUT_DIR="${DATA_ROOT}/runs/eval_gated"

uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode ensemble \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints/gbdt_solver.pkl" \
  --inv-display-model "${DATA_ROOT}/runs/checkpoints/inv_display.pt" \
  --val-cache "${DATA_ROOT}/features_cache/val_cache.npz" \
  --inv-val-cache "${DATA_ROOT}/features_cache/inv_patches64_val.npz" \
  --rep-cache "${DATA_ROOT}/features_cache/bench_k3_reps.pkl" \
  --inv-patch-cache "${DATA_ROOT}/features_cache/bench_k3_inv_patches64.pkl" \
  --bench-root "${BENCH_ROOT}" \
  --annotations \
    "${BENCH_ROOT}/annotations/real.jsonl" \
    "${BENCH_ROOT}/annotations/real_chart.jsonl" \
    "${BENCH_ROOT}/annotations/synth_scene.jsonl" \
    "${BENCH_ROOT}/annotations/synth_chart.jsonl" \
    "${BENCH_ROOT}/annotations/reencode.jsonl" \
  --out-dir "${OUT_DIR}" \
  --model-name "picr-v1-inv-gated" \
  --gbdt-weight 0.85 \
  --nl-gbdt-weight 0.55 \
  --fix-ensemble-weights \
  --frames k3 \
  --rotations 2 \
  --workers "${NUM_WORKERS}" \
  --run-scorer

echo "[evaluate] Reports saved under ${OUT_DIR}"
