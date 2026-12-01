#!/usr/bin/env bash
set -euo pipefail

# Stage 9: Train v2.2-gbdt (v1 pure-classifier architecture on 80f features_cache_v2)
# and blind-evaluate standalone + inv-display-v1 (auto-calibrated & not_log-gated low-weight fusion).
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export CUDA_GPU_IDS="${CUDA_GPU_IDS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-12}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"

cd "${PROJECT_ROOT}"
mkdir -p \
  "${DATA_ROOT}/runs/checkpoints_v2" \
  "${DATA_ROOT}/runs/eval_gbdt_v2_2" \
  "${DATA_ROOT}/runs/eval_v2_2_inv_ensemble" \
  "${DATA_ROOT}/runs/eval_v2_2_inv_gated"

ANNOTATIONS=(
  "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real.jsonl"
  "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real_chart.jsonl"
  "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_scene.jsonl"
  "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_chart.jsonl"
  "${DATA_ROOT}/benchmark/CameraLogBench/annotations/reencode.jsonl"
)

echo "[09_v2_2] Step 1/4: Training v2.2-gbdt (v1_style=True on 80f features_cache_v2)..."
uv run --no-sync python -m cameralog_solver.models.gbdt_ranker \
  --cache-dir "${DATA_ROOT}/features_cache_v2" \
  --out-model "${DATA_ROOT}/runs/checkpoints_v2/gbdt_solver_v2_2.pkl" \
  --iterations 1000 \
  --depth 6 \
  --workers "${NUM_WORKERS}" \
  --v1-style

echo "[09_v2_2] Step 2/4: Blind-evaluating standalone picr-gbdt-v2.2 on all 5 CameraLogBench subsets..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode gbdt \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints_v2/gbdt_solver_v2_2.pkl" \
  --val-cache "${DATA_ROOT}/features_cache_v2/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache_v2/bench_k3_reps_v2.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations "${ANNOTATIONS[@]}" \
  --out-dir "${DATA_ROOT}/runs/eval_gbdt_v2_2" \
  --model-name "picr-gbdt-v2.2" \
  --frames k3 \
  --rotations 2 \
  --workers 10 \
  --run-scorer

echo "[09_v2_2] Step 3/4: Blind-evaluating auto-calibrated picr-v2.2-inv-ensemble on all 5 subsets..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode ensemble \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints_v2/gbdt_solver_v2_2.pkl" \
  --inv-display-model "${DATA_ROOT}/runs/checkpoints_v2/inv_display_v1.pt" \
  --val-cache "${DATA_ROOT}/features_cache_v2/val_cache.npz" \
  --inv-val-cache "${DATA_ROOT}/features_cache_v2/inv_patches64_val.npz" \
  --rep-cache "${DATA_ROOT}/features_cache_v2/bench_k3_reps_v2.pkl" \
  --inv-patch-cache "${DATA_ROOT}/features_cache_v2/bench_k3_inv_patches64.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations "${ANNOTATIONS[@]}" \
  --out-dir "${DATA_ROOT}/runs/eval_v2_2_inv_ensemble" \
  --model-name "picr-v2.2-inv-ensemble" \
  --frames k3 \
  --rotations 2 \
  --workers 10 \
  --run-scorer

echo "[09_v2_2] Step 4/4: Blind-evaluating low-weight/not_log-gated picr-v2.2-inv-gated (w_rk=0.85, w_nl=0.55) on all 5 subsets..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode ensemble \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints_v2/gbdt_solver_v2_2.pkl" \
  --inv-display-model "${DATA_ROOT}/runs/checkpoints_v2/inv_display_v1.pt" \
  --val-cache "${DATA_ROOT}/features_cache_v2/val_cache.npz" \
  --inv-val-cache "${DATA_ROOT}/features_cache_v2/inv_patches64_val.npz" \
  --rep-cache "${DATA_ROOT}/features_cache_v2/bench_k3_reps_v2.pkl" \
  --inv-patch-cache "${DATA_ROOT}/features_cache_v2/bench_k3_inv_patches64.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations "${ANNOTATIONS[@]}" \
  --out-dir "${DATA_ROOT}/runs/eval_v2_2_inv_gated" \
  --model-name "picr-v2.2-inv-gated" \
  --gbdt-weight 0.85 \
  --nl-gbdt-weight 0.55 \
  --fix-ensemble-weights \
  --frames k3 \
  --rotations 2 \
  --workers 10 \
  --run-scorer

echo "[09_v2_2] Completed!"
