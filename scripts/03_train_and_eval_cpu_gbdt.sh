#!/usr/bin/env bash
set -euo pipefail

# Stage 3: Train Pillar-A Physics CatBoost Solver (CPU-only) & evaluate across all CameraLogBench subsets.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export NUM_WORKERS="${NUM_WORKERS:-12}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"
export GPU_IDLE_ABORT_SEC="${GPU_IDLE_ABORT_SEC:-300}"
if [[ -n "${CUDA_GPU_IDS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
fi

cd "${PROJECT_ROOT}"

CKPT_PATH="${DATA_ROOT}/runs/checkpoints/gbdt_solver.pkl"
OUT_EVAL="${DATA_ROOT}/runs/eval_gbdt"
BENCH_ROOT="${DATA_ROOT}/benchmark/CameraLogBench"
REP_CACHE="${DATA_ROOT}/features_cache/bench_k3_reps.pkl"

echo "[03_train_and_eval_cpu_gbdt] Step 1/2: Training PhysicsGBDTSolver on synthetic feature cache..."
uv run --no-sync python -m cameralog_solver.models.gbdt_ranker \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --out-model "${CKPT_PATH}" \
  --iterations 1000 \
  --depth 6 \
  --lr 0.045 \
  --workers "${NUM_WORKERS}"

echo "[03_train_and_eval_cpu_gbdt] Step 2/2: Evaluating on all 5 CameraLogBench subsets (rotations=2, k3)..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode gbdt \
  --gbdt-model "${CKPT_PATH}" \
  --bench-root "${BENCH_ROOT}" \
  --annotations \
    "${BENCH_ROOT}/annotations/real.jsonl" \
    "${BENCH_ROOT}/annotations/real_chart.jsonl" \
    "${BENCH_ROOT}/annotations/synth_scene.jsonl" \
    "${BENCH_ROOT}/annotations/synth_chart.jsonl" \
    "${BENCH_ROOT}/annotations/reencode.jsonl" \
  --out-dir "${OUT_EVAL}" \
  --model-name "picr-gbdt-v1" \
  --frames k3 \
  --rotations 2 \
  --workers 10 \
  --rep-cache "${REP_CACHE}" \
  --val-cache "${DATA_ROOT}/features_cache/val_cache.npz" \
  --run-scorer

echo "[03_train_and_eval_cpu_gbdt] Completed! Reports saved under ${OUT_EVAL}"
