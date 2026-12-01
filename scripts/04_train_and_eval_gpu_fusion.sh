#!/usr/bin/env bash
set -euo pipefail

# Stage 4: Train Pillar-B ZeroSemanticPICRNet (CoordHist3D + Radiometric PointNet) on GPU
# and run calibrated Pillar A + Pillar B ensemble evaluation across all CameraLogBench subsets.

if [[ -z "${CUDA_GPU_IDS:-}" ]]; then
  echo "ERROR: Please specify a physical GPU via CUDA_GPU_IDS=<id> (e.g. CUDA_GPU_IDS=0)." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-12}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"
export GPU_IDLE_ABORT_SEC="${GPU_IDLE_ABORT_SEC:-300}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
cd "${PROJECT_ROOT}"

GBDT_CKPT="${DATA_ROOT}/runs/checkpoints/gbdt_solver.pkl"
NEURAL_CKPT="${DATA_ROOT}/runs/checkpoints/neural_picr.pt"
OUT_NEURAL="${DATA_ROOT}/runs/eval_neural"
OUT_EVAL="${DATA_ROOT}/runs/eval_ensemble"
BENCH_ROOT="${DATA_ROOT}/benchmark/CameraLogBench"
REP_CACHE="${DATA_ROOT}/features_cache/bench_k3_reps.pkl"

echo "[04_train_and_eval_gpu_fusion] Step 1/3: Training ZeroSemanticPICRNet on physical GPU ${CUDA_GPU_IDS}..."
uv run --no-sync python -m cameralog_solver.models.neural_set_hist \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --out-ckpt "${NEURAL_CKPT}" \
  --epochs 45 \
  --batch-size 32 \
  --lr 1.2e-3 \
  --device cuda \
  --workers "${NUM_WORKERS}"

if [[ ! -f "${GBDT_CKPT}" ]]; then
  echo "[04_train_and_eval_gpu_fusion] GBDT checkpoint missing, training Pillar A first..."
  uv run --no-sync python -m cameralog_solver.models.gbdt_ranker \
    --cache-dir "${DATA_ROOT}/features_cache" \
    --out-model "${GBDT_CKPT}" \
    --workers "${NUM_WORKERS}"
fi

echo "[04_train_and_eval_gpu_fusion] Step 2/3: Running standalone Pillar-B Neural evaluation..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode neural \
  --neural-model "${NEURAL_CKPT}" \
  --bench-root "${BENCH_ROOT}" \
  --annotations \
    "${BENCH_ROOT}/annotations/real.jsonl" \
    "${BENCH_ROOT}/annotations/real_chart.jsonl" \
    "${BENCH_ROOT}/annotations/synth_scene.jsonl" \
    "${BENCH_ROOT}/annotations/synth_chart.jsonl" \
    "${BENCH_ROOT}/annotations/reencode.jsonl" \
  --out-dir "${OUT_NEURAL}" \
  --model-name "picr-neural-v1" \
  --frames k3 \
  --rotations 2 \
  --device cuda \
  --workers 10 \
  --rep-cache "${REP_CACHE}" \
  --val-cache "${DATA_ROOT}/features_cache/val_cache.npz" \
  --run-scorer

echo "[04_train_and_eval_gpu_fusion] Step 3/3: Running Dual-Pillar Ensemble inference & official scoring..."
uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode ensemble \
  --gbdt-model "${GBDT_CKPT}" \
  --neural-model "${NEURAL_CKPT}" \
  --bench-root "${BENCH_ROOT}" \
  --annotations \
    "${BENCH_ROOT}/annotations/real.jsonl" \
    "${BENCH_ROOT}/annotations/real_chart.jsonl" \
    "${BENCH_ROOT}/annotations/synth_scene.jsonl" \
    "${BENCH_ROOT}/annotations/synth_chart.jsonl" \
    "${BENCH_ROOT}/annotations/reencode.jsonl" \
  --out-dir "${OUT_EVAL}" \
  --model-name "picr-ensemble-v1" \
  --frames k3 \
  --rotations 2 \
  --gbdt-weight 0.55 \
  --device cuda \
  --workers 10 \
  --rep-cache "${REP_CACHE}" \
  --val-cache "${DATA_ROOT}/features_cache/val_cache.npz" \
  --run-scorer

echo "[04_train_and_eval_gpu_fusion] Completed!"
