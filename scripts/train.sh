#!/usr/bin/env bash
set -euo pipefail

# Step 3: Train the optimal dual-pillar models:
#   - Pillar A: PhysicsGBDTSolver (58-feature pure classifier architecture)
#   - Pillar B: InverseDisplayNaturalnessNet (64x64 sub-bit 15-way Rec.709 inverse critic)
# Usage: DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=12 bash scripts/train.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export CUDA_GPU_IDS="${CUDA_GPU_IDS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-12}"

cd "${PROJECT_ROOT}"
mkdir -p "${DATA_ROOT}/runs/checkpoints"

echo "[1/2] Training Pillar A: PhysicsGBDTSolver (v1_58)..."
uv run --no-sync python -m cameralog_solver.models.gbdt_ranker \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --out-model "${DATA_ROOT}/runs/checkpoints/gbdt_solver.pkl" \
  --iterations 1000 \
  --depth 6 \
  --lr 0.045 \
  --v1-style \
  --cand-subset v1_58 \
  --workers "${NUM_WORKERS}"

echo "[2/2] Training Pillar B: InverseDisplayNaturalnessNet on GPU ${CUDA_GPU_IDS}..."
uv run --no-sync python -m cameralog_solver.models.inverse_display_net \
  --synth-root "${DATA_ROOT}/synth_clips" \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --out-ckpt "${DATA_ROOT}/runs/checkpoints/inv_display.pt" \
  --epochs 45 \
  --batch-size 64 \
  --lr 1.2e-3 \
  --workers "${NUM_WORKERS}"

echo "[train] Completed! Checkpoints saved under ${DATA_ROOT}/runs/checkpoints"
