#!/usr/bin/env bash
set -euo pipefail

# Step 2: Synthesize physical camera ISP + 10-bit ProRes 4:2:2 clips & pre-extract zero-semantic feature caches.
# Usage: DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=10 bash scripts/prepare_data.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
CURVES_PER_SOURCE="${CURVES_PER_SOURCE:-8}"
export NUM_WORKERS="${NUM_WORKERS:-10}"
export OPENCV_IO_ENABLE_OPENEXR=1
if [[ -n "${CUDA_GPU_IDS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
fi

cd "${PROJECT_ROOT}"

echo "[1/2] Synthesizing full-chain camera ISP + ffmpeg 10-bit ProRes 4:2:2 dataset..."
uv run --no-sync python -m cameralog_solver.data.isp_prores_synth \
  --manifest "${DATA_ROOT}/raw_linear_sources/standardized_xyz/manifest.jsonl" \
  --out-root "${DATA_ROOT}/synth_clips" \
  --curves-per-source "${CURVES_PER_SOURCE}" \
  --workers "${NUM_WORKERS}"

echo "[2/2] Extracting zero-semantic physical residual caches..."
uv run --no-sync python -m cameralog_solver.features.cache_builder \
  --synth-root "${DATA_ROOT}/synth_clips" \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --splits train val \
  --workers "${NUM_WORKERS}"

echo "[prepare_data] Completed! Caches saved under ${DATA_ROOT}/features_cache"
