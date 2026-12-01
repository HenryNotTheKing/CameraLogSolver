#!/usr/bin/env bash
set -euo pipefail

# Stage 2 (v1): Synthesize physical ISP + ProRes 4:2:2 10-bit dataset & pre-extract zero-semantic caches.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
REPEATS="${REPEATS:-1}"
CURVES_PER_SOURCE="${CURVES_PER_SOURCE:-8}"
export NUM_WORKERS="${NUM_WORKERS:-10}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"
export GPU_IDLE_ABORT_SEC="${GPU_IDLE_ABORT_SEC:-300}"
export OPENCV_IO_ENABLE_OPENEXR=1
if [[ -n "${CUDA_GPU_IDS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
fi

cd "${PROJECT_ROOT}"

echo "[02_synthesize_dataset] Step 1/2: Running full-chain camera physics + ffmpeg ProRes 4:2:2 synthesis..."
uv run --no-sync python -m cameralog_solver.data.isp_prores_synth \
  --manifest "${DATA_ROOT}/raw_linear_sources/standardized_xyz/manifest.jsonl" \
  --out-root "${DATA_ROOT}/synth_clips_v1" \
  --repeats "${REPEATS}" \
  --curves-per-source "${CURVES_PER_SOURCE}" \
  --workers "${NUM_WORKERS}"

echo "[02_synthesize_dataset] Step 2/2: Pre-extracting zero-semantic physics features & 3D histograms/tokens..."
uv run --no-sync python -m cameralog_solver.features.cache_builder \
  --synth-root "${DATA_ROOT}/synth_clips_v1" \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --splits train val \
  --workers "${NUM_WORKERS}"

echo "[02_synthesize_dataset] Done! Storage summary:"
du -sh "${DATA_ROOT}"/* 2>/dev/null || true
