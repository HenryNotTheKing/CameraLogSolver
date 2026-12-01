#!/usr/bin/env bash
set -euo pipefail

# Stage 2 (v2): Domain-aligned physical ISP + ProRes 4:2:2 synthesis (curves_per_source=14) & v2 feature cache.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export CUDA_GPU_IDS="${CUDA_GPU_IDS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_GPU_IDS}"
export NUM_WORKERS="${NUM_WORKERS:-10}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"
export OPENCV_IO_ENABLE_OPENEXR=1

CURVES_PER_SOURCE="${CURVES_PER_SOURCE:-14}"

cd "${PROJECT_ROOT}"

echo "[02_v2] Step 1/2: Synthesizing synth_clips_v2 (curves_per_source=${CURVES_PER_SOURCE}, GPU=${CUDA_GPU_IDS})..."
uv run --no-sync python -m cameralog_solver.data.isp_prores_synth \
  --manifest "${DATA_ROOT}/raw_linear_sources/standardized_xyz/manifest.jsonl" \
  --out-root "${DATA_ROOT}/synth_clips_v2" \
  --curves-per-source "${CURVES_PER_SOURCE}" \
  --workers "${NUM_WORKERS}"

echo "[02_v2] Step 2/2: Extracting v2 physics features + cand_chrom2d + cand_prof1d into features_cache_v2..."
uv run --no-sync python -m cameralog_solver.features.cache_builder \
  --synth-root "${DATA_ROOT}/synth_clips_v2" \
  --cache-dir "${DATA_ROOT}/features_cache_v2" \
  --workers "${NUM_WORKERS}"

echo "[02_v2] Completed! Disk usage:"
du -sh "${DATA_ROOT}/synth_clips_v2" "${DATA_ROOT}/features_cache_v2" 2>/dev/null || true
