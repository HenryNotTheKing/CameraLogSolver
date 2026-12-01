#!/usr/bin/env bash
set -euo pipefail

# Step 1: Download CameraLogBench evaluation frames/annotations + disjoint scene-linear HDR/EXR sources.
# Usage: DATA_ROOT=./data NUM_WORKERS=6 bash scripts/download_data.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export NUM_WORKERS="${NUM_WORKERS:-6}"
export OPENCV_IO_ENABLE_OPENEXR=1

cd "${PROJECT_ROOT}"
mkdir -p "${DATA_ROOT}/benchmark" "${DATA_ROOT}/raw_linear_sources"

echo "[1/2] Downloading CameraLogBench annotations & lossless WebP frames (excluding raw ProRes videos)..."
uv run --no-sync python -m cameralog_solver.data.download_benchmark \
  --out-dir "${DATA_ROOT}/benchmark" \
  --workers "${NUM_WORKERS}"

echo "[2/2] Fetching disjoint scene-linear 3-frame clips (Sparks ACES, HdM Dual-ALEXA, ARRI FTPS, PolyHaven)..."
uv run --no-sync python -m cameralog_solver.data.fetch_linear_clips \
  --data-root "${DATA_ROOT}" \
  --sources sparks hdm arri polyhaven \
  --sparks-clips 30 \
  --hdm-scenes 35 \
  --arri-files 10 \
  --polyhaven-assets 60 \
  --polyhaven-res 4k \
  --max-long 2560 \
  --workers "${NUM_WORKERS}"

echo "[download_data] Completed! Saved under ${DATA_ROOT}"
