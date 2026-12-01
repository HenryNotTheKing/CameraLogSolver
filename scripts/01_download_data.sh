#!/usr/bin/env bash
set -euo pipefail

# Stage 1: Download CameraLogBench evaluation frames/annotations + disjoint scene-linear sources.
# Usage: DATA_ROOT=./data bash scripts/01_download_data.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export NUM_WORKERS="${NUM_WORKERS:-6}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"
export OPENCV_IO_ENABLE_OPENEXR=1

cd "${PROJECT_ROOT}"
mkdir -p "${DATA_ROOT}/benchmark" "${DATA_ROOT}/raw_linear_sources"

wait_for_safe_server_ram() {
  python3 - <<'PY'
import time
while True:
    with open("/proc/meminfo") as f:
        m = {l.split(":")[0]: int(l.split()[1]) for l in f if ":" in l}
    used = 100.0 * (1.0 - m["MemAvailable"] / m["MemTotal"])
    if used < 88.0:
        break
    print(f"[mem_backoff] Host RAM at {used:.1f}% (>=88%); waiting 45s before resuming...", flush=True)
    time.sleep(45)
PY
}

run_resumable_step() {
  local step_name="$1"
  shift
  local max_retries=20
  local attempt=1
  while (( attempt <= max_retries )); do
    wait_for_safe_server_ram
    set +e
    "$@"
    local rc=$?
    set -e
    if (( rc == 0 )); then
      return 0
    elif (( rc == 3 )); then
      echo "[01_download_data] ${step_name} paused (attempt ${attempt}/${max_retries}); resuming once RAM <88%..."
      (( attempt++ ))
    else
      echo "[01_download_data] ${step_name} failed with exit code ${rc}" >&2
      return "${rc}"
    fi
  done
  echo "[01_download_data] ${step_name} exceeded max retries (${max_retries})" >&2
  return 3
}

echo "[01_download_data] Step 1/2: Downloading CameraLogBench annotations & lossless WebP frames (excluding raw videos)..."
run_resumable_step "download_benchmark" \
  uv run --no-sync python -m cameralog_solver.data.download_benchmark \
    --out-dir "${DATA_ROOT}/benchmark" \
    --workers "${NUM_WORKERS}"

echo "[01_download_data] Step 2/2: Fetching sparse 3-frame scene-linear clips (Sparks ACES, HdM Dual-ALEXA, ARRI FTP, disjoint PolyHaven)..."
run_resumable_step "fetch_linear_clips" \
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

echo "[01_download_data] Completed! Storage summary:"
du -sh "${DATA_ROOT}"/* 2>/dev/null || true
