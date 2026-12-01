#!/usr/bin/env bash
set -euo pipefail

# Parallel downloader for HdM FTP, ARRI FTPS, and disjoint PolyHaven CDN.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs}"
export SUSTAINED_MEM_ABORT_SEC="${SUSTAINED_MEM_ABORT_SEC:-300}"
export OPENCV_IO_ENABLE_OPENEXR=1

cd "${PROJECT_ROOT}"
mkdir -p "${LOG_DIR}"

run_source_loop() {
  local src="$1"
  local workers="$2"
  local log_file="${LOG_DIR}/cameralog_dl_${src}.log"
  local attempt=1
  while (( attempt <= 20 )); do
    python3 - <<'PY'
import time
while True:
    with open("/proc/meminfo") as f:
        m = {l.split(":")[0]: int(l.split()[1]) for l in f if ":" in l}
    if 100.0 * (1.0 - m["MemAvailable"] / m["MemTotal"]) < 88.0:
        break
    time.sleep(45)
PY
    set +e
    NUM_WORKERS="${workers}" uv run --no-sync python -m cameralog_solver.data.fetch_linear_clips \
      --data-root "${DATA_ROOT}" \
      --sources "${src}" \
      --hdm-scenes 35 \
      --arri-files 10 \
      --polyhaven-assets 60 \
      --polyhaven-res 4k \
      --max-long 2560 \
      --workers "${workers}" >> "${log_file}" 2>&1
    local rc=$?
    set -e
    if (( rc == 0 )); then
      echo "[parallel_dl] Source '${src}' completed!"
      return 0
    elif (( rc == 3 )); then
      echo "[parallel_dl] Source '${src}' paused on RAM limit (attempt ${attempt}), waiting to resume..."
      (( attempt++ ))
    else
      echo "[parallel_dl] Source '${src}' exited with code ${rc} (see ${log_file})"
      return "${rc}"
    fi
  done
  return 3
}

echo "[parallel_dl] Launching parallel workers for hdm, arri, polyhaven..."
run_source_loop "hdm" 3 &
PID_HDM=$!
run_source_loop "arri" 2 &
PID_ARRI=$!
run_source_loop "polyhaven" 4 &
PID_PH=$!

trap 'kill $PID_HDM $PID_ARRI $PID_PH 2>/dev/null || true' INT TERM

wait "${PID_ARRI}" || true
wait "${PID_PH}" || true
wait "${PID_HDM}" || true

echo "[parallel_dl] All parallel auxiliary sources finished! Standardized scenes:"
ls -d "${DATA_ROOT}/raw_linear_sources/standardized_xyz"/* 2>/dev/null | wc -l || true
du -sh "${DATA_ROOT}"/* 2>/dev/null || true
