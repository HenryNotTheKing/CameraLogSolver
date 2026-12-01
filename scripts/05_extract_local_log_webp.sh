#!/usr/bin/env bash
set -euo pipefail

# Reserved Phase-2 helper (not executed in Phase 1):
# Extract 3 lossless 8-bit WebP frames (25%, 50%, 75%) from local camera Log videos (e.g. Sony a6700 S-Log3)
# without opening DaVinci Resolve. Output is ~3-5 MB per clip (~150 MB for 40 clips).
#
# Usage:
#   bash scripts/05_extract_local_log_webp.sh /path/to/local_slog3_videos /path/to/out_webp_dir

IN_DIR="${1:?Usage: $0 <input_video_dir> <output_dir>}"
OUT_DIR="${2:?Usage: $0 <input_video_dir> <output_dir>}"
mkdir -p "${OUT_DIR}"

shopt -s nullglob nocaseglob
for vid in "${IN_DIR}"/*.{mp4,mov,mxf}; do
  base="$(basename "${vid%.*}")"
  clip_dir="${OUT_DIR}/${base}"
  mkdir -p "${clip_dir}"
  dur="$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "${vid}")"
  for pair in "p25:0.25" "p50:0.50" "p75:0.75"; do
    pos="${pair%%:*}"
    frac="${pair##*:}"
    ts="$(python3 -c "print(max(0.0, float('${dur}') * float('${frac}')))")"
    ffmpeg -y -hide_banner -loglevel error -ss "${ts}" -i "${vid}" -frames:v 1 \
      -vf "scale='min(1920,iw)':-2:flags=area" -c:v libwebp -lossless 1 "${clip_dir}/${pos}.webp"
  done
  echo "[extract] ${base} -> ${clip_dir}"
done
