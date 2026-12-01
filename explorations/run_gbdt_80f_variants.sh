#!/usr/bin/env bash
set -euo pipefail

# Exploratory variants: 80-feature GBDT with QuerySoftMax Ranker + curve_mu z-score vs 80-feature pure classifier.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export NUM_WORKERS="${NUM_WORKERS:-12}"

cd "${PROJECT_ROOT}"
BENCH_ROOT="${DATA_ROOT}/benchmark/CameraLogBench"
ANNOTATIONS=(
  "${BENCH_ROOT}/annotations/real.jsonl"
  "${BENCH_ROOT}/annotations/real_chart.jsonl"
  "${BENCH_ROOT}/annotations/synth_scene.jsonl"
  "${BENCH_ROOT}/annotations/synth_chart.jsonl"
  "${BENCH_ROOT}/annotations/reencode.jsonl"
)

uv run --no-sync python -m cameralog_solver.models.gbdt_ranker \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --out-model "${DATA_ROOT}/runs/checkpoints/gbdt_ranker_80f.pkl" \
  --ranker-style --cand-subset full --workers "${NUM_WORKERS}"

uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode gbdt \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints/gbdt_ranker_80f.pkl" \
  --val-cache "${DATA_ROOT}/features_cache/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache/bench_k3_reps.pkl" \
  --bench-root "${BENCH_ROOT}" \
  --annotations "${ANNOTATIONS[@]}" \
  --out-dir "${DATA_ROOT}/runs/eval_gbdt_ranker_80f" \
  --model-name "picr-gbdt-ranker-80f" \
  --frames k3 --rotations 2 --workers 10 --run-scorer

uv run --no-sync python -m cameralog_solver.models.gbdt_ranker \
  --cache-dir "${DATA_ROOT}/features_cache" \
  --out-model "${DATA_ROOT}/runs/checkpoints/gbdt_v1_80f.pkl" \
  --v1-style --cand-subset full --workers "${NUM_WORKERS}"

uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode gbdt \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints/gbdt_v1_80f.pkl" \
  --val-cache "${DATA_ROOT}/features_cache/val_cache.npz" \
  --rep-cache "${DATA_ROOT}/features_cache/bench_k3_reps.pkl" \
  --bench-root "${BENCH_ROOT}" \
  --annotations "${ANNOTATIONS[@]}" \
  --out-dir "${DATA_ROOT}/runs/eval_gbdt_v1_80f" \
  --model-name "picr-gbdt-v1-80f" \
  --frames k3 --rotations 2 --workers 10 --run-scorer
