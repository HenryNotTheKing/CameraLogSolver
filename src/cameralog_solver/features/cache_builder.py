"""Parallel feature & 3D-histogram/token cache builder.

Pre-extracting features on CPU workers into compressed `.npz` archives ensures that subsequent
GPU training of `CoordHist3D + RadiometricPointNet` runs at high GPU utilization with zero image-I/O bottlenecks.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import numpy as np

from cameralog_solver import ALL_TRAIN_CLASSES, DATA_ROOT_DEFAULT
from cameralog_solver.features.physics_extractor import (
    _should_use_cuda_extractor,
    extract_clip_representation,
)
from cameralog_solver.resources import init_worker_limits, managed_job, parse_monitor_gpu_ids

CLASS_TO_INDEX = {c: i for i, c in enumerate(ALL_TRAIN_CLASSES)}


def _extract_item(idx: int, row: dict[str, Any], data_root_str: str) -> tuple[int, dict[str, Any]]:
    root = Path(data_root_str)
    rels = row.get("frames_webp") or ([row["image_webp"]] if row.get("image_webp") else [])
    paths = [root / r for r in rels]
    rep = extract_clip_representation(paths)
    return idx, {
        "sample_id": row["sample_id"],
        "label_idx": CLASS_TO_INDEX[row["target_class"]],
        "target_class": row["target_class"],
        "global_features": rep.global_features,
        "candidate_features": rep.candidate_features,
        "hist3d_log": rep.hist3d_log.astype(np.float16),
        "flat_patch_tokens": rep.flat_patch_tokens.astype(np.float16),
        "edge_triplet_tokens": rep.edge_triplet_tokens.astype(np.float16),
        "cand_chrom2d": rep.cand_chrom2d.astype(np.float16),
        "cand_prof1d": rep.cand_prof1d.astype(np.float16),
        "global_feature_names": rep.global_feature_names,
        "candidate_feature_names": rep.candidate_feature_names,
    }


def _extract_worker(job: tuple[int, dict[str, Any], str]) -> tuple[int, dict[str, Any]]:
    init_worker_limits(1)
    return _extract_item(*job)


def _extract_thread_worker(job: tuple[int, dict[str, Any], str]) -> tuple[int, dict[str, Any]]:
    return _extract_item(*job)


def build_cache_for_split(
    jsonl_path: Path,
    synth_root: Path,
    out_npz: Path,
    workers: int = 12,
    limit: Optional[int] = None,
) -> Path:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"Empty split file: {jsonl_path}")

    n = len(rows)
    jobs = [(i, r, str(synth_root)) for i, r in enumerate(rows)]
    ordered: list[Optional[dict[str, Any]]] = [None] * n
    use_cuda = _should_use_cuda_extractor()

    if workers <= 1:
        for i, j in enumerate(jobs, 1):
            idx, res = _extract_thread_worker(j)
            ordered[idx] = res
            if i % 25 == 0 or i == n:
                print(f"[cache] {jsonl_path.stem}: {i}/{n}", flush=True)
    elif use_cuda:
        with ThreadPoolExecutor(max_workers=min(workers, 12)) as ex:
            futs = [ex.submit(_extract_thread_worker, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                idx, res = fut.result()
                ordered[idx] = res
                if i % 50 == 0 or i == n:
                    print(f"[cache-gpu] {jsonl_path.stem}: {i}/{n}", flush=True)
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_extract_worker, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                idx, res = fut.result()
                ordered[idx] = res
                if i % 50 == 0 or i == n:
                    print(f"[cache] {jsonl_path.stem}: {i}/{n}", flush=True)

    valid = [x for x in ordered if x is not None]
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        sample_ids=np.array([x["sample_id"] for x in valid]),
        labels=np.array([x["label_idx"] for x in valid], dtype=np.int64),
        target_classes=np.array([x["target_class"] for x in valid]),
        global_features=np.stack([x["global_features"] for x in valid], axis=0),
        candidate_features=np.stack([x["candidate_features"] for x in valid], axis=0),
        hist3d_log=np.stack([x["hist3d_log"] for x in valid], axis=0),
        flat_patch_tokens=np.stack([x["flat_patch_tokens"] for x in valid], axis=0),
        edge_triplet_tokens=np.stack([x["edge_triplet_tokens"] for x in valid], axis=0),
        cand_chrom2d=np.stack([x["cand_chrom2d"] for x in valid], axis=0),
        cand_prof1d=np.stack([x["cand_prof1d"] for x in valid], axis=0),
        global_feature_names=np.array(valid[0]["global_feature_names"]),
        candidate_feature_names=np.array(valid[0]["candidate_feature_names"]),
    )
    print(f"[cache] Saved {len(valid)} cached representations -> {out_npz}", flush=True)
    return out_npz


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synth-root", type=Path, default=DATA_ROOT_DEFAULT / "synth_clips_v1")
    ap.add_argument("--cache-dir", type=Path, default=DATA_ROOT_DEFAULT / "features_cache")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    workers = max(1, min(args.workers, 16))
    cache_dir = args.cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    gpu_ids = parse_monitor_gpu_ids() if _should_use_cuda_extractor() else None
    with managed_job(cache_dir, "build_feature_cache", num_workers=workers, monitor_gpu_ids=gpu_ids):
        for sp in args.splits:
            jp = args.synth_root / f"{sp}.jsonl"
            if not jp.is_file():
                raise FileNotFoundError(f"Missing {jp}")
            build_cache_for_split(jp, args.synth_root, cache_dir / f"{sp}_cache.npz", workers=workers, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
