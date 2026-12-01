"""Download CameraLogBench evaluation dataset (annotations + lossless WebP frames, excluding 276GB videos)
and export the exact source-asset blacklist so training data never overlaps with benchmark sources.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Optional

from huggingface_hub import snapshot_download

from cameralog_solver import DATA_ROOT_DEFAULT
from cameralog_solver.resources import managed_job

EXPECTED_SUBSETS = ("real", "real_chart", "synth_scene", "synth_chart", "reencode")
POLYHAVEN_API = "https://api.polyhaven.com"
POLYHAVEN_QUOTA = (
    ("night", 3),
    ("sunrise-sunset", 3),
    ("indoor", 7),
    ("urban", 5),
    ("nature", 5),
    ("indoor", 1),
)
POLYHAVEN_EXCLUDE = {"pure skies", "studio"}


def compute_benchmark_polyhaven_blacklist(extra_top_k: int = 40) -> list[str]:
    """Reproduce cameralogbench.synth.fetch_sources.polyhaven_rows(24) plus a safety buffer of top assets."""
    req = urllib.request.Request(
        f"{POLYHAVEN_API}/assets?t=hdris",
        headers={"User-Agent": "CameraLogSolver/0.1 (research)"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        assets = json.loads(resp.read())

    ranked = sorted(
        assets.items(),
        key=lambda kv: (-kv[1].get("download_count", 0), kv[0]),
    )
    taken: set[str] = set()
    for cat, quota in POLYHAVEN_QUOTA:
        got = 0
        for aid, meta in ranked:
            cats = set(meta.get("categories", []))
            if got >= quota or aid in taken or cat not in cats or (cats & POLYHAVEN_EXCLUDE):
                continue
            taken.add(aid)
            got += 1
    # Also exclude top-K most downloaded HDRIs across categories to guard against API ranking drift
    for aid, _ in ranked[:extra_top_k]:
        taken.add(aid)
    return sorted(taken)


def verify_benchmark_dir(bench_root: Path) -> dict[str, int]:
    """Verify annotations and frame existence inside <bench_root>/CameraLogBench."""
    clb_dir = bench_root / "CameraLogBench"
    ann_dir = clb_dir / "annotations"
    counts: dict[str, int] = {}
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"Missing annotations directory: {ann_dir}")

    for sub in EXPECTED_SUBSETS:
        ann_file = ann_dir / f"{sub}.jsonl"
        if not ann_file.is_file():
            raise FileNotFoundError(f"Missing annotation file: {ann_file}")
        n_items = 0
        missing_frames = 0
        for line in ann_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            n_items += 1
            inp = row.get("input") or {}
            rels = inp.get("frames_webp") or ([inp["image_webp"]] if inp.get("image_webp") else [])
            for rel in rels:
                if not (clb_dir / rel).is_file():
                    missing_frames += 1
        if missing_frames > 0:
            raise RuntimeError(f"Subset {sub}: {missing_frames} referenced WebP frames missing under {clb_dir}")
        counts[sub] = n_items
    return counts


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_ROOT_DEFAULT / "benchmark",
        help="Destination directory for CameraLogBench evaluation data",
    )
    ap.add_argument("--workers", type=int, default=4, help="Download worker threads (<=16)")
    ap.add_argument("--blacklist-only", action="store_true", help="Only compute and save PolyHaven blacklist")
    args = ap.parse_args(argv)

    out_dir = args.out_dir.resolve()
    workers = max(1, min(args.workers, 16))

    with managed_job(out_dir, "download_benchmark", num_workers=workers):
        blacklist = compute_benchmark_polyhaven_blacklist()
        bl_path = out_dir / "polyhaven_blacklist.json"
        bl_path.write_text(json.dumps({"excluded_polyhaven_ids": blacklist}, indent=2) + "\n", encoding="utf-8")
        print(f"[benchmark] Saved {len(blacklist)} excluded PolyHaven asset IDs -> {bl_path}", flush=True)

        if args.blacklist_only:
            return 0

        print(f"[benchmark] Downloading mediatech-tech/MediaStormBench (CameraLogBench frames+annotations) -> {out_dir}", flush=True)
        snapshot_download(
            repo_id="mediatech-tech/MediaStormBench",
            repo_type="dataset",
            local_dir=str(out_dir),
            allow_patterns=["CameraLogBench/*"],
            ignore_patterns=["CameraLogBench/videos/*"],
            max_workers=workers,
        )
        counts = verify_benchmark_dir(out_dir)
        summary_path = out_dir / "verify_summary.json"
        summary_path.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
        print(f"[benchmark] Verified all subsets: {counts}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
