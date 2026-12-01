"""Resource management wrapper with optional shared-server `server_resources.py` integration."""

from __future__ import annotations

import contextlib
import gc
import os
import sys
from pathlib import Path
from typing import Iterator, Optional

DEFAULT_NUM_WORKERS = 16
MAX_NUM_WORKERS = 32

_external_mod = None
_candidate_dirs = [
    os.environ.get("SERVER_RESOURCES_DIR", ""),
    str(Path.home()),
]
for _d in _candidate_dirs:
    if _d and (Path(_d) / "server_resources.py").is_file():
        if _d not in sys.path:
            sys.path.insert(0, _d)
        try:
            import server_resources as _external_mod  # type: ignore
            break
        except Exception:
            _external_mod = None


def clamp_num_workers(num_workers: Optional[int]) -> int:
    if _external_mod is not None:
        return int(_external_mod.clamp_num_workers(num_workers))
    if num_workers is None:
        return DEFAULT_NUM_WORKERS
    return max(1, min(int(num_workers), MAX_NUM_WORKERS))


def parse_monitor_gpu_ids() -> list[int]:
    if _external_mod is not None:
        return list(_external_mod.parse_monitor_gpu_ids())
    raw = os.environ.get("CUDA_GPU_IDS") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    ids: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok.isdigit():
            ids.append(int(tok))
    return ids


def init_worker_limits(num_workers: Optional[int] = None) -> int:
    """Apply thread caps (<=16 by default, <=32 max) for main or child processes."""
    target = num_workers if num_workers is not None else int(
        os.environ.get("NUM_WORKERS", DEFAULT_NUM_WORKERS)
    )
    target = min(clamp_num_workers(target), MAX_NUM_WORKERS)
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    if _external_mod is not None:
        n = int(_external_mod.apply_cpu_thread_limits(target))
    else:
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ[var] = str(target)
        n = target
    try:
        import cv2

        cv2.setNumThreads(min(4, n))
    except Exception:
        pass
    return n


def release_gpu_memory() -> None:
    """Explicitly release Python references and PyTorch CUDA cache."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


@contextlib.contextmanager
def managed_job(
    output_dir: str | Path,
    tag: str,
    *,
    num_workers: int = DEFAULT_NUM_WORKERS,
    monitor_gpu_ids: Optional[list[int]] = None,
) -> Iterator[Optional[object]]:
    """Context manager for worker thread capping, optional monitoring, and GPU cleanup."""
    out_str = str(output_dir)
    os.makedirs(out_str, exist_ok=True)
    init_worker_limits(num_workers)
    monitor = (
        _external_mod.start_resource_monitor(out_str, tag, monitor_gpu_ids=monitor_gpu_ids)
        if _external_mod is not None
        else None
    )
    try:
        yield monitor
    finally:
        release_gpu_memory()
        if monitor is not None:
            monitor.stop()
