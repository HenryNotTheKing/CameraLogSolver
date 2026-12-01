"""Zero-semantic physics-informed and 3D radiometric solver for CameraLogBench."""

from __future__ import annotations

import os
from pathlib import Path

# Enforce BLAS/OpenMP thread caps BEFORE numpy/scipy/cv2/torch are imported anywhere
_default_threads = str(max(1, min(int(os.environ.get("NUM_WORKERS", "8")), 16)))
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_var, _default_threads)

__version__ = "0.1.0"

CODE_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT_DEFAULT = Path(os.environ.get("CAMERALOG_DATA_ROOT", str(CODE_ROOT / "data")))
BENCH_REPO_ROOT = Path(
    os.environ.get("CAMERALOGBENCH_ROOT", str(CODE_ROOT.parent / "MediaStormBench" / "CameraLogBench"))
)

# All 14 candidate Log encodings that have published vendor formulas in cameralogbench.curves
CANDIDATE_CURVE_IDS: tuple[str, ...] = (
    "arri_logc3",
    "arri_logc4",
    "sony_slog3",
    "dji_dlog",
    "red_log3g10",
    "canon_clog2",
    "canon_clog3",
    "bmd_film_gen5",
    "apple_log",
    "apple_log2",
    "fuji_flog2",
    "fuji_flog2c",
    "nikon_nlog",
    "kine_log3",
)

ALL_TRAIN_CLASSES: tuple[str, ...] = CANDIDATE_CURVE_IDS + ("not_log",)
