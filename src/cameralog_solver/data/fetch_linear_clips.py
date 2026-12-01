"""Sparse 3-frame scene-linear video clip downloader and CIE XYZ (D65) standardizer.

Supported authentic scene-linear sources (all verified reachable on this server):
  1. Netflix Open Content - Sparks (Sony F55 16-bit RAW -> ACES2065-1 AP0 OpenEXR via AWS S3)
  2. HdM-HDR-2014 & HdM-HFR-2017 (Dual ARRI ALEXA 18-stop scene-linear AWG3 OpenEXR via FTP)
  3. ARRI Official FTP (ALEXA 35 / Mini LF AP0 & AWG4 scene-linear OpenEXR reference frames)
  4. Poly Haven 8K HDRIs (strictly excluding CameraLogBench's test-set IDs, rendered with pan/tilt 3-frame motion)

Every clip is standardized into 3 frames (`p25.exr`, `p50.exr`, `p75.exr`) in CIE 1931 XYZ (D65)
with clip-shared exposure scaling so `p50` has log-average luminance Y = 0.18.
"""

from __future__ import annotations

import argparse
import ftplib
import gc
import json
import math
import os
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "4")

import cv2
import numpy as np
import OpenEXR
from cameralogbench import curves

# Use 0 background IlmThreads so OpenEXR runs inline on the caller thread (100% fork-safe in ProcessPoolExecutor)
OpenEXR.set_global_thread_count(0)
_F16_TO_F32_LUT = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)


def _fast_to_f32(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.float16:
        return _F16_TO_F32_LUT[np.ascontiguousarray(a).view(np.uint16)]
    return np.ascontiguousarray(a, dtype=np.float32)

from cameralog_solver import DATA_ROOT_DEFAULT
from cameralog_solver.data.download_benchmark import (
    POLYHAVEN_API,
    POLYHAVEN_EXCLUDE,
    compute_benchmark_polyhaven_blacklist,
)
from cameralog_solver.resources import managed_job

# SMPTE ST 2065-1 AP0 -> CIE XYZ (ACES ~D60 white: x=0.32168, y=0.33767)
AP0_TO_XYZ_ACES = np.array(
    [
        [0.9525523959, 0.0000000000, 0.0000936786],
        [0.3439664498, 0.7281660966, -0.0721325464],
        [0.0000000000, 0.0000000000, 1.0088251844],
    ],
    dtype=np.float64,
)

BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ],
    dtype=np.float64,
)


def _xy_to_xyz(x: float, y: float) -> np.ndarray:
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def build_ap0_to_xyz_d65() -> np.ndarray:
    """Exact AP0 (ACES D60) -> Bradford Chromatic Adaptation -> CIE 1931 XYZ (D65)."""
    w_aces = _xy_to_xyz(0.32168, 0.33767)
    w_d65 = _xy_to_xyz(0.31270, 0.32900)
    cone_src = BRADFORD @ w_aces
    cone_dst = BRADFORD @ w_d65
    cat = np.linalg.inv(BRADFORD) @ np.diag(cone_dst / cone_src) @ BRADFORD
    return (cat @ AP0_TO_XYZ_ACES).astype(np.float64)


AP0_TO_XYZ_D65 = build_ap0_to_xyz_d65()
AWG3_TO_XYZ_D65 = curves.gamut_to_xyz("arri_awg3").astype(np.float64)
AWG4_TO_XYZ_D65 = curves.gamut_to_xyz("arri_awg4").astype(np.float64)
REC709_TO_XYZ_D65 = curves.gamut_to_xyz("rec709").astype(np.float64)

NETFLIX_SPARKS_S3_PREFIX = (
    "s3://download.opencontent.netflix.com/TechblogAssets/Sparks/"
    "sparks_nam_aces_linear_20160905_01_4096x2160/nam/"
)
HDM_FTP_HOST = "hdr-2014.hdm-stuttgart.de"
HDM_FTP_USER = "HdM-HDR-2014"
HDM_FTP_PASS = "Ht%eW84%p="

ARRI_FTP_HOST = "ftp2.arri.de"
ARRI_FTP_USER = "ALEXA"
ARRI_FTP_PASS = "samplefootage"


def read_exr_rgb_float(path: Path) -> np.ndarray:
    """Read half/float OpenEXR into float32 (H, W, 3) RGB/XYZ order using official OpenEXR bindings."""
    try:
        with OpenEXR.File(str(path)) as exr_file:
            ch = exr_file.channels()
            if "RGB" in ch:
                arr = _fast_to_f32(ch["RGB"].pixels)
            elif "RGBA" in ch:
                arr = _fast_to_f32(ch["RGBA"].pixels[..., :3])
            elif all(c in ch for c in ("R", "G", "B")):
                arr = np.stack([_fast_to_f32(ch[c].pixels) for c in ("R", "G", "B")], axis=-1)
            elif "Y" in ch:
                y = _fast_to_f32(ch["Y"].pixels)
                arr = np.repeat(y[..., None], 3, axis=-1)
            else:
                first = _fast_to_f32(next(iter(ch.values())).pixels)
                arr = first[..., :3] if first.ndim == 3 and first.shape[-1] >= 3 else np.repeat(first[..., None], 3, axis=-1)
    except Exception as exc:
        raise IOError(f"Failed to read EXR {path}: {exc}") from exc

    arr = np.nan_to_num(arr, nan=0.0, posinf=65504.0, neginf=0.0)
    return arr


def resize_cap_long(img: np.ndarray, max_long: int = 3840) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_long:
        # Ensure even dimensions for 4:2:2 ProRes downstream
        nh, nw = (h // 2) * 2, (w // 2) * 2
        return img[:nh, :nw]
    scale = max_long / max(h, w)
    nw = max(2, (round(w * scale) // 2) * 2)
    nh = max(2, (round(h * scale) // 2) * 2)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def rgb_to_xyz_d65(rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    m32 = matrix.astype(np.float32)
    return np.einsum("...c,dc->...d", rgb.astype(np.float32, copy=False), m32, optimize=True)


def normalize_xyz_triplet_and_save(
    xyz_frames: list[np.ndarray],
    out_clip_dir: Path,
    clip_id: str,
    source_type: str,
    meta_extra: dict[str, Any],
    max_long: int = 3840,
) -> dict[str, Any]:
    """Scale 3 XYZ frames with a single shared factor so middle frame has log-average Y = 0.18."""
    assert len(xyz_frames) == 3
    resized = [resize_cap_long(f, max_long=max_long) for f in xyz_frames]
    mid_y = resized[1][..., 1]
    pos_y = mid_y[mid_y > 1e-6]
    if pos_y.size < 100:
        raise ValueError(f"Clip {clip_id} has degenerate luminance")
    log_avg = float(np.exp(np.mean(np.log(pos_y.astype(np.float64)))))
    scale = float(0.18 / max(log_avg, 1e-6))

    out_clip_dir.mkdir(parents=True, exist_ok=True)
    positions = ("p25", "p50", "p75")
    rel_paths = []
    for pos, frame_xyz in zip(positions, resized):
        scaled = np.clip(frame_xyz * np.float32(scale), -2.0, 65000.0).astype(np.float16)
        dst = out_clip_dir / f"{pos}.exr"
        hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
        with OpenEXR.File(hdr, {"RGB": np.ascontiguousarray(scaled)}) as out_exr:
            out_exr.write(str(dst))
        rel_paths.append(str(dst))

    y_scaled = resized[1][..., 1] * scale
    p1, p50, p99, p999 = np.percentile(np.maximum(y_scaled, 1e-6), [1, 50, 99, 99.9])
    rec = {
        "clip_id": clip_id,
        "source_type": source_type,
        "frames_xyz_exr": rel_paths,
        "size": [int(resized[1].shape[1]), int(resized[1].shape[0])],
        "log_avg_raw": round(log_avg, 6),
        "exposure_scale": round(scale, 6),
        "stops_above_grey_p999": round(math.log2(max(float(p999), 1e-6) / 0.18), 2),
        "y_percentiles": [round(float(x), 5) for x in (p1, p50, p99, p999)],
        **meta_extra,
    }
    meta_tmp = out_clip_dir / f"clip_meta.json.tmp.{os.getpid()}"
    meta_tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(out_clip_dir / "clip_meta.json")
    return rec


def load_standardized_xyz_exr(path: Path) -> np.ndarray:
    """Inverse of normalize_xyz_triplet_and_save writer: returns float32 CIE XYZ (D65) array (H, W, 3)."""
    return read_exr_rgb_float(path)


def check_dir_quota_gb(quota_root: Optional[Path], max_gb: float) -> tuple[bool, float]:
    """Return `(within_quota, used_gb)` for `quota_root` using fast `du -sk`."""
    if quota_root is None or max_gb <= 0 or not quota_root.exists():
        return True, 0.0
    try:
        res = subprocess.run(
            ["du", "-sk", str(quota_root)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            kb = int(res.stdout.split()[0])
            used_gb = kb / (1024.0 * 1024.0)
            return used_gb < max_gb, used_gb
    except Exception:
        pass
    return True, 0.0


# --------------------------------------------------------------------------- #
# 1. Netflix Open Content - Sparks (AWS S3 ACES2065-1 AP0 EXR)
# --------------------------------------------------------------------------- #
def fetch_netflix_sparks(
    raw_root: Path,
    std_root: Path,
    n_clips: int = 30,
    max_long: int = 3840,
    cleanup_raw: bool = True,
    quota_root: Optional[Path] = None,
    quota_max_gb: float = 156.0,
) -> list[dict[str, Any]]:
    raw_dir = raw_root / "netflix_sparks_aces"
    raw_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["aws", "s3", "ls", "--no-sign-request", "--recursive", NETFLIX_SPARKS_S3_PREFIX],
        capture_output=True,
        text=True,
        check=True,
    )
    # `aws s3 ls --recursive` lines end with the full bucket-relative object key
    exr_keys = sorted(
        line.split(maxsplit=3)[-1].strip()
        for line in res.stdout.splitlines()
        if len(line.split(maxsplit=3)) == 4 and line.strip().lower().endswith(".exr")
    )
    if len(exr_keys) < 30:
        raise RuntimeError(f"Unexpectedly few EXRs in Sparks S3 bucket: {len(exr_keys)}")

    # Partition timeline into non-overlapping segments; take 25%, 50%, 75% within each segment
    seg_len = len(exr_keys) // n_clips
    records: list[dict[str, Any]] = []
    for idx in range(n_clips):
        ok_q, used_gb = check_dir_quota_gb(quota_root, quota_max_gb)
        if not ok_q:
            print(f"[sparks] QUOTA GUARD triggered ({used_gb:.2f} GB >= {quota_max_gb:.2f} GB). Stopping early.", flush=True)
            break
        clip_id = f"sparks_{idx:03d}"
        out_clip_dir = std_root / clip_id
        if all((out_clip_dir / f"{p}.exr").is_file() for p in ("p25", "p50", "p75")):
            print(f"[sparks] Skip existing {clip_id}", flush=True)
            continue
        seg = exr_keys[idx * seg_len : (idx + 1) * seg_len]
        chosen = [seg[len(seg) // 4], seg[len(seg) // 2], seg[(3 * len(seg)) // 4]]
        local_paths: list[Path] = []
        for s3_key in chosen:
            lp = raw_dir / Path(s3_key).name
            if not lp.is_file():
                s3_uri = f"s3://download.opencontent.netflix.com/{s3_key.lstrip('/')}"
                subprocess.run(
                    ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", s3_uri, str(lp)],
                    check=True,
                )
            local_paths.append(lp)
        xyz_triplet = [rgb_to_xyz_d65(read_exr_rgb_float(lp), AP0_TO_XYZ_D65) for lp in local_paths]
        rec = normalize_xyz_triplet_and_save(
            xyz_triplet,
            out_clip_dir,
            clip_id=clip_id,
            source_type="netflix_sparks_aces_f55",
            meta_extra={"scene_group": f"sparks_seg_{idx // 3:02d}", "raw_files": chosen},
            max_long=max_long,
        )
        if cleanup_raw:
            for lp in local_paths:
                lp.unlink(missing_ok=True)
        records.append(rec)
        print(f"[sparks] Standardized {clip_id} ({idx + 1}/{n_clips})", flush=True)
    return records


# --------------------------------------------------------------------------- #
# 2. HdM-HDR-2014 & HdM-HFR-2017 (Dual ARRI ALEXA scene-linear AWG3 EXR)
# --------------------------------------------------------------------------- #
def _ftp_list_dirs_and_exrs(ftp: ftplib.FTP, path: str) -> tuple[list[str], list[str]]:
    ftp.cwd(path)
    names = ftp.nlst()
    exrs = sorted(n for n in names if n.lower().endswith(".exr"))
    subdirs = []
    for n in sorted(names):
        if n in (".", "..") or n.lower().endswith((".exr", ".txt", ".pdf", ".xml", ".zip", ".mp4", ".mov")):
            continue
        try:
            ftp.cwd(f"{path.rstrip('/')}/{n}")
            subdirs.append(n)
            ftp.cwd(path)
        except ftplib.error_perm:
            pass
    return subdirs, exrs


def fetch_hdm_hdr(
    raw_root: Path,
    std_root: Path,
    clips_per_scene: int = 2,
    max_scenes: int = 35,
    max_long: int = 3840,
    cleanup_raw: bool = True,
    quota_root: Optional[Path] = None,
    quota_max_gb: float = 152.0,
) -> list[dict[str, Any]]:
    raw_dir = raw_root / "hdm_hdr_linear"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    top_folders = (
        "/HdM-HDR-2014_Original-HDR-Camera-Footage",
        "/HdM-HFR-2017_Original-HDR-Camera-Footage",
    )
    scene_entries: list[tuple[str, str, list[str]]] = []
    with ftplib.FTP(HDM_FTP_HOST, timeout=45) as ftp:
        ftp.login(HDM_FTP_USER, HDM_FTP_PASS)
        for top in top_folders:
            try:
                subdirs, _ = _ftp_list_dirs_and_exrs(ftp, top)
            except Exception as exc:
                print(f"[hdm] Skip {top}: {exc}", flush=True)
                continue
            for sd in subdirs:
                full_sd = f"{top}/{sd}"
                sub2, exrs = _ftp_list_dirs_and_exrs(ftp, full_sd)
                if exrs:
                    scene_entries.append((sd, full_sd, exrs))
                else:
                    for s2 in sub2:
                        full_s2 = f"{full_sd}/{s2}"
                        _, exrs2 = _ftp_list_dirs_and_exrs(ftp, full_s2)
                        if exrs2:
                            scene_entries.append((f"{sd}_{s2}", full_s2, exrs2))
                if len(scene_entries) >= max_scenes:
                    break
            if len(scene_entries) >= max_scenes:
                break

        for s_idx, (scene_name, remote_dir, exrs) in enumerate(scene_entries[:max_scenes]):
            clean_scene = re.sub(r"[^A-Za-z0-9_]+", "_", scene_name).strip("_").lower()
            n_avail = len(exrs)
            if n_avail < 3:
                continue
            seg_len = max(3, n_avail // clips_per_scene)
            for c_idx in range(clips_per_scene):
                ok_q, used_gb = check_dir_quota_gb(quota_root, quota_max_gb)
                if not ok_q:
                    print(f"[hdm] QUOTA GUARD triggered ({used_gb:.2f} GB >= {quota_max_gb:.2f} GB). Stopping early.", flush=True)
                    return records
                sub_exrs = exrs[c_idx * seg_len : (c_idx + 1) * seg_len]
                if len(sub_exrs) < 3:
                    continue
                clip_id = f"hdm_{clean_scene}_{c_idx:02d}"
                out_clip_dir = std_root / clip_id
                if all((out_clip_dir / f"{p}.exr").is_file() for p in ("p25", "p50", "p75")):
                    continue
                chosen = [
                    sub_exrs[len(sub_exrs) // 4],
                    sub_exrs[len(sub_exrs) // 2],
                    sub_exrs[(3 * len(sub_exrs)) // 4],
                ]
                local_paths: list[Path] = []
                for fn in chosen:
                    lp = raw_dir / clean_scene / fn
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    if not lp.is_file():
                        tmp = lp.with_suffix(".part")
                        with open(tmp, "wb") as fh:
                            ftp.retrbinary(f"RETR {remote_dir}/{fn}", fh.write)
                        tmp.replace(lp)
                    local_paths.append(lp)
                xyz_triplet = [rgb_to_xyz_d65(read_exr_rgb_float(lp), AWG3_TO_XYZ_D65) for lp in local_paths]
                rec = normalize_xyz_triplet_and_save(
                    xyz_triplet,
                    out_clip_dir,
                    clip_id=clip_id,
                    source_type="hdm_dual_alexa_awg3",
                    meta_extra={"scene_group": f"hdm_{clean_scene}", "raw_files": chosen},
                    max_long=max_long,
                )
                if cleanup_raw:
                    for lp in local_paths:
                        lp.unlink(missing_ok=True)
                records.append(rec)
                print(f"[hdm] Standardized {clip_id} (scene {s_idx + 1}/{len(scene_entries)})", flush=True)
    return records


# --------------------------------------------------------------------------- #
# 2b. ARRI Official FTP (ALEXA 35 LogC4 ProRes -> 17-stop XYZ + real_dev_arri)
# --------------------------------------------------------------------------- #
def _ftps_walk_movs(ftps: ftplib.FTP_TLS, path: str, found: list[tuple[str, int]], depth: int = 0, max_found: int = 40) -> None:
    if depth > 4 or len(found) >= max_found:
        return
    try:
        ftps.cwd(path)
        entries = ftps.nlst()
    except Exception:
        return
    for name in sorted(entries):
        if name in (".", "..", ".DS_Store") or len(found) >= max_found:
            continue
        full = f"{path.rstrip('/')}/{name}"
        low = name.lower()
        if low.endswith(".mov"):
            sz = 0
            try:
                sz = int(ftps.size(full) or 0)
            except Exception:
                pass
            found.append((full, sz))
        elif "." not in name:
            _ftps_walk_movs(ftps, full, found, depth + 1, max_found=max_found)


def _extract_3frames_16bit_from_mov(mov_path: Path, max_long: int = 2560) -> list[np.ndarray]:
    """Use ffmpeg to extract 3 evenly spaced (25%, 50%, 75%) 16-bit RGB frames from a ProRes .mov."""
    import shutil
    ffprobe = shutil.which("ffprobe") or "ffprobe"
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,nb_frames,duration",
         "-of", "json", str(mov_path)],
        capture_output=True, text=True, check=True,
    )
    st = json.loads(probe.stdout)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    dur = float(st.get("duration") or 0.0)
    if dur <= 0.1:
        dur = 2.0
    scale = min(1.0, float(max_long) / max(w, h))
    ow = max(2, (int(round(w * scale)) // 2) * 2)
    oh = max(2, (int(round(h * scale)) // 2) * 2)

    frames: list[np.ndarray] = []
    for frac in (0.25, 0.50, 0.75):
        ts = max(0.0, dur * frac)
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "2",
            "-ss", f"{ts:.3f}", "-i", str(mov_path),
            "-frames:v", "1",
            "-vf", f"scale={ow}:{oh}:flags=area",
            "-pix_fmt", "rgb48le", "-f", "rawvideo", "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, check=True)
        expected = ow * oh * 6
        if len(res.stdout) < expected:
            raise RuntimeError(f"Short ffmpeg read on {mov_path}: {len(res.stdout)} < {expected}")
        arr = np.frombuffer(res.stdout[:expected], dtype="<u2").reshape(oh, ow, 3).copy()
        frames.append(arr)
    return frames


def fetch_arri_official(
    raw_root: Path,
    std_root: Path,
    max_files: int = 16,
    max_long: int = 2560,
    cleanup_raw: bool = True,
    quota_root: Optional[Path] = None,
    quota_max_gb: float = 152.0,
) -> list[dict[str, Any]]:
    from cameralogbench.frames import WEBP_LOSSLESS, eval_frame

    raw_dir = raw_root / "arri_official_linear"
    raw_dir.mkdir(parents=True, exist_ok=True)
    real_dev_root = raw_root.parent / "real_dev_arri"
    records: list[dict[str, Any]] = []
    ftps = ftplib.FTP_TLS(timeout=60)
    try:
        ftps.connect(ARRI_FTP_HOST, 21)
        ftps.login(ARRI_FTP_USER, ARRI_FTP_PASS)
        ftps.prot_p()

        a35_movs: list[tuple[str, int]] = []
        for d in ("/ALEXA 35/SUP_1.2/ProRes", "/ALEXA 35/SUP_1.0/ProRes"):
            _ftps_walk_movs(ftps, d, a35_movs, max_found=30)
        lf_movs: list[tuple[str, int]] = []
        for d in ("/ALEXA Mini LF/ProRes", "/ALEXA Mini/ProRes"):
            _ftps_walk_movs(ftps, d, lf_movs, max_found=20)

        # Prefer smaller .mov files (< 1.8 GB) for fast download and low disk footprint
        a35_movs = sorted([m for m in a35_movs if 0 < m[1] <= 2_200_000_000] or a35_movs, key=lambda x: x[1])
        lf_movs = sorted([m for m in lf_movs if 0 < m[1] <= 2_200_000_000] or lf_movs, key=lambda x: x[1])

        jobs = [("arri_logc4", p, sz) for p, sz in a35_movs[:max_files]] + [
            ("arri_logc3", p, sz) for p, sz in lf_movs[: max(4, max_files // 2)]
        ]
        print(f"[arri] Found {len(a35_movs)} ALEXA 35 ProRes + {len(lf_movs)} Mini/LF ProRes; processing {len(jobs)}", flush=True)

        for idx, (curve_id, rpath, sz) in enumerate(jobs):
            ok_q, used_gb = check_dir_quota_gb(quota_root, quota_max_gb)
            if not ok_q:
                print(f"[arri] QUOTA GUARD triggered ({used_gb:.2f} GB >= {quota_max_gb:.2f} GB). Stopping early.", flush=True)
                break
            fn = Path(rpath).name
            stem = re.sub(r"[^A-Za-z0-9_]+", "_", Path(fn).stem).strip("_").lower()
            clip_id = f"arri_{curve_id.split('_')[1]}_{idx:02d}_{stem[:20]}"
            out_clip_dir = std_root / clip_id
            dev_dir = real_dev_root / curve_id / clip_id

            already_std = curve_id == "arri_logc4" and all((out_clip_dir / f"{p}.exr").is_file() for p in ("p25", "p50", "p75"))
            already_dev = all((dev_dir / f"{p}.webp").is_file() for p in ("p25", "p50", "p75"))
            if (curve_id == "arri_logc4" and already_std and already_dev) or (curve_id == "arri_logc3" and already_dev):
                print(f"[arri] Skip existing {clip_id}", flush=True)
                continue

            lp = raw_dir / fn
            try:
                if not lp.is_file():
                    print(f"[arri] Downloading {fn} ({sz / 1e6:.1f} MB)...", flush=True)
                    tmp = lp.with_suffix(".part")
                    with open(tmp, "wb") as fh:
                        ftps.retrbinary(f"RETR {rpath}", fh.write, blocksize=1 << 18)
                    tmp.replace(lp)

                frames_u16 = _extract_3frames_16bit_from_mov(lp, max_long=max_long)

                # Save native real_dev_arri lossless WebP frames for Sim-to-Real diagnostics
                dev_dir.mkdir(parents=True, exist_ok=True)
                for pos, f16 in zip(("p25", "p50", "p75"), frames_u16):
                    bgr8 = eval_frame(f16[..., ::-1])
                    cv2.imwrite(str(dev_dir / f"{pos}.webp"), bgr8, WEBP_LOSSLESS)

                # Only decode 17-stop ALEXA 35 LogC4 into scene-linear CIE XYZ training masters
                if curve_id == "arri_logc4" and not already_std:
                    xyz_triplet = []
                    for f16 in frames_u16:
                        code01 = f16.astype(np.float64) / 65535.0
                        lin_awg4 = curves.decode("arri_logc4", code01)
                        xyz_triplet.append(rgb_to_xyz_d65(lin_awg4.astype(np.float32), AWG4_TO_XYZ_D65))
                    rec = normalize_xyz_triplet_and_save(
                        xyz_triplet,
                        out_clip_dir,
                        clip_id=clip_id,
                        source_type="arri_alexa35_logc4_linear",
                        meta_extra={"scene_group": f"arri_a35_{idx:02d}", "remote_path": rpath},
                        max_long=max_long,
                    )
                    records.append(rec)
                print(f"[arri] Processed {clip_id} ({curve_id})", flush=True)
            except Exception as exc:
                print(f"[arri] WARN failed {fn}: {exc}", flush=True)
            finally:
                if cleanup_raw:
                    lp.unlink(missing_ok=True)
                    lp.with_suffix(".part").unlink(missing_ok=True)
    except Exception as exc:
        print(f"[arri] WARN FTP optional source skipped/partial: {exc}", flush=True)
    finally:
        try:
            ftps.quit()
        except Exception:
            pass
    return records


# --------------------------------------------------------------------------- #
# 3. Poly Haven 8K HDRIs (strictly disjoint from CameraLogBench test scenes)
# --------------------------------------------------------------------------- #
def equirect_pinhole(
    eq_rgb: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    hfov_deg: float = 72.0,
    out_w: int = 2560,
    out_h: int = 1440,
) -> np.ndarray:
    H, W = eq_rgb.shape[:2]
    tx = math.tan(math.radians(hfov_deg) / 2.0)
    ty = tx * out_h / out_w
    xs = (np.arange(out_w, dtype=np.float64) + 0.5) / out_w * 2.0 - 1.0
    ys = (np.arange(out_h, dtype=np.float64) + 0.5) / out_h * 2.0 - 1.0
    x, y = np.meshgrid(xs * tx, -ys * ty)
    d = np.stack([x, y, np.ones_like(x)], axis=-1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    p, q = math.radians(pitch_deg), math.radians(yaw_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(q), 0, math.sin(q)], [0, 1, 0], [-math.sin(q), 0, math.cos(q)]])
    d = d @ (ry @ rx).T
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1.0, 1.0))
    map_x = ((lon / (2.0 * math.pi) + 0.5) * W - 0.5).astype(np.float32)
    map_y = ((0.5 - lat / math.pi) * H - 0.5).astype(np.float32)
    return cv2.remap(eq_rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def fetch_disjoint_polyhaven(
    raw_root: Path,
    std_root: Path,
    blacklist_ids: set[str],
    n_assets: int = 60,
    views_per_asset: int = 2,
    res: str = "4k",
    max_long: int = 2560,
    workers: int = 4,
    cleanup_raw: bool = True,
    quota_root: Optional[Path] = None,
    quota_max_gb: float = 152.0,
    prefer_high_sat: bool = False,
) -> list[dict[str, Any]]:
    raw_dir = raw_root / "polyhaven_views"
    raw_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        f"{POLYHAVEN_API}/assets?t=hdris",
        headers={"User-Agent": "CameraLogSolver/0.1 (research)"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        assets = json.loads(resp.read())

    vibrant_cats = {"night", "urban", "sunset", "sunrise", "clear", "nature", "indoor", "artificial light", "high contrast"}
    dull_cats = {"overcast", "studio", "pure skies", "low contrast"}

    candidates = []
    for aid, meta in sorted(assets.items()):
        if aid in blacklist_ids:
            continue
        cats = set(meta.get("categories", []))
        if cats & POLYHAVEN_EXCLUDE:
            continue
        if prefer_high_sat:
            if all(
                all((std_root / f"ph_{aid}_v{v_idx}" / f"{p}.exr").is_file() for p in ("p25", "p50", "p75"))
                for v_idx in range(views_per_asset)
            ):
                continue
            if (cats & dull_cats) and not (cats & vibrant_cats):
                continue
            score = len(cats & vibrant_cats)
            if score == 0:
                continue
            candidates.append((aid, meta, score))
        else:
            candidates.append((aid, meta, 0))

    if prefer_high_sat:
        candidates.sort(key=lambda x: (-x[2], x[0]))
        step = max(1, len(candidates) // max(1, n_assets))
        selected = [(a, m) for a, m, _ in candidates[::step][:n_assets]]
    else:
        # Evenly sample across alphabetical list for maximum location diversity
        step = max(1, len(candidates) // max(1, n_assets))
        selected = [(a, m) for a, m, _ in candidates[::step][:n_assets]]

    def _process_one(item: tuple[str, dict]) -> list[dict[str, Any]]:
        aid, meta = item
        if all(
            all((std_root / f"ph_{aid}_v{v_idx}" / f"{p}.exr").is_file() for p in ("p25", "p50", "p75"))
            for v_idx in range(views_per_asset)
        ):
            return []
        ok_q, used_gb = check_dir_quota_gb(quota_root, quota_max_gb)
        if not ok_q:
            print(f"[polyhaven] QUOTA GUARD triggered ({used_gb:.2f} GB >= {quota_max_gb:.2f} GB). Skipping {aid}.", flush=True)
            return []
        f_req = urllib.request.Request(
            f"{POLYHAVEN_API}/files/{aid}",
            headers={"User-Agent": "CameraLogSolver/0.1 (research)"},
        )
        with urllib.request.urlopen(f_req, timeout=45) as r:
            files = json.loads(r.read())
        hdri_info = files.get("hdri", {})
        chosen_res = res if res in hdri_info and "exr" in hdri_info[res] else next(iter(hdri_info))
        url = hdri_info[chosen_res]["exr"]["url"]
        lp = raw_dir / f"{aid}_{chosen_res}.exr"
        if not lp.is_file():
            tmp = lp.with_suffix(".part")
            u_req = urllib.request.Request(url, headers={"User-Agent": "CameraLogSolver/0.1 (research)"})
            with urllib.request.urlopen(u_req, timeout=300) as r, open(tmp, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(lp)

        eq_rgb = read_exr_rgb_float(lp)
        out_recs: list[dict[str, Any]] = []
        for v_idx in range(views_per_asset):
            clip_id = f"ph_{aid}_v{v_idx}"
            out_clip_dir = std_root / clip_id
            if all((out_clip_dir / f"{p}.exr").is_file() for p in ("p25", "p50", "p75")):
                continue
            base_yaw = (v_idx * 180.0 + (hash(aid) % 90)) % 360.0
            # Simulate realistic smooth camera pan + slight tilt across p25, p50, p75
            views = [
                equirect_pinhole(eq_rgb, base_yaw - 4.0, -1.0, hfov_deg=72.0, out_w=max_long, out_h=(max_long * 9 // 16 // 2) * 2),
                equirect_pinhole(eq_rgb, base_yaw, 0.0, hfov_deg=72.0, out_w=max_long, out_h=(max_long * 9 // 16 // 2) * 2),
                equirect_pinhole(eq_rgb, base_yaw + 4.0, 1.0, hfov_deg=72.0, out_w=max_long, out_h=(max_long * 9 // 16 // 2) * 2),
            ]
            xyz_triplet = [rgb_to_xyz_d65(v, REC709_TO_XYZ_D65) for v in views]
            rec = normalize_xyz_triplet_and_save(
                xyz_triplet,
                out_clip_dir,
                clip_id=clip_id,
                source_type="polyhaven_disjoint_pan",
                meta_extra={"scene_group": f"ph_{aid}", "categories": meta.get("categories", [])},
                max_long=max_long,
            )
            out_recs.append(rec)
        if cleanup_raw:
            lp.unlink(missing_ok=True)
        del eq_rgb
        gc.collect()
        return out_recs

    all_recs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 8))) as ex:
        futs = {ex.submit(_process_one, it): it[0] for it in selected}
        for i, fut in enumerate(as_completed(futs), 1):
            aid = futs[fut]
            try:
                recs = fut.result()
                all_recs.extend(recs)
                print(f"[polyhaven] {i}/{len(selected)} {aid} -> {len(recs)} clips", flush=True)
            except Exception as exc:
                print(f"[polyhaven] WARN {aid} failed: {exc}", flush=True)
    return all_recs


def rebuild_manifest(std_root: Path, exclude_dark_tail: bool = True) -> Path:
    """Atomically scan standardized_xyz directory and write manifest.jsonl for every complete 3-frame XYZ clip."""
    manifest_path = std_root / "manifest.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        try:
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    existing[row["clip_id"]] = row
        except Exception:
            pass

    # Known low-purity/blackout credits clips in Sparks tail
    dark_tail_ids = {f"sparks_{i:03d}" for i in range(23, 30)}

    rows: list[dict[str, Any]] = []
    for d in sorted(std_root.iterdir()):
        if not d.is_dir():
            continue
        files = [d / "p25.exr", d / "p50.exr", d / "p75.exr"]
        if not all(f.is_file() for f in files):
            continue
        cid = d.name
        if exclude_dark_tail and cid in dark_tail_ids:
            continue
        clip_meta = d / "clip_meta.json"
        if clip_meta.is_file():
            try:
                rec = json.loads(clip_meta.read_text(encoding="utf-8"))
                if exclude_dark_tail and float(rec.get("log_avg_raw", 1.0)) < 1e-4:
                    continue
                rows.append(rec)
                continue
            except Exception:
                pass
        if cid in existing:
            rows.append(existing[cid])
        else:
            prefix = cid.split("_")[0]
            s_group = "_".join(cid.split("_")[:-1]) if "_" in cid else cid
            rows.append(
                {
                    "clip_id": cid,
                    "source_type": prefix,
                    "scene_group": s_group,
                    "frames_xyz_exr": [str(f) for f in files],
                }
            )
    tmp_manifest = std_root / f".manifest.jsonl.tmp.{os.getpid()}"
    with open(tmp_manifest, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_manifest.replace(manifest_path)
    return manifest_path


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    ap.add_argument(
        "--sources",
        nargs="+",
        default=["sparks", "hdm", "arri", "polyhaven"],
        choices=["sparks", "hdm", "arri", "polyhaven"],
    )
    ap.add_argument("--sparks-clips", type=int, default=30)
    ap.add_argument("--hdm-scenes", type=int, default=35)
    ap.add_argument("--arri-files", type=int, default=10)
    ap.add_argument("--polyhaven-assets", type=int, default=60)
    ap.add_argument("--polyhaven-res", default="4k", choices=["2k", "4k", "8k"])
    ap.add_argument("--polyhaven-high-sat", action="store_true", help="Prefer vibrant/non-overcast new Poly Haven assets")
    ap.add_argument("--polyhaven-views", type=int, default=2)
    ap.add_argument("--max-long", type=int, default=2560)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--keep-raw", action="store_true", help="Keep uncropped raw EXR files after XYZ standardization")
    ap.add_argument("--quota-root", type=Path, default=None, help="Optional filesystem root for disk quota enforcement")
    ap.add_argument("--quota-max-gb", type=float, default=152.0, help="Hard ceiling in GB on quota-root (<160GB)")
    args = ap.parse_args(argv)

    raw_root = (args.data_root / "raw_linear_sources").resolve()
    std_root = (raw_root / "standardized_xyz").resolve()
    std_root.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(args.workers, 16))
    cleanup_raw = not args.keep_raw

    with managed_job(raw_root, "fetch_linear_clips", num_workers=workers):
        bl_file = args.data_root / "benchmark" / "polyhaven_blacklist.json"
        if bl_file.is_file():
            blacklist = set(json.loads(bl_file.read_text(encoding="utf-8"))["excluded_polyhaven_ids"])
        else:
            blacklist = set(compute_benchmark_polyhaven_blacklist())

        new_records: list[dict[str, Any]] = []
        source_runners = [
            (
                "sparks",
                lambda: fetch_netflix_sparks(
                    raw_root,
                    std_root,
                    n_clips=args.sparks_clips,
                    max_long=args.max_long,
                    cleanup_raw=cleanup_raw,
                    quota_root=args.quota_root,
                    quota_max_gb=args.quota_max_gb,
                ),
            ),
            (
                "hdm",
                lambda: fetch_hdm_hdr(
                    raw_root,
                    std_root,
                    max_scenes=args.hdm_scenes,
                    max_long=args.max_long,
                    cleanup_raw=cleanup_raw,
                    quota_root=args.quota_root,
                    quota_max_gb=args.quota_max_gb,
                ),
            ),
            (
                "arri",
                lambda: fetch_arri_official(
                    raw_root,
                    std_root,
                    max_files=args.arri_files,
                    max_long=args.max_long,
                    cleanup_raw=cleanup_raw,
                    quota_root=args.quota_root,
                    quota_max_gb=args.quota_max_gb,
                ),
            ),
            (
                "polyhaven",
                lambda: fetch_disjoint_polyhaven(
                    raw_root,
                    std_root,
                    blacklist_ids=blacklist,
                    n_assets=args.polyhaven_assets,
                    views_per_asset=args.polyhaven_views,
                    res=args.polyhaven_res,
                    max_long=args.max_long,
                    workers=workers,
                    cleanup_raw=cleanup_raw,
                    quota_root=args.quota_root,
                    quota_max_gb=args.quota_max_gb,
                    prefer_high_sat=args.polyhaven_high_sat,
                ),
            ),
        ]
        for src_name, fn_run in source_runners:
            if src_name not in args.sources:
                continue
            try:
                new_records.extend(fn_run())
            except Exception as exc:
                print(f"[fetch_linear_clips] ERROR in source '{src_name}': {exc}", flush=True)

        # Persist per-clip metadata and atomically rebuild manifest.jsonl across all concurrent workers
        for r in new_records:
            cdir = std_root / r["clip_id"]
            if cdir.is_dir() and not (cdir / "clip_meta.json").is_file():
                mtmp = cdir / f"clip_meta.json.tmp.{os.getpid()}"
                mtmp.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                mtmp.replace(cdir / "clip_meta.json")
        final_manifest = rebuild_manifest(std_root)
        total = sum(1 for _ in final_manifest.read_text(encoding="utf-8").splitlines() if _.strip())
        print(f"[fetch_linear_clips] Ready: {total} standardized 3-frame CIE XYZ clips -> {final_manifest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
