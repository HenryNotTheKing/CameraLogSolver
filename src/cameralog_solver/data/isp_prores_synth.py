"""Full-chain physical camera ISP + 10-bit ProRes 4:2:2 synthesis pipeline.

Bridges the Sim-to-Real gap between raw scene-linear OpenEXR sequences and authentic camera Log clips:
  1. Optical veiling glare (uniform lens scatter floor + wide-angle halo)
  2. Wide-range free exposure (-3.5 to +3.0 stops) with subtle inter-frame breathing
  3. Pre-white-balance raw sensor simulation:
     - Projection to perturbed camera-native spectral space (metameric error ~0.008 in CIE xy)
     - Inverse white-balance gains -> per-channel full-well saturation & soft highlight shoulder
     - ISO-dependent Poisson shot noise + Gaussian read noise + subtle row banding
     - Optional Bayer RGGB mosaic -> Edge-Aware demosaicing -> spatial bilateral NR & micro-sharpen
     - Imperfect white-balance restoration
  4. Conversion to target native wide gamut + official vendor Log OETF
     - Covers all 14 published encodings (LogC3 full EI table, D-Log EI clip table, Video-levels variant)
     - Diverse `not_log` negatives: graded Rec.709, S-curve look, fake-log flat look, BT.2100 HLG, Gamma 2.2
  5. Authentic 10-bit 4:2:2 Apple ProRes (`prores_ks yuv422p10le`) encode/decode round-trip via ffmpeg,
     followed by exact CameraLogBench frame extraction (`INTER_AREA` 1920 on 16-bit -> `>> 8` lossless WebP).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from cameralogbench import curves
from cameralogbench.frames import EVAL_LONG, WEBP_LOSSLESS, eval_frame
from cameralogbench.graded import balance, soft_knee
from cameralogbench.synth.colorops import fake_log_encode, rec709_oetf

from cameralog_solver import ALL_TRAIN_CLASSES, CANDIDATE_CURVE_IDS, DATA_ROOT_DEFAULT
from cameralog_solver.data.fetch_linear_clips import load_standardized_xyz_exr
from cameralog_solver.resources import init_worker_limits, managed_job, parse_monitor_gpu_ids

FFMPEG_BIN = shutil.which("ffmpeg") or "ffmpeg"
_GPU_SYNTH_LOCK = threading.Lock()
_CURVE_LUT_CACHE: dict[tuple[str, Optional[int]], Any] = {}

# Approximate generic CMOS sensor native primaries (wider than Rec.2020, positive sensitivity lobes)
XYZ_TO_GENERIC_SENSOR = curves.xyz_to_gamut("arri_awg4").astype(np.float64)
GENERIC_SENSOR_TO_XYZ = curves.gamut_to_xyz("arri_awg4").astype(np.float64)
XYZ_TO_REC709 = curves.xyz_to_gamut("rec709").astype(np.float64)
XYZ_TO_REC2020 = curves.xyz_to_gamut("rec2020").astype(np.float64)

LOGC3_EIS = tuple(sorted(curves.LOGC3_PARAMS.keys()))
DLOG_EIS = (200, 320, 400, 500, 640, 800, 1600, 3200)
NOT_LOG_STYLES = ("rec709", "look", "flat", "hlg", "gamma22")


_LUT_X_MIN = -0.008
_LUT_X_MAX = 512.0
_LUT_N = 65536
_LUT_W_MIN = float(np.sign(_LUT_X_MIN) * np.log1p(abs(_LUT_X_MIN) * 512.0))
_LUT_W_MAX = float(np.sign(_LUT_X_MAX) * np.log1p(abs(_LUT_X_MAX) * 512.0))
_LUT_INV_DW = float((_LUT_N - 1) / (_LUT_W_MAX - _LUT_W_MIN))


def _should_use_cuda_synth() -> bool:
    if os.environ.get("CAMERALOG_DISABLE_GPU_SYNTH") == "1":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _get_1d_lut_cuda(curve_key: str, ei_used: Optional[int], dev: Any, torch_mod: Any) -> Any:
    cache_k = (curve_key, ei_used)
    cached = _CURVE_LUT_CACHE.get(cache_k)
    if cached is not None and cached.device == dev:
        return cached
    w_grid = np.linspace(_LUT_W_MIN, _LUT_W_MAX, _LUT_N, dtype=np.float64)
    x_grid = np.sign(w_grid) * np.expm1(np.abs(w_grid)) / 512.0
    if curve_key == "__flat__":
        y_grid = np.clip(fake_log_encode(np.maximum(x_grid, 0.0)), 0.0, 1.0)
    elif curve_key == "__rec709__":
        y_grid = np.clip(rec709_oetf(np.maximum(x_grid, 0.0)), 0.0, 1.0)
    else:
        y_grid = np.asarray(curves.encode(curve_key, x_grid, ei_used), dtype=np.float64)
    lut_t = torch_mod.from_numpy(y_grid.astype(np.float32)).to(dev)
    _CURVE_LUT_CACHE[cache_k] = lut_t
    return lut_t


def _eval_1d_lut_cuda(x_t: Any, lut_t: Any, torch_mod: Any) -> Any:
    x_clean = torch_mod.nan_to_num(x_t, nan=0.0, posinf=_LUT_X_MAX, neginf=_LUT_X_MIN)
    w_val = torch_mod.sign(x_clean) * torch_mod.log1p(torch_mod.abs(x_clean) * 512.0)
    pos = torch_mod.clamp((w_val - _LUT_W_MIN) * _LUT_INV_DW, 0.0, float(_LUT_N - 1.01))
    i0 = torch_mod.clamp(pos.to(torch_mod.int64), 0, _LUT_N - 2)
    frac = torch_mod.clamp(pos - i0.float(), 0.0, 1.0)
    return lut_t[i0] + frac * (lut_t[i0 + 1] - lut_t[i0])


def _gaussian_blur_hwc_cuda(img_hwc: Any, sigma: float, torch_mod: Any, F_mod: Any) -> Any:
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch_mod.arange(-radius, radius + 1, dtype=torch_mod.float32, device=img_hwc.device)
    k1d = torch_mod.exp(-0.5 * (coords / max(sigma, 1e-4)) ** 2)
    k1d = k1d / k1d.sum()
    x = img_hwc.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    kh = k1d.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    x = F_mod.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F_mod.conv2d(x, kh, groups=3)
    x = F_mod.pad(x, (0, 0, radius, radius), mode="reflect")
    x = F_mod.conv2d(x, kv, groups=3)
    return x.squeeze(0).permute(1, 2, 0)


def _bayer_demosaic_and_denoise_cuda(
    pos_raw: Any,
    nr_strength: float,
    sharpen_amount: float,
    torch_mod: Any,
    F_mod: Any,
) -> Any:
    h, w = pos_raw.shape[:2]
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    rgb = pos_raw[:h2, :w2]
    max_val = float(max(float(rgb.max().item()), 1.0))
    norm = torch_mod.clamp(torch_mod.round((rgb / max_val) * 65535.0), 0.0, 65535.0) / 65535.0 * max_val

    mosaic = torch_mod.empty((h2, w2), dtype=torch_mod.float32, device=rgb.device)
    mosaic[0::2, 0::2] = norm[0::2, 0::2, 0]  # R
    mosaic[0::2, 1::2] = norm[0::2, 1::2, 1]  # G
    mosaic[1::2, 0::2] = norm[1::2, 0::2, 1]  # G
    mosaic[1::2, 1::2] = norm[1::2, 1::2, 2]  # B

    mp = F_mod.pad(mosaic.unsqueeze(0).unsqueeze(0), (2, 2, 2, 2), mode="reflect").squeeze(0).squeeze(0)
    mc = mp[2 : 2 + h2, 2 : 2 + w2]
    ml1, mr1 = mp[2 : 2 + h2, 1 : 1 + w2], mp[2 : 2 + h2, 3 : 3 + w2]
    mu1, md1 = mp[1 : 1 + h2, 2 : 2 + w2], mp[3 : 3 + h2, 2 : 2 + w2]
    ml2, mr2 = mp[2 : 2 + h2, 0:w2], mp[2 : 2 + h2, 4 : 4 + w2]
    mu2, md2 = mp[0:h2, 2 : 2 + w2], mp[4 : 4 + h2, 2 : 2 + w2]

    dh = torch_mod.abs(ml1 - mr1) + torch_mod.abs(2.0 * mc - ml2 - mr2)
    dv = torch_mod.abs(mu1 - md1) + torch_mod.abs(2.0 * mc - mu2 - md2)
    wh = dv / (dh + dv + 1e-6)
    g_ea = wh * (0.5 * (ml1 + mr1)) + (1.0 - wh) * (0.5 * (mu1 + md1))

    g_full = mosaic.clone()
    g_full[0::2, 0::2] = g_ea[0::2, 0::2]
    g_full[1::2, 1::2] = g_ea[1::2, 1::2]

    # Color-difference bilinear interpolation for R - G and B - G
    dr_sub = mosaic[0::2, 0::2] - g_full[0::2, 0::2]  # (h2/2, w2/2)
    dr_p = F_mod.pad(dr_sub.unsqueeze(0).unsqueeze(0), (0, 1, 0, 1), mode="replicate").squeeze(0).squeeze(0)
    dr_full = torch_mod.empty_like(g_full)
    dr_full[0::2, 0::2] = dr_p[:-1, :-1]
    dr_full[0::2, 1::2] = 0.5 * (dr_p[:-1, :-1] + dr_p[:-1, 1:])
    dr_full[1::2, 0::2] = 0.5 * (dr_p[:-1, :-1] + dr_p[1:, :-1])
    dr_full[1::2, 1::2] = 0.25 * (dr_p[:-1, :-1] + dr_p[:-1, 1:] + dr_p[1:, :-1] + dr_p[1:, 1:])

    db_sub = mosaic[1::2, 1::2] - g_full[1::2, 1::2]
    db_p = F_mod.pad(db_sub.unsqueeze(0).unsqueeze(0), (1, 0, 1, 0), mode="replicate").squeeze(0).squeeze(0)
    db_full = torch_mod.empty_like(g_full)
    db_full[1::2, 1::2] = db_p[1:, 1:]
    db_full[1::2, 0::2] = 0.5 * (db_p[1:, :-1] + db_p[1:, 1:])
    db_full[0::2, 1::2] = 0.5 * (db_p[:-1, 1:] + db_p[1:, 1:])
    db_full[0::2, 0::2] = 0.25 * (db_p[:-1, :-1] + db_p[:-1, 1:] + db_p[1:, :-1] + db_p[1:, 1:])

    out = torch_mod.clamp(torch_mod.stack([g_full + dr_full, g_full, g_full + db_full], dim=-1), min=0.0)

    if nr_strength > 0.05:
        sigma = 0.35 + 0.75 * nr_strength
        smooth = _gaussian_blur_hwc_cuda(out, sigma, torch_mod, F_mod)
        diff = torch_mod.mean(torch_mod.abs(out - smooth), dim=-1, keepdim=True)
        edge_w = torch_mod.clamp(diff / (0.02 * max_val + 1e-5), 0.0, 1.0)
        out = edge_w * out + (1.0 - edge_w) * (0.25 * out + 0.75 * smooth)

    if sharpen_amount > 0.02:
        blur = _gaussian_blur_hwc_cuda(out, 1.0, torch_mod, F_mod)
        out = torch_mod.clamp(out + sharpen_amount * (out - blur), min=0.0)

    return out


def _soft_knee_cuda(x: Any, knee: float, width: float, torch_mod: Any) -> Any:
    over = torch_mod.clamp(x - knee, min=0.0)
    return torch_mod.where(x <= knee, x, knee + over / (1.0 + over / width))


def _balance_cuda(lin: Any, wb_strength: float, target_median: float, torch_mod: Any) -> Any:
    luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    flat_luma = luma.reshape(-1)
    step = max(1, flat_luma.numel() // 500_000)
    q_lo_hi = torch_mod.quantile(flat_luma[::step], torch_mod.tensor([0.05, 0.95], device=lin.device))
    mid = (luma >= q_lo_hi[0]) & (luma <= q_lo_hi[1])
    if bool(mid.any().item()):
        means = lin[mid].mean(dim=0) + 1e-6
        gains = torch_mod.clamp((means[1] / means) ** wb_strength, 0.5, 2.0)
        lin = lin * gains[None, None, :]
        luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    med_val = float(torch_mod.median(luma.reshape(-1)[::step]).item())
    scale = float(np.clip(target_median / max(med_val, 1e-6), 0.25, 4.0))
    return lin * scale


def _row_normalized_perturbation(rng: np.random.Generator, scale: float = 0.035) -> np.ndarray:
    """Random 3x3 color-matrix perturbation that preserves neutral D65 white [1, 1, 1] -> [1, 1, 1]
    while introducing realistic camera metameric errors (~0.006-0.012 in xy) on saturated colours.
    """
    delta = rng.normal(0.0, scale, size=(3, 3))
    delta -= delta.sum(axis=1, keepdims=True) / 3.0
    mat = np.eye(3, dtype=np.float64) + delta
    return mat


def apply_veiling_glare(xyz: np.ndarray, rng: np.random.Generator, glare_frac: float, halo_frac: float) -> np.ndarray:
    """Simulate internal lens reflections lifting deep shadows above theoretical zero."""
    pos = np.maximum(xyz, 0.0)
    mean_xyz = pos.mean(axis=(0, 1), keepdims=True)
    out = pos + np.float32(glare_frac) * mean_xyz
    if halo_frac > 1e-5:
        h, w = pos.shape[:2]
        small = cv2.resize(pos, (max(16, w // 16), max(16, h // 16)), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(small, (0, 0), sigmaX=5.0)
        halo = cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
        out = out + np.float32(halo_frac) * halo
    return out


def bayer_demosaic_and_isp_denoise(
    sensor_rgb: np.ndarray,
    rng: np.random.Generator,
    nr_strength: float,
    sharpen_amount: float,
) -> np.ndarray:
    """Simulate RGGB mosaic -> Edge-Aware demosaic -> spatial denoising & subtle sharpening."""
    h, w = sensor_rgb.shape[:2]
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    rgb = sensor_rgb[:h2, :w2]
    max_val = float(max(rgb.max(), 1.0))
    norm_u16 = np.clip(np.rint((rgb / max_val) * 65535.0), 0, 65535).astype(np.uint16)

    # Pack RGGB mosaic (OpenCV COLOR_BAYER_BG2RGB_EA expects RGGB layout due to OpenCV's historic naming)
    mosaic = np.empty((h2, w2), dtype=np.uint16)
    mosaic[0::2, 0::2] = norm_u16[0::2, 0::2, 0]  # R
    mosaic[0::2, 1::2] = norm_u16[0::2, 1::2, 1]  # G
    mosaic[1::2, 0::2] = norm_u16[1::2, 0::2, 1]  # G
    mosaic[1::2, 1::2] = norm_u16[1::2, 1::2, 2]  # B

    demosaiced_u16 = cv2.cvtColor(mosaic, cv2.COLOR_BAYER_BG2RGB_EA)
    out = (demosaiced_u16.astype(np.float32) / 65535.0) * np.float32(max_val)

    if nr_strength > 0.05:
        sigma = 0.35 + 0.75 * nr_strength
        smooth = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
        # Edge-preserving blend: denoise flat regions more strongly than high-gradient edges
        diff = np.mean(np.abs(out - smooth), axis=-1, keepdims=True)
        edge_w = np.clip(diff / (0.02 * max_val + 1e-5), 0.0, 1.0)
        out = edge_w * out + (1.0 - edge_w) * (0.25 * out + 0.75 * smooth)

    if sharpen_amount > 0.02:
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0)
        out = np.maximum(out + np.float32(sharpen_amount) * (out - blur), 0.0)

    return out


def hlg_oetf(linear_rec2020: np.ndarray) -> np.ndarray:
    """ITU-R BT.2100 Hybrid Log-Gamma OETF (hard negative that looks flat like camera Log)."""
    x = np.clip(linear_rec2020 / 12.0, 0.0, 1.0)
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.5 - a * np.log(4.0 * a)
    return np.where(x <= 1.0 / 12.0, np.sqrt(3.0 * x), a * np.log(np.maximum(12.0 * x - b, 1e-12)) + c)


def prores_422_roundtrip_16bit(frames_rgb16: list[np.ndarray], profile: int = 3) -> list[np.ndarray]:
    """Encode 16-bit RGB frames through real Apple ProRes 4:2:2 10-bit (`yuv422p10le`) and decode back to RGB48."""
    if not frames_rgb16:
        return []
    h, w = frames_rgb16[0].shape[:2]
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    trimmed = [np.ascontiguousarray(f[:h2, :w2], dtype=">u2") for f in frames_rgb16]
    raw_in = b"".join(f.tobytes() for f in trimmed)

    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    fd, mov_tmp = tempfile.mkstemp(prefix="cameralog_prores_", suffix=".mov", dir=shm_dir)
    os.close(fd)
    try:
        enc_cmd = [
            FFMPEG_BIN,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48be",
            "-s",
            f"{w2}x{h2}",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-c:v",
            "prores_ks",
            "-profile:v",
            str(profile),
            "-pix_fmt",
            "yuv422p10le",
            mov_tmp,
        ]
        subprocess.run(enc_cmd, input=raw_in, capture_output=True, check=True)

        dec_cmd = [
            FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            mov_tmp,
            "-pix_fmt",
            "rgb48be",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        dec_res = subprocess.run(dec_cmd, capture_output=True, check=True)
    finally:
        try:
            os.unlink(mov_tmp)
        except OSError:
            pass

    frame_bytes = h2 * w2 * 6
    n_frames = len(trimmed)
    if len(dec_res.stdout) < frame_bytes * n_frames:
        raise RuntimeError(f"ProRes decode short read: {len(dec_res.stdout)} < {frame_bytes * n_frames}")

    out: list[np.ndarray] = []
    for i in range(n_frames):
        buf = dec_res.stdout[i * frame_bytes : (i + 1) * frame_bytes]
        arr = np.frombuffer(buf, dtype=">u2").reshape(h2, w2, 3).astype(np.uint16)
        out.append(arr)
    return out


def synthesize_clip_from_xyz(
    xyz_frames: list[np.ndarray],
    target_class: str,
    rng: np.random.Generator,
    use_prores_codec: bool = True,
    use_bayer_isp: bool = True,
    return_u16_bgr: bool = False,
    return_pure_u16_bgr: bool = False,
) -> Any:
    """Render a 3-frame (or 1-frame) 8-bit BGR lossless-ready image list + metadata for `target_class`."""
    # 1. Clip-level physical camera parameters
    has_deep_black = bool(rng.random() < 0.30)
    glare_frac = float(rng.uniform(0.0, 2e-5) if has_deep_black else np.exp(rng.uniform(np.log(1e-4), np.log(5.0e-3))))
    halo_frac = float(0.0 if has_deep_black else rng.uniform(0.0005, 0.010))
    base_exp_stops = float(np.clip(rng.normal(0.0, 1.35), -3.5, 3.0))
    # Scene-linear CIE XYZ chroma boost around D65 (preserves luminance Y and D65 white, bridges real saturation range)
    scene_sat_boost = float(rng.uniform(0.95, 1.95)) if rng.random() < 0.80 else 1.0

    # White balance & camera metameric matrix
    r_gain = float(rng.uniform(1.25, 2.30))
    b_gain = float(rng.uniform(1.25, 2.30))
    wb_gains = np.array([r_gain, 1.0, b_gain], dtype=np.float64)
    wb_residual = np.array(
        [rng.uniform(0.96, 1.04), 1.0, rng.uniform(0.96, 1.04)],
        dtype=np.float64,
    )
    metameric_mat = _row_normalized_perturbation(rng, scale=0.032)

    # ISO & noise parameters (aligned with real camera 3DNR & oversampling floor noise 0.0008..0.0045)
    iso = int(rng.choice([100, 160, 200, 250, 400, 500, 640, 800, 1250, 1600, 3200]))
    iso_factor = iso / 800.0
    poisson_electrons = float(2400.0 / max(iso_factor, 0.20))
    read_noise_std = float(0.00028 * (iso_factor ** 0.75))
    row_noise_std = float(0.00008 * (iso_factor ** 0.70))
    nr_strength = float(rng.uniform(0.15, 0.90))
    sharpen_amount = float(rng.uniform(0.0, 0.16))

    # Curve-specific EI & full-well saturation ceiling
    ei_used: Optional[int] = None
    if target_class == "arri_logc3":
        ei_used = int(rng.choice(LOGC3_EIS))
        clip_lin_nom = float(curves.decode("arri_logc3", curves.LOGC3_CLIP_CODE[ei_used], ei_used))
    elif target_class == "dji_dlog":
        ei_used = int(rng.choice(DLOG_EIS))
        if rng.random() < 0.75 and ei_used in curves.DLOG_X9_CLIP_CV10:
            clip_lin_nom = float(curves.decode("dji_dlog", curves.DLOG_X9_CLIP_CV10[ei_used] / 1023.0, ei_used))
        else:
            clip_lin_nom = float(0.18 * (2.0 ** rng.uniform(6.5, 8.8)))
            ei_used = None
    else:
        # Realistic sensor saturation: 6.0 to 10.2 stops above middle grey
        stops_headroom = float(rng.uniform(6.0, 10.2))
        clip_lin_nom = float(0.18 * (2.0 ** stops_headroom))

    video_levels = bool(target_class == "bmd_film_gen5" and rng.random() < 0.30)
    not_log_style = str(rng.choice(NOT_LOG_STYLES)) if target_class == "not_log" else None
    downsample_half_4k_equiv = bool(rng.random() < 0.65)
    drift_list = [float(rng.uniform(-0.10, 0.10)) if i > 0 else 0.0 for i in range(len(xyz_frames))]
    wb_str_nl = float(rng.uniform(0.4, 0.9))
    tgt_med_nl = float(rng.uniform(0.11, 0.22))
    c_gain_nl = float(rng.uniform(1.10, 1.28))
    sat_nl = float(rng.uniform(1.05, 1.25))
    cast_s_nl = rng.uniform(-0.03, 0.03, size=(1, 1, 3)).astype(np.float32)
    cast_h_nl = rng.uniform(-0.03, 0.03, size=(1, 1, 3)).astype(np.float32)
    gpu_seed = int(rng.integers(0, 2**31 - 1))

    frames_u16_rgb: list[np.ndarray] = []
    if _should_use_cuda_synth():
        import torch
        import torch.nn.functional as F

        cam_mat_np = (metameric_mat @ XYZ_TO_GENERIC_SENSOR).T.astype(np.float32)
        gen_to_xyz_np = GENERIC_SENSOR_TO_XYZ.T.astype(np.float32)
        wb_gains_np = wb_gains.astype(np.float32)
        wb_restore_np = (wb_gains * wb_residual).astype(np.float32)
        raw_well = float(clip_lin_nom / float(np.min(wb_gains)))
        knee = 0.92 * raw_well

        with torch.no_grad(), _GPU_SYNTH_LOCK:
            dev = torch.device("cuda")
            gen = torch.Generator(device=dev)
            gen.manual_seed(gpu_seed)

            cam_mat_t = torch.from_numpy(cam_mat_np).to(dev)
            gen_to_xyz_t = torch.from_numpy(gen_to_xyz_np).to(dev)
            wb_g_t = torch.from_numpy(wb_gains_np).to(dev)
            wb_rest_t = torch.from_numpy(wb_restore_np).to(dev)

            if target_class == "not_log":
                m2020_t = torch.from_numpy(XYZ_TO_REC2020.T.astype(np.float32)).to(dev)
                m709_t = torch.from_numpy(XYZ_TO_REC709.T.astype(np.float32)).to(dev)
                lut_flat = _get_1d_lut_cuda("__flat__", None, dev, torch) if not_log_style == "flat" else None
                lut_709 = _get_1d_lut_cuda("__rec709__", None, dev, torch) if not_log_style in ("rec709", "look") else None
                cast_s_t = torch.from_numpy(cast_s_nl).to(dev)
                cast_h_t = torch.from_numpy(cast_h_nl).to(dev)
            else:
                gamut_id = curves.curve_gamut(target_class) or "rec709"
                xyz_to_nat_t = torch.from_numpy(curves.xyz_to_gamut(gamut_id).T.astype(np.float32)).to(dev)
                lut_curve = _get_1d_lut_cuda(target_class, ei_used, dev, torch)

            d65_ratio_t = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32, device=dev).view(1, 1, 3)
            for f_idx, xyz_orig in enumerate(xyz_frames):
                exp_mult = float(2.0 ** (base_exp_stops + drift_list[f_idx]))
                xyz_t = torch.from_numpy(np.ascontiguousarray(xyz_orig, dtype=np.float32)).to(dev)
                xyz_t = torch.nan_to_num(xyz_t, nan=0.0, posinf=500.0, neginf=0.0) * exp_mult
                pos_t = torch.clamp(xyz_t, min=0.0)
                if abs(scene_sat_boost - 1.0) > 1e-3:
                    neutral_t = pos_t[..., 1:2] * d65_ratio_t
                    pos_t = torch.maximum(neutral_t + scene_sat_boost * (pos_t - neutral_t), 0.02 * neutral_t)
                out_xyz = pos_t + glare_frac * pos_t.mean(dim=(0, 1), keepdim=True)
                if halo_frac > 1e-5:
                    h_f, w_f = pos_t.shape[:2]
                    sh, sw = max(16, h_f // 16), max(16, w_f // 16)
                    small = F.interpolate(pos_t.permute(2, 0, 1).unsqueeze(0), size=(sh, sw), mode="area").squeeze(0).permute(1, 2, 0)
                    blur = _gaussian_blur_hwc_cuda(small, 5.0, torch, F)
                    halo = F.interpolate(blur.permute(2, 0, 1).unsqueeze(0), size=(h_f, w_f), mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0)
                    out_xyz = out_xyz + halo_frac * halo

                cam_lin = torch.clamp(out_xyz @ cam_mat_t, min=0.0)
                raw_sig = cam_lin / wb_g_t[None, None, :]
                over = torch.clamp(raw_sig - knee, min=0.0)
                raw_clipped = torch.where(
                    raw_sig <= knee,
                    raw_sig,
                    knee + (raw_well - knee) * torch.tanh(over / max(raw_well - knee, 1e-6)),
                )
                raw_clipped = torch.clamp(raw_clipped, max=raw_well)

                lam = torch.clamp(raw_clipped, min=0.0) * poisson_electrons
                z_shot = torch.randn(lam.shape, dtype=torch.float32, device=dev, generator=gen)
                noisy_raw = (lam + torch.sqrt(torch.clamp(lam, min=1e-8)) * z_shot) / poisson_electrons
                noisy_raw = noisy_raw + read_noise_std * torch.randn(raw_clipped.shape, dtype=torch.float32, device=dev, generator=gen)
                noisy_raw = noisy_raw + row_noise_std * torch.randn((raw_clipped.shape[0], 1, 3), dtype=torch.float32, device=dev, generator=gen)
                noisy_raw = torch.clamp(noisy_raw, min=-0.002)

                if use_bayer_isp:
                    pos_raw = torch.clamp(noisy_raw, min=0.0)
                    neg_part = noisy_raw - pos_raw
                    h2, w2 = (pos_raw.shape[0] // 2) * 2, (pos_raw.shape[1] // 2) * 2
                    isp_raw = _bayer_demosaic_and_denoise_cuda(pos_raw, nr_strength, sharpen_amount, torch, F) + neg_part[:h2, :w2]
                else:
                    isp_raw = noisy_raw

                wb_cam = isp_raw * wb_rest_t[None, None, :]
                xyz_obs = wb_cam @ gen_to_xyz_t

                if target_class == "not_log":
                    if not_log_style == "hlg":
                        lin2020 = torch.clamp(xyz_obs @ m2020_t, min=0.0)
                        xh = torch.clamp(lin2020 / 12.0, 0.0, 1.0)
                        a_h = 0.17883277
                        b_h = 1.0 - 4.0 * a_h
                        c_h = float(0.5 - a_h * np.log(4.0 * a_h))
                        code_t = torch.where(
                            xh <= (1.0 / 12.0),
                            torch.sqrt(3.0 * xh),
                            a_h * torch.log(torch.clamp(12.0 * xh - b_h, min=1e-12)) + c_h,
                        )
                        code_t = torch.clamp(code_t, 0.0, 1.0)
                    else:
                        lin709 = torch.clamp(xyz_obs @ m709_t, min=0.0)
                        lin709 = _balance_cuda(lin709, wb_str_nl, tgt_med_nl, torch)
                        if not_log_style == "flat":
                            code_t = torch.clamp(_eval_1d_lut_cuda(lin709, lut_flat, torch), 0.0, 1.0)
                        elif not_log_style == "gamma22":
                            sk = _soft_knee_cuda(lin709, 0.75, 0.6, torch)
                            code_t = torch.clamp(torch.pow(torch.clamp(sk, min=0.0), 1.0 / 2.2), 0.0, 1.0)
                        elif not_log_style == "rec709":
                            sk = _soft_knee_cuda(lin709, 0.70, 0.6, torch)
                            code_t = torch.clamp(_eval_1d_lut_cuda(sk, lut_709, torch), 0.0, 1.0)
                        else:
                            sk = _soft_knee_cuda(lin709, 0.70, 0.6, torch)
                            yt = torch.clamp(_eval_1d_lut_cuda(sk, lut_709, torch), 0.0, 1.0)
                            dy = yt - 0.5
                            yt = 0.5 + dy * c_gain_nl - (c_gain_nl - 1.0) * (dy * dy * dy) * 4.0
                            luma_y = 0.2126 * yt[..., :1] + 0.7152 * yt[..., 1:2] + 0.0722 * yt[..., 2:]
                            yt = luma_y + (yt - luma_y) * sat_nl
                            shd = torch.clamp(1.0 - 2.0 * luma_y, 0.0, 1.0)
                            hil = torch.clamp(2.0 * luma_y - 1.0, 0.0, 1.0)
                            code_t = torch.clamp(yt + shd * cast_s_t + hil * cast_h_t, 0.0, 1.0)
                else:
                    lin_nat = torch.clamp(xyz_obs @ xyz_to_nat_t, min=-0.004)
                    code_t = _eval_1d_lut_cuda(lin_nat, lut_curve, torch)
                    if ei_used is not None and target_class == "arri_logc3" and ei_used in curves.LOGC3_CLIP_CODE:
                        code_t = torch.clamp(code_t, max=float(curves.LOGC3_CLIP_CODE[ei_used]))
                    elif ei_used is not None and target_class == "dji_dlog" and ei_used in curves.DLOG_X9_CLIP_CV10:
                        code_t = torch.clamp(code_t, max=float(curves.DLOG_X9_CLIP_CV10[ei_used] / 1023.0))
                    code_t = torch.clamp(code_t, 0.0, 1.0)
                    if video_levels:
                        code_t = torch.clamp((64.0 + 876.0 * code_t) / 1023.0, 0.0, 1.0)

                u16_t = torch.clamp(torch.round(code_t * 65535.0), 0.0, 65535.0).to(torch.int32)
                frames_u16_rgb.append(u16_t.cpu().numpy().astype(np.uint16))
    else:
        d65_ratio_np = np.array([0.95047, 1.0, 1.08883], dtype=np.float32).reshape(1, 1, 3)
        for f_idx, xyz_orig in enumerate(xyz_frames):
            exp_mult = float(2.0 ** (base_exp_stops + drift_list[f_idx]))
            xyz_pos = np.maximum(np.nan_to_num(xyz_orig.astype(np.float32), nan=0.0, posinf=500.0, neginf=0.0) * np.float32(exp_mult), np.float32(0.0))
            if abs(scene_sat_boost - 1.0) > 1e-3:
                neutral_np = xyz_pos[..., 1:2] * d65_ratio_np
                xyz_pos = np.maximum(neutral_np + np.float32(scene_sat_boost) * (xyz_pos - neutral_np), np.float32(0.02) * neutral_np)
            xyz = apply_veiling_glare(xyz_pos, rng, glare_frac, halo_frac)

            xyz_2d = xyz.reshape(-1, 3).astype(np.float32)
            cam_lin = (xyz_2d @ (metameric_mat @ XYZ_TO_GENERIC_SENSOR).T.astype(np.float32)).reshape(xyz.shape)
            cam_lin = np.maximum(cam_lin, np.float32(0.0))

            raw_sig = cam_lin / wb_gains.astype(np.float32)[None, None, :]
            raw_well = np.float32(clip_lin_nom / float(np.min(wb_gains)))
            knee = np.float32(0.92) * raw_well
            over = np.maximum(raw_sig - knee, np.float32(0.0))
            raw_clipped = np.where(
                raw_sig <= knee,
                raw_sig,
                knee + (raw_well - knee) * np.tanh(over / np.maximum(raw_well - knee, np.float32(1e-6))),
            )
            raw_clipped = np.minimum(raw_clipped, raw_well)

            lam = np.maximum(raw_clipped, np.float32(0.0)) * np.float32(poisson_electrons)
            noisy_raw = (
                lam + np.sqrt(np.maximum(lam, np.float32(1e-8))) * rng.standard_normal(lam.shape, dtype=np.float32)
            ) / np.float32(poisson_electrons)
            noisy_raw += np.float32(read_noise_std) * rng.standard_normal(raw_clipped.shape, dtype=np.float32)
            row_band = np.float32(row_noise_std) * rng.standard_normal((raw_clipped.shape[0], 1, 3), dtype=np.float32)
            noisy_raw += row_band
            noisy_raw = np.maximum(noisy_raw, np.float32(-0.002))

            if use_bayer_isp:
                pos_raw = np.maximum(noisy_raw, np.float32(0.0))
                neg_part = noisy_raw - pos_raw
                isp_raw = bayer_demosaic_and_isp_denoise(pos_raw, rng, nr_strength, sharpen_amount) + neg_part[
                    : (pos_raw.shape[0] // 2) * 2, : (pos_raw.shape[1] // 2) * 2
                ]
            else:
                isp_raw = noisy_raw

            wb_cam = isp_raw.astype(np.float64) * (wb_gains * wb_residual)[None, None, :]
            xyz_obs = (wb_cam.reshape(-1, 3) @ GENERIC_SENSOR_TO_XYZ.T).reshape(wb_cam.shape)

            if target_class == "not_log":
                if not_log_style == "hlg":
                    lin2020 = np.maximum((xyz_obs.reshape(-1, 3) @ XYZ_TO_REC2020.T).reshape(xyz_obs.shape), 0.0)
                    code = np.clip(hlg_oetf(lin2020), 0.0, 1.0)
                else:
                    lin709 = np.maximum((xyz_obs.reshape(-1, 3) @ XYZ_TO_REC709.T).reshape(xyz_obs.shape), 0.0)
                    lin709 = balance(lin709, wb_strength=wb_str_nl, target_median=tgt_med_nl)
                    if not_log_style == "flat":
                        code = np.clip(fake_log_encode(lin709), 0.0, 1.0)
                    elif not_log_style == "gamma22":
                        code = np.clip(np.power(soft_knee(lin709, knee=0.75, width=0.6), 1.0 / 2.2), 0.0, 1.0)
                    elif not_log_style == "rec709":
                        code = np.clip(rec709_oetf(soft_knee(lin709, knee=0.7, width=0.6)), 0.0, 1.0)
                    else:  # "look"
                        y = np.clip(rec709_oetf(soft_knee(lin709)), 0.0, 1.0)
                        dy = y - 0.5
                        y = 0.5 + dy * c_gain_nl - (c_gain_nl - 1.0) * (dy * dy * dy) * 4.0
                        luma = 0.2126 * y[..., :1] + 0.7152 * y[..., 1:2] + 0.0722 * y[..., 2:]
                        y = luma + (y - luma) * sat_nl
                        shadows, highlights = np.clip(1.0 - 2.0 * luma, 0.0, 1.0), np.clip(2.0 * luma - 1.0, 0.0, 1.0)
                        code = np.clip(y + shadows * cast_s_nl + highlights * cast_h_nl, 0.0, 1.0)
            else:
                gamut_id = curves.curve_gamut(target_class) or "rec709"
                xyz_to_native = curves.xyz_to_gamut(gamut_id).astype(np.float64)
                lin_native = (xyz_obs.reshape(-1, 3) @ xyz_to_native.T).reshape(xyz_obs.shape)
                lin_clamped = np.maximum(lin_native, -0.004)
                code = np.asarray(curves.encode(target_class, lin_clamped, ei_used), dtype=np.float64)
                if ei_used is not None and target_class == "arri_logc3" and ei_used in curves.LOGC3_CLIP_CODE:
                    code = np.minimum(code, curves.LOGC3_CLIP_CODE[ei_used])
                elif ei_used is not None and target_class == "dji_dlog" and ei_used in curves.DLOG_X9_CLIP_CV10:
                    code = np.minimum(code, curves.DLOG_X9_CLIP_CV10[ei_used] / 1023.0)
                code = np.clip(code, 0.0, 1.0)
                if video_levels:
                    code = np.clip((64.0 + 876.0 * code) / 1023.0, 0.0, 1.0)

            u16_rgb = np.clip(np.rint(code * 65535.0), 0, 65535).astype(np.uint16)
            frames_u16_rgb.append(u16_rgb)

    pure_u16_rgb_list = [f.copy() for f in frames_u16_rgb] if return_pure_u16_bgr else []
    if use_prores_codec:
        profile = int(rng.choice([2, 3]))  # ProRes 422 Standard or HQ
        frames_u16_rgb = prores_422_roundtrip_16bit(frames_u16_rgb, profile=profile)
    else:
        profile = -1

    def _resize_bgr16(rgb16: np.ndarray) -> np.ndarray:
        bgr16 = np.ascontiguousarray(rgb16[..., ::-1])
        fh, fw = bgr16.shape[:2]
        if downsample_half_4k_equiv and max(fh, fw) >= 960 and max(fh, fw) <= EVAL_LONG:
            return cv2.resize(bgr16, (max(4, fw // 2), max(4, fh // 2)), interpolation=cv2.INTER_AREA)
        if max(fh, fw) > EVAL_LONG:
            sc = EVAL_LONG / max(fh, fw)
            return cv2.resize(
                bgr16,
                (max(1, round(fw * sc)), max(1, round(fh * sc))),
                interpolation=cv2.INTER_AREA,
            )
        return bgr16

    out_bgr8: list[np.ndarray] = []
    out_bgr16: list[np.ndarray] = []
    out_pure_bgr16: list[np.ndarray] = []
    for idx_f, f in enumerate(frames_u16_rgb):
        bgr16 = _resize_bgr16(f)
        out_bgr16.append(bgr16)
        out_bgr8.append((bgr16 >> 8).astype(np.uint8))
        if return_pure_u16_bgr:
            out_pure_bgr16.append(_resize_bgr16(pure_u16_rgb_list[idx_f]))

    meta = {
        "target_class": target_class,
        "ei": ei_used,
        "iso": iso,
        "exposure_stops": round(base_exp_stops, 3),
        "glare_frac": round(glare_frac, 6),
        "video_levels": video_levels,
        "not_log_style": not_log_style,
        "prores_profile": profile,
        "half_4k_equiv": downsample_half_4k_equiv,
    }
    if return_pure_u16_bgr:
        return out_bgr8, out_bgr16, out_pure_bgr16, meta
    if return_u16_bgr:
        return out_bgr8, out_bgr16, meta
    return out_bgr8, meta


def _synth_source_bundle_core(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    src_row = bundle["src_row"]
    sub_tasks: list[dict[str, Any]] = bundle["sub_tasks"]
    out_root = Path(bundle["out_root"])
    use_prores = bool(bundle["use_prores"])
    positions = ("p25", "p50", "p75")

    results: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for st in sub_tasks:
        sample_id = st["sample_id"]
        split = st["split"]
        clip_dir = out_root / "frames" / split / sample_id
        webp_paths = [clip_dir / f"{p}.webp" for p in positions]
        meta_file = clip_dir / "meta.json"
        if all(p.is_file() for p in webp_paths) and meta_file.is_file():
            results.append(json.loads(meta_file.read_text(encoding="utf-8")))
        else:
            pending.append(st)

    if not pending:
        return results

    # Load 3 EXRs once for all encodings of this source clip; standardize to 1280w (720p) for fast Bayer+ProRes
    raw_xyz = [load_standardized_xyz_exr(Path(p)) for p in src_row["frames_xyz_exr"]]
    xyz_frames = []
    for f in raw_xyz:
        h, w = f.shape[:2]
        if max(h, w) > 1280:
            sc = 1280.0 / max(h, w)
            nw = max(4, (round(w * sc) // 2) * 2)
            nh = max(4, (round(h * sc) // 2) * 2)
            f = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
        xyz_frames.append(f)
    del raw_xyz

    for st in pending:
        sample_id = st["sample_id"]
        split = st["split"]
        target_class = st["target_class"]
        seed = int(hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)

        bgr8_list, synth_meta = synthesize_clip_from_xyz(
            xyz_frames,
            target_class=target_class,
            rng=rng,
            use_prores_codec=use_prores,
            use_bayer_isp=True,
        )
        clip_dir = out_root / "frames" / split / sample_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        rels = []
        for pos, img8 in zip(positions, bgr8_list):
            dst = clip_dir / f"{pos}.webp"
            if not cv2.imwrite(str(dst), img8, WEBP_LOSSLESS):
                raise RuntimeError(f"Failed writing {dst}")
            rels.append(f"frames/{split}/{sample_id}/{pos}.webp")

        rec = {
            "sample_id": sample_id,
            "split": split,
            "target_class": target_class,
            "source_clip_id": src_row["clip_id"],
            "scene_group": src_row.get("scene_group", src_row["clip_id"]),
            "source_type": src_row.get("source_type", "unknown"),
            "frames_webp": rels,
            "synth_meta": synth_meta,
        }
        (clip_dir / "meta.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        results.append(rec)

    return results


def _synth_source_bundle_worker(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Process-pool worker wrapper."""
    init_worker_limits(1)
    return _synth_source_bundle_core(bundle)


def build_synthesis_plan(
    manifest_rows: list[dict[str, Any]],
    out_root: Path,
    repeats_per_source_per_class: int = 1,
    curves_per_source: int = 8,
    val_scene_fraction: float = 0.16,
    use_prores: bool = True,
) -> list[dict[str, Any]]:
    """Split strictly by `scene_group` and bundle stratified curve assignments per source clip."""
    from cameralog_solver import CANDIDATE_CURVE_IDS

    scene_groups = sorted({r.get("scene_group", r["clip_id"]) for r in manifest_rows})
    n_val = max(1, round(len(scene_groups) * val_scene_fraction))
    ranked_groups = sorted(
        scene_groups,
        key=lambda g: hashlib.sha1(f"split_v1::{g}".encode("utf-8")).hexdigest(),
    )
    val_groups = set(ranked_groups[:n_val])

    n_cands = len(CANDIDATE_CURVE_IDS)
    k_curves = max(1, min(curves_per_source, n_cands))
    bundles: list[dict[str, Any]] = []

    for row_idx, row in enumerate(manifest_rows):
        s_group = row.get("scene_group", row["clip_id"])
        split = "val" if s_group in val_groups else "train"
        # Deterministically cycle through all 14 Log curves across source clips for exact class balance
        chosen_curves = [
            CANDIDATE_CURVE_IDS[(row_idx * k_curves + j) % n_cands]
            for j in range(k_curves)
        ]
        sub_tasks: list[dict[str, Any]] = []
        for cls in chosen_curves:
            for rep in range(repeats_per_source_per_class):
                sub_tasks.append(
                    {
                        "sample_id": f"{row['clip_id']}__{cls}__r{rep}",
                        "split": split,
                        "target_class": cls,
                    }
                )
        # Always include diverse `not_log` samples on every source scene so scene content has zero correlation with Log vs Not-Log!
        n_nl = repeats_per_source_per_class * (2 if k_curves >= 10 else 1)
        for rep in range(n_nl):
            sub_tasks.append(
                {
                    "sample_id": f"{row['clip_id']}__not_log__r{rep}",
                    "split": split,
                    "target_class": "not_log",
                }
            )
        bundles.append(
            {
                "src_row": row,
                "sub_tasks": sub_tasks,
                "out_root": str(out_root),
                "use_prores": use_prores,
            }
        )
    return bundles


def main(argv: Optional[list[str]] = None) -> int:
    import multiprocessing as mp

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=DATA_ROOT_DEFAULT / "raw_linear_sources" / "standardized_xyz" / "manifest.jsonl",
    )
    ap.add_argument("--out-root", type=Path, default=DATA_ROOT_DEFAULT / "synth_clips_v1")
    ap.add_argument("--repeats", type=int, default=1, help="Variants per (source_clip, curve)")
    ap.add_argument("--curves-per-source", type=int, default=8, help="Stratified Log curves per source clip (1..14)")
    ap.add_argument("--no-prores", action="store_true", help="Disable ffmpeg ProRes 4:2:2 round-trip")
    ap.add_argument("--workers", type=int, default=12, help="Worker processes (<=16)")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of source clip bundles")
    args = ap.parse_args(argv)

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(args.workers, 16))
    use_cuda = _should_use_cuda_synth()
    gpu_ids = parse_monitor_gpu_ids() if use_cuda else None

    with managed_job(out_root, "isp_prores_synth", num_workers=workers, monitor_gpu_ids=gpu_ids):
        rows = [
            json.loads(line)
            for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        bundles = build_synthesis_plan(
            rows,
            out_root=out_root,
            repeats_per_source_per_class=args.repeats,
            curves_per_source=args.curves_per_source,
            use_prores=not args.no_prores,
        )
        if args.limit is not None:
            bundles = bundles[: args.limit]
        total_clips = sum(len(b["sub_tasks"]) for b in bundles)
        mode_tag = "GPU+ThreadPool" if use_cuda else "CPU-SpawnPool"
        print(
            f"[synth] Launching {len(bundles)} source bundles ({total_clips} 3-frame clips) [{mode_tag}, workers={workers}] -> {out_root}",
            flush=True,
        )

        records: list[dict[str, Any]] = []
        if use_cuda:
            with ThreadPoolExecutor(max_workers=min(workers, 10)) as ex:
                futs = [ex.submit(_synth_source_bundle_core, b) for b in bundles]
                for i, fut in enumerate(as_completed(futs), 1):
                    recs = fut.result()
                    records.extend(recs)
                    if i % 10 == 0 or i == len(bundles):
                        print(f"[synth-gpu] {i}/{len(bundles)} source bundles done ({len(records)}/{total_clips} clips)", flush=True)
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                futs = [ex.submit(_synth_source_bundle_worker, b) for b in bundles]
                for i, fut in enumerate(as_completed(futs), 1):
                    recs = fut.result()
                    records.extend(recs)
                    if i % 10 == 0 or i == len(bundles):
                        print(f"[synth] {i}/{len(bundles)} source bundles done ({len(records)}/{total_clips} clips)", flush=True)

        records.sort(key=lambda r: r["sample_id"])
        for split in ("train", "val"):
            sub = [r for r in records if r["split"] == split]
            dst = out_root / f"{split}.jsonl"
            with open(dst, "w", encoding="utf-8") as fh:
                for r in sub:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[synth] Wrote {len(sub)} {split} items -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
