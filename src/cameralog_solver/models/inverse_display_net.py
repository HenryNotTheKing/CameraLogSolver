"""Inverse-Display Naturalness Critic (`InverseDisplayNaturalnessNet`).

Implements the inverse-to-display (`Rec.709 / not_log`) positive-vs-negative visual critic:
  1. Sub-bit `4x4` box pooling on 8-bit lossless WebP frames to recover continuous sub-CV tones;
  2. Extraction of 12 D4-canonicalized `64x64` local patches (dark toe, saturated gamut, sharp edge,
     midtone) + 1 strictly permutation-invariant `64x64` quantile tonal mosaic;
  3. Unified 15-way GPU inverse restoration `(B, 15, 13, 7, 64, 64)`:
       - Paths `0..13`: Exact vendor inverse Log curves `f_k^{-1}` + native gamut -> `Rec.709`;
       - Path  `14`:    Identity display hypothesis (`sRGB EOTF` -> linear `Rec.709`), making real
                        `not_log` clips genuine positive display anchors (`y=1`) and all 14 inverse-Log
                        distortions of `not_log` hard negatives (`y=0`)!
  4. Per-hypothesis synthetic baseline Z-score calibration `(mu_k, std_k)` + 6D physical curve anchors
     (black floor, linear-toe knee, middle grey, clip code, slope, gamut area ratio);
  5. Shared-weight `PatchCriticCNN` + `indep_head` (1 positive vs 14 negatives BCE naturalness critic
     for principled `curve_absent` abstention) + 2-layer Cross-Candidate Self-Attention (`logits_15`).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from cameralogbench import curves
from torch.utils.data import DataLoader, Dataset

from cameralog_solver import ALL_TRAIN_CLASSES, CANDIDATE_CURVE_IDS, DATA_ROOT_DEFAULT
from cameralog_solver.features.physics_extractor import (
    _CURVE_ANCHORS,
    _CURVE_HAS_LINEAR_TOE,
    _CURVE_TOE_KNEE_CV,
    _GAMUT_MATS,
    load_frames_rgb_cv10,
)
from cameralog_solver.resources import (
    init_worker_limits,
    managed_job,
    parse_monitor_gpu_ids,
    release_gpu_memory,
)

N_CURVES = len(CANDIDATE_CURVE_IDS)               # 14
NOT_LOG_IDX = ALL_TRAIN_CLASSES.index("not_log")  # 14
N_HYPOTHESES = N_CURVES + 1                       # 15 (14 Log curves + 1 raw Rec.709 not_log)
PATCH_SIZE = 64
N_LOCAL_PATCHES = 12
N_TOTAL_PATCHES = N_LOCAL_PATCHES + 1             # 13
LUT_SIZE = 16385
N_SCALAR_STATS = 20
N_PHYS_ANCHORS = 6

XYZ_TO_REC709 = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float32,
)


def _srgb_eotf_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _build_15way_inverse_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute 15-way LUTs `(15, 2049)`, gamut->Rec.709 matrices `(15, 3, 3)`, and 6D anchors `(15, 6)`."""
    xs = np.linspace(0.0, 1.0, LUT_SIZE, dtype=np.float64)
    luts = np.zeros((N_HYPOTHESES, LUT_SIZE), dtype=np.float32)
    mats = np.zeros((N_HYPOTHESES, 3, 3), dtype=np.float32)
    anchors = np.zeros((N_HYPOTHESES, N_PHYS_ANCHORS), dtype=np.float32)
    det_709 = abs(float(np.linalg.det(np.linalg.inv(XYZ_TO_REC709))))

    for k, cid in enumerate(CANDIDATE_CURVE_IDS):
        lin = np.asarray(curves.decode(cid, xs), dtype=np.float64)
        luts[k] = np.clip(lin, -0.30, 250.0).astype(np.float32)
        m709 = (XYZ_TO_REC709 @ _GAMUT_MATS[cid]).astype(np.float32)
        mats[k] = m709

        anch = _CURVE_ANCHORS[cid]
        cvf = anch["cv10_float"]
        black_n = float(cvf["black"]) / 1023.0
        knee_n = float(_CURVE_TOE_KNEE_CV[cid]) / 1023.0
        grey_n = float(cvf["grey18"]) / 1023.0
        clip_n = float(cvf.get("clip", 1023.0)) / 1023.0
        slope_n = float(anch["slope_per_stop_at_grey"]) / 200.0
        gamut_ratio = float(np.clip(abs(float(np.linalg.det(_GAMUT_MATS[cid]))) / max(det_709, 1e-6), 0.5, 4.0)) / 3.0
        anchors[k] = np.array([black_n, knee_n, grey_n, clip_n, slope_n, gamut_ratio], dtype=np.float32)

    # Hypothesis 14 (`not_log` identity Rec.709 / sRGB display hypothesis)
    luts[NOT_LOG_IDX] = _srgb_eotf_np(xs).astype(np.float32)
    mats[NOT_LOG_IDX] = np.eye(3, dtype=np.float32)
    anchors[NOT_LOG_IDX] = np.array([0.0, 0.04045, 0.4613, 1.0, 1.35, 0.333], dtype=np.float32)
    return luts, mats, anchors


_INV_LUTS_15, _MATS_709_15, _ANCHORS_15 = _build_15way_inverse_tables()


def _canonicalize_patch_d4(patch: np.ndarray) -> np.ndarray:
    """Canonicalize a `(H, W, 3)` patch under the D4 dihedral group so flips/90-deg rotations match."""
    luma = 0.2126 * patch[..., 0] + 0.7152 * patch[..., 1] + 0.0722 * patch[..., 2]
    h, w = luma.shape
    hm, wm = h // 2, w // 2
    out = patch
    if float(luma[:, :wm].mean()) > float(luma[:, wm:].mean()) + 1e-4:
        out = out[:, ::-1, :]
        luma = luma[:, ::-1]
    if float(luma[:hm, :].mean()) > float(luma[hm:, :].mean()) + 1e-4:
        out = out[::-1, :, :]
        luma = luma[::-1, :]
    if float(luma[:hm, wm:].mean()) > float(luma[hm:, :wm].mean()) + 1e-4:
        out = np.transpose(out, (1, 0, 2))
    return np.ascontiguousarray(out, dtype=np.float32)


def _subbit_pool_frame(frame_cv10: np.ndarray) -> np.ndarray:
    """Apply exact box-area averaging (`4x4` on 1080p) to recover sub-bit precision and smooth 8-bit steps."""
    h, w = frame_cv10.shape[:2]
    long_side = max(h, w)
    if long_side <= 192:
        return frame_cv10.astype(np.float32)
    factor = max(2, int(round(long_side / 480.0)))
    nh, nw = max(PATCH_SIZE, h // factor), max(PATCH_SIZE, w // factor)
    bh, bw = h // nh, w // nw
    if bh >= 2 and bw >= 2 and (bh == bw) and (nh * bh == h) and (nw * bw == w):
        pooled = frame_cv10.reshape(nh, bh, nw, bw, 3).mean(axis=(1, 3))
        return np.ascontiguousarray(pooled, dtype=np.float32)
    return cv2.resize(frame_cv10.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)


def extract_inv_display_patches_from_arrays(frames_cv10: list[np.ndarray]) -> np.ndarray:
    """Extract `(13, 3, 64, 64)` float32 patches in `[0, 1023]` from 1 or 3 cv10 frames.

    Strictly invariant to D4 dihedral flips/90-deg rotations and temporal frame ordering,
    while running in ~3ms per clip via symmetric grid downsampling for the tonal mosaic.
    """
    pooled_frames = [_subbit_pool_frame(f) for f in frames_cv10]

    cand_tiles: list[tuple[float, float, float, float, np.ndarray]] = []
    mosaic_samples: list[np.ndarray] = []

    for pf in pooled_frames:
        h, w = pf.shape[:2]
        if h < PATCH_SIZE or w < PATCH_SIZE:
            pf = cv2.resize(pf, (max(w, PATCH_SIZE), max(h, PATCH_SIZE)), interpolation=cv2.INTER_AREA)
            h, w = pf.shape[:2]

        # Symmetric 48x48 area-pooled sample grid for fast permutation-invariant tonal mosaic (~2304 px/frame)
        grid_48 = cv2.resize(pf, (48, 48), interpolation=cv2.INTER_AREA)
        mosaic_samples.append(grid_48.reshape(-1, 3))

        stride = PATCH_SIZE if min(h, w) >= PATCH_SIZE * 3 else max(24, PATCH_SIZE // 2)
        n_y = max(2, int(round((h - PATCH_SIZE) / stride)) + 1) if h > PATCH_SIZE else 1
        n_x = max(2, int(round((w - PATCH_SIZE) / stride)) + 1) if w > PATCH_SIZE else 1
        ys = sorted(set(np.round(np.linspace(0, h - PATCH_SIZE, n_y)).astype(int).tolist()))
        xs = sorted(set(np.round(np.linspace(0, w - PATCH_SIZE, n_x)).astype(int).tolist()))

        for y0 in ys:
            for x0 in xs:
                tile = pf[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
                luma = 0.2126 * tile[..., 0] + 0.7152 * tile[..., 1] + 0.0722 * tile[..., 2]
                mean_y = float(np.mean(luma))
                chroma = np.max(tile, axis=-1) - np.min(tile, axis=-1)
                sat_s = float(np.percentile(chroma, 90))
                gx = np.abs(np.diff(luma, axis=1)).mean()
                gy = np.abs(np.diff(luma, axis=0)).mean()
                edge_s = float(gx + gy)
                std_y = float(np.std(luma))
                dark_s = (1023.0 - mean_y) * (1.0 if std_y > 0.4 else 0.2)
                mid_s = std_y + 0.5 * sat_s - 0.5 * abs(mean_y - 420.0)
                cand_tiles.append((dark_s, sat_s, edge_s, mid_s, tile))

    picked_ids: set[int] = set()
    picked_patches: list[np.ndarray] = []
    for axis_idx in range(4):
        ranked = sorted(
            range(len(cand_tiles)),
            key=lambda idx: (-cand_tiles[idx][axis_idx], -cand_tiles[idx][2]),
        )
        added = 0
        for idx in ranked:
            if idx not in picked_ids:
                picked_ids.add(idx)
                picked_patches.append(_canonicalize_patch_d4(cand_tiles[idx][4]))
                added += 1
                if added >= 3:
                    break
    while len(picked_patches) < N_LOCAL_PATCHES:
        picked_patches.append(picked_patches[len(picked_patches) % max(len(picked_patches), 1)])

    # 13th patch: strictly D4 & frame-order invariant 64x64 quantile tonal mosaic (captures chart patches!)
    n_q = PATCH_SIZE * PATCH_SIZE
    all_px = np.concatenate(mosaic_samples, axis=0).astype(np.float64)
    luma_px = 0.2126 * all_px[:, 0] + 0.7152 * all_px[:, 1] + 0.0722 * all_px[:, 2]
    chroma_px = np.max(all_px, axis=-1) - np.min(all_px, axis=-1)
    sort_key = (
        luma_px
        + 1e-4 * chroma_px
        + 1e-7 * all_px[:, 0]
        + 1e-9 * all_px[:, 1]
        + 1e-11 * all_px[:, 2]
    )
    order = np.argsort(sort_key, kind="mergesort")
    sel = order[np.linspace(0, len(order) - 1, n_q, dtype=int)]
    tonal_mosaic = all_px[sel].reshape(PATCH_SIZE, PATCH_SIZE, 3).astype(np.float32)
    picked_patches.append(tonal_mosaic)

    arr = np.stack(picked_patches[:N_TOTAL_PATCHES], axis=0)  # (13, 64, 64, 3)
    return np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)), dtype=np.float32)


def extract_inv_display_patches(frame_paths: list[Path]) -> np.ndarray:
    frames = load_frames_rgb_cv10(frame_paths)
    return extract_inv_display_patches_from_arrays(frames)


def _patch_worker(args: tuple[int, list[str]]) -> tuple[int, np.ndarray]:
    idx, paths = args
    return idx, extract_inv_display_patches([Path(p) for p in paths]).astype(np.float16)


def _keyed_patch_worker(args: tuple[str, list[str]]) -> tuple[str, np.ndarray]:
    key, paths = args
    return key, extract_inv_display_patches([Path(p) for p in paths]).astype(np.float16)


def build_patch_cache_from_manifest(
    jsonl_path: Path,
    synth_root: Path,
    out_npz: Path,
    workers: int = 12,
    limit: Optional[int] = None,
) -> Path:
    """Pre-extract `(N, 13, 3, 64, 64)` float16 sub-bit patches from existing WebP clips."""
    if out_npz.is_file():
        return out_npz
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None:
        rows = rows[:limit]
    class_to_idx = {c: i for i, c in enumerate(ALL_TRAIN_CLASSES)}
    jobs = [(i, [str((synth_root / rel).resolve()) for rel in r["frames_webp"]]) for i, r in enumerate(rows)]
    labels = np.array([class_to_idx[r["target_class"]] for r in rows], dtype=np.int64)
    patches = np.zeros((len(rows), N_TOTAL_PATCHES, 3, PATCH_SIZE, PATCH_SIZE), dtype=np.float16)

    w = max(1, min(workers, 14))
    if w <= 1 or len(jobs) <= 8:
        for j in jobs:
            i, p = _patch_worker(j)
            patches[i] = p
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(
            max_workers=w,
            mp_context=mp.get_context("spawn"),
            initializer=init_worker_limits,
            initargs=(1,),
        ) as ex:
            for done, (i, p) in enumerate(ex.map(_patch_worker, jobs, chunksize=16), 1):
                patches[i] = p
                if done % 600 == 0 or done == len(jobs):
                    print(f"[inv-patch64] {jsonl_path.stem}: {done}/{len(jobs)}", flush=True)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, patches_cv10=patches, labels=labels)
    print(f"[inv-patch64] Saved {len(rows)} clips -> {out_npz}", flush=True)
    return out_npz


def _linear_to_srgb_torch(lin: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(lin, 0.0, 1.0)
    lo = 12.92 * x
    hi = 1.055 * torch.pow(torch.clamp(x, min=1e-6), 1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, lo, hi)


class GPURec709InverseTransform15(nn.Module):
    """GPU batch inverter mapping `(B, P, 3, 64, 64)` cv10 -> 15-way 7ch Rec.709 & 20D display physics."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_luts", torch.from_numpy(_INV_LUTS_15), persistent=False)    # (15, 2049)
        self.register_buffer("mats_709", torch.from_numpy(_MATS_709_15), persistent=False)    # (15, 3, 3)

    def _lut_interp_15(self, code01: torch.Tensor) -> torch.Tensor:
        b, p, c, h, w = code01.shape
        pos = torch.clamp(code01, 0.0, 1.0) * float(LUT_SIZE - 1)
        idx0 = torch.clamp(pos.long(), 0, LUT_SIZE - 2)
        frac = pos - idx0.to(code01.dtype)
        idx1 = idx0 + 1

        flat_i0 = idx0.reshape(b, 1, -1).expand(b, N_HYPOTHESES, -1)
        flat_i1 = idx1.reshape(b, 1, -1).expand(b, N_HYPOTHESES, -1)
        luts_exp = self.inv_luts.unsqueeze(0).expand(b, N_HYPOTHESES, LUT_SIZE)
        v0 = torch.gather(luts_exp, 2, flat_i0)
        v1 = torch.gather(luts_exp, 2, flat_i1)
        out = v0 + frac.reshape(b, 1, -1) * (v1 - v0)
        return out.reshape(b, N_HYPOTHESES, p, c, h, w)

    def forward(self, patches_cv10: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(disp_7ch (B, 15, P, 7, 64, 64), scalar_stats (B, 15, 20))`."""
        code01 = torch.clamp(patches_cv10.float() / 1023.0, 0.0, 1.0)
        lin_nat = self._lut_interp_15(code01)  # (B, 15, P, 3, H, W)
        lin709 = torch.einsum("bkphwc,kdc->bkphwd", lin_nat.permute(0, 1, 2, 4, 5, 3), self.mats_709).permute(
            0, 1, 2, 5, 3, 4
        )

        # Ch 0..2: Standard Rec.709 sRGB restoration
        srgb_raw = _linear_to_srgb_torch(lin709)

        # Exposure alignment to 0.18 middle grey across clip pixels
        y709 = 0.2126 * lin709[:, :, :, 0] + 0.7152 * lin709[:, :, :, 1] + 0.0722 * lin709[:, :, :, 2]
        valid_y = y709 > 2e-4
        log_y = torch.where(valid_y, torch.log(torch.clamp(y709, min=2e-4)), torch.zeros_like(y709))
        cnt = valid_y.sum(dim=(2, 3, 4)).clamp(min=1.0)
        key = torch.exp(log_y.sum(dim=(2, 3, 4)) / cnt)  # (B, 15)
        expo_offset = torch.clamp(torch.log2(torch.clamp(key, min=1e-5) / 0.18), -6.0, 6.0) / 4.0
        gain = torch.clamp(0.18 / torch.clamp(key, min=1e-4), 0.03, 18.0)[:, :, None, None, None, None]
        srgb_norm_rgb = _linear_to_srgb_torch(lin709 * gain)

        # Ch 3..4: Exposure-normalized luma & chroma saturation (decouples exposure shift from toe/gamut shape)
        y_norm = (
            0.2126 * srgb_norm_rgb[:, :, :, 0:1]
            + 0.7152 * srgb_norm_rgb[:, :, :, 1:2]
            + 0.0722 * srgb_norm_rgb[:, :, :, 2:3]
        )
        c_norm = srgb_norm_rgb.amax(dim=3, keepdim=True) - srgb_norm_rgb.amin(dim=3, keepdim=True)

        # Ch 5: Pure negative out-of-gamut channel depth (never cancelled by highlights!)
        min_ch = lin709.amin(dim=3, keepdim=True)
        max_ch = lin709.amax(dim=3, keepdim=True)
        neg_map = torch.clamp(torch.log1p(25.0 * torch.clamp(-min_ch, 0.0, 3.0)) / 3.5, 0.0, 1.5)

        # Ch 6: Highlight overflow (>1) vs dead-black crush (<1e-4) indicator
        over_map = torch.clamp(torch.log1p(2.0 * torch.clamp(max_ch - 1.0, 0.0, 15.0)) / 2.8, 0.0, 1.5)
        crush_map = (y709.unsqueeze(3) <= 1e-4).to(lin709.dtype) * (-0.5)
        hi_crush_map = over_map + crush_map

        disp_7ch = torch.cat([srgb_raw, y_norm, c_norm, neg_map, hi_crush_map], dim=3)

        # 20D rich display-space naturalness & gamut violation summary per hypothesis
        y_srgb = (
            0.2126 * srgb_raw[:, :, :, 0]
            + 0.7152 * srgb_raw[:, :, :, 1]
            + 0.0722 * srgb_raw[:, :, :, 2]
        )
        sat_srgb = srgb_raw.amax(dim=3) - srgb_raw.amin(dim=3)

        crush_frac = (y_srgb < 0.015).float().mean(dim=(2, 3, 4))
        deep_shd_frac = (y_srgb < 0.08).float().mean(dim=(2, 3, 4))
        mid_frac = ((y_srgb >= 0.18) & (y_srgb <= 0.72)).float().mean(dim=(2, 3, 4))
        hi_frac = (y_srgb > 0.85).float().mean(dim=(2, 3, 4))
        clip_frac = (max_ch.squeeze(3) > 1.02).float().mean(dim=(2, 3, 4))

        y_mean = y_srgb.mean(dim=(2, 3, 4))
        y_std = y_srgb.std(dim=(2, 3, 4))
        yn_std = y_norm.squeeze(3).std(dim=(2, 3, 4))

        # Per-channel negative depth (critical for separating AWG3/AWG4, Rec2020/AWG, F-Gamut/F-GamutC, SGamut3Cine/DGamut)
        neg_r = torch.clamp(-lin709[:, :, :, 0], 0.0, 2.0).mean(dim=(2, 3, 4)) * 10.0
        neg_g = torch.clamp(-lin709[:, :, :, 1], 0.0, 2.0).mean(dim=(2, 3, 4)) * 10.0
        neg_b = torch.clamp(-lin709[:, :, :, 2], 0.0, 2.0).mean(dim=(2, 3, 4)) * 10.0
        neg_f_1e3 = (min_ch.squeeze(3) < -0.001).float().mean(dim=(2, 3, 4))
        neg_f_1e2 = (min_ch.squeeze(3) < -0.010).float().mean(dim=(2, 3, 4))
        neg_peak = neg_map.squeeze(3).amax(dim=(2, 3, 4))

        sat_mean = sat_srgb.mean(dim=(2, 3, 4))
        sat_p95_approx = sat_mean + 1.65 * sat_srgb.std(dim=(2, 3, 4))
        cn_mean = c_norm.squeeze(3).mean(dim=(2, 3, 4))

        # Local gradient ratio in dark patches (slots 0..2) vs midtone patches (slots 9..11) -> toe contrast!
        yn_sq = y_norm.squeeze(3)
        grad_all = (
            (yn_sq[:, :, :, :, 1:] - yn_sq[:, :, :, :, :-1]).abs().mean(dim=(3, 4))
            + (yn_sq[:, :, :, 1:, :] - yn_sq[:, :, :, :-1, :]).abs().mean(dim=(3, 4))
        )  # (B, 15, P)
        dark_grad = grad_all[:, :, :3].mean(dim=2) * 10.0
        mid_grad = grad_all[:, :, 6:12].mean(dim=2) * 10.0
        toe_grad_ratio = torch.clamp(dark_grad / (mid_grad + 1e-3), 0.0, 4.0) / 2.0

        stats = torch.stack(
            [
                crush_frac,
                deep_shd_frac,
                mid_frac,
                hi_frac,
                clip_frac,
                y_mean,
                y_std,
                yn_std,
                expo_offset,
                neg_r,
                neg_g,
                neg_b,
                neg_f_1e3,
                neg_f_1e2,
                neg_peak,
                sat_mean,
                sat_p95_approx,
                cn_mean,
                dark_grad,
                toe_grad_ratio,
            ],
            dim=-1,
        )
        return disp_7ch, stats


class PatchCriticCNN(nn.Module):
    """Shared-weight 2D Patch naturalness encoder (`64x64` -> `8x8`) with GroupNorm."""

    def __init__(self, d_emb: int = 112) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(7, 32, 3, stride=2, padding=1),   # 32x32
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, d_emb, 3, padding=1),         # 8x8
            nn.GroupNorm(8, d_emb),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(d_emb * 2, d_emb),
            nn.LayerNorm(d_emb),
            nn.SiLU(),
        )
        # Separate pooling for dark-toe patches (0..2), sat/edge/mid patches (3..11), and tonal mosaic (12)
        self.clip_fuse = nn.Sequential(
            nn.Linear(d_emb * 4, d_emb),
            nn.LayerNorm(d_emb),
            nn.Dropout(0.15),
            nn.SiLU(),
        )

    def forward(self, x_7ch: torch.Tensor, patch_drop_prob: float = 0.0) -> torch.Tensor:
        """Encode `(M, 13, 7, 64, 64)` -> `(M, d_emb)`."""
        m, p, c, h, w = x_7ch.shape
        feat_map = self.stem(x_7ch.reshape(m * p, c, h, w))
        avg_p = feat_map.mean(dim=(2, 3))
        max_p = feat_map.amax(dim=(2, 3))
        tok = self.proj(torch.cat([avg_p, max_p], dim=-1)).reshape(m, p, -1)

        dark_toks = tok[:, :3, :]
        body_toks = tok[:, 3:N_LOCAL_PATCHES, :]
        mosaic_tok = tok[:, N_LOCAL_PATCHES, :]

        if self.training and patch_drop_prob > 0.0:
            keep_b = (torch.rand((m, body_toks.shape[1], 1), device=tok.device) >= patch_drop_prob).to(tok.dtype)
            keep_b = torch.where(keep_b.sum(dim=1, keepdim=True) == 0, torch.ones_like(keep_b), keep_b)
            body_mean = (body_toks * keep_b).sum(dim=1) / keep_b.sum(dim=1).clamp(min=1.0)
        else:
            body_mean = body_toks.mean(dim=1)

        clip_vec = torch.cat([dark_toks.mean(dim=1), body_mean, tok[:, :N_LOCAL_PATCHES].amax(dim=1), mosaic_tok], dim=-1)
        return self.clip_fuse(clip_vec)


class InverseDisplayNaturalnessNet(nn.Module):
    """Unified 15-way Rec.709 inverse naturalness critic + Cross-Candidate Transformer."""

    def __init__(self, d_emb: int = 112) -> None:
        super().__init__()
        self.inverter = GPURec709InverseTransform15()
        self.critic_cnn = PatchCriticCNN(d_emb=d_emb)
        self.register_buffer("phys_anchors", torch.from_numpy(_ANCHORS_15), persistent=True)   # (15, 6)
        self.register_buffer("stat_mu", torch.zeros(N_HYPOTHESES, N_SCALAR_STATS), persistent=True)
        self.register_buffer("stat_std", torch.ones(N_HYPOTHESES, N_SCALAR_STATS), persistent=True)

        # Input per hypothesis: raw stats (20) + per-curve z-stats (20) + cross-hyp rel z-stats (20) + 6D anchors = 66
        self.stat_mlp = nn.Sequential(
            nn.Linear(N_SCALAR_STATS * 3 + N_PHYS_ANCHORS, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.hyp_fuse = nn.Sequential(
            nn.Linear(d_emb + 64, d_emb),
            nn.LayerNorm(d_emb),
            nn.Dropout(0.15),
            nn.SiLU(),
        )
        # Shared-weight binary naturalness critic across all 15 hypotheses (14 inverse Log + 1 raw Rec.709)
        self.indep_head = nn.Sequential(
            nn.Linear(d_emb, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_emb,
            nhead=4,
            dim_feedforward=d_emb * 2,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_attn = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.rank_head = nn.Sequential(
            nn.Linear(d_emb * 2, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    @torch.no_grad()
    def fit_stat_baseline(self, patches_all: torch.Tensor, labels_all: torch.Tensor, batch_size: int = 64) -> None:
        """Fit per-hypothesis `(mu_k, std_k)` of `scalar_stats` strictly on ground-truth training clips."""
        dev = next(self.parameters()).device
        stats_list = []
        for i0 in range(0, len(labels_all), batch_size):
            xb = patches_all[i0 : i0 + batch_size].to(dev, dtype=torch.float32)
            _, st = self.inverter(xb)
            stats_list.append(st.cpu())
        all_st = torch.cat(stats_list, dim=0)  # (N, 15, 20)
        g_mu = all_st.mean(dim=(0, 1))
        g_sd = all_st.std(dim=(0, 1)).clamp(min=1e-3)

        mu = torch.zeros(N_HYPOTHESES, N_SCALAR_STATS)
        sd = torch.ones(N_HYPOTHESES, N_SCALAR_STATS)
        for k in range(N_HYPOTHESES):
            m = labels_all == k
            if int(m.sum().item()) >= 4:
                xk = all_st[m, k, :]
                mu[k] = xk.mean(dim=0)
                sd[k] = xk.std(dim=0).clamp(min=1e-3)
            else:
                mu[k] = g_mu
                sd[k] = g_sd
        self.stat_mu.copy_(mu.to(dev))
        self.stat_std.copy_(sd.to(dev))

    def forward(self, patches_cv10: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(indep_logits_15 (B, 15), rank_logits_15 (B, 15))`."""
        b = patches_cv10.shape[0]
        disp_7ch, stats = self.inverter(patches_cv10)
        p, c, h, w = disp_7ch.shape[2:]

        vis_emb = self.critic_cnn(
            disp_7ch.reshape(b * N_HYPOTHESES, p, c, h, w),
            patch_drop_prob=0.25 if self.training else 0.0,
        ).reshape(b, N_HYPOTHESES, -1)

        z_st = torch.clamp((stats - self.stat_mu.unsqueeze(0)) / self.stat_std.unsqueeze(0), -6.0, 6.0)
        z_rel = z_st - z_st[:, :N_CURVES, :].mean(dim=1, keepdim=True)
        anch = self.phys_anchors.unsqueeze(0).expand(b, N_HYPOTHESES, N_PHYS_ANCHORS)
        st_emb = self.stat_mlp(torch.cat([stats, z_st, z_rel, anch], dim=-1))

        hyp_emb = self.hyp_fuse(torch.cat([vis_emb, st_emb], dim=-1))
        indep_logits_15 = self.indep_head(hyp_emb).squeeze(-1)  # (B, 15)

        ctx = self.cross_attn(hyp_emb)
        rel_ctx = torch.cat([ctx, ctx - ctx.mean(dim=1, keepdim=True)], dim=-1)
        rank_logits_15 = self.rank_head(rel_ctx).squeeze(-1) + 0.35 * indep_logits_15  # (B, 15)
        return indep_logits_15, rank_logits_15


class InvPatchDataset(Dataset):
    def __init__(self, cache_path: Path, augment: bool = False) -> None:
        if cache_path.suffix == ".pt":
            d = torch.load(cache_path, map_location="cpu", weights_only=False)
            p_t = d["patches_cv10"]
            l_t = d["labels"]
            self.patches = p_t.float() if isinstance(p_t, torch.Tensor) else torch.from_numpy(p_t.astype(np.float32))
            self.labels = l_t.long() if isinstance(l_t, torch.Tensor) else torch.from_numpy(l_t.astype(np.int64))
        else:
            d = np.load(cache_path)
            self.patches = torch.from_numpy(d["patches_cv10"].astype(np.float32))
            self.labels = torch.from_numpy(d["labels"].astype(np.int64))
        self.augment = augment

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.patches[idx].clone()
        if self.augment:
            # Shuffle within dark (0..2) and within body (3..11) + simulate 8-bit quantization jitter (+-2 CV)
            x[:3] = x[:3][torch.randperm(3)]
            x[3:N_LOCAL_PATCHES] = x[3:N_LOCAL_PATCHES][torch.randperm(N_LOCAL_PATCHES - 3)]
            if torch.rand(()) < 0.5:
                x[:N_LOCAL_PATCHES] = torch.flip(x[:N_LOCAL_PATCHES], dims=[-1])
            jitter = (torch.rand_like(x) - 0.5) * 3.5
            x = torch.clamp(x + jitter, 0.0, 1023.0)
        return x, self.labels[idx]


class InverseDisplaySolverBundle:
    """Self-contained checkpoint wrapper for 15-way `InverseDisplayNaturalnessNet`."""

    def __init__(
        self,
        model: InverseDisplayNaturalnessNet,
        device: torch.device,
        temperature: float = 1.0,
        not_log_threshold: float = 0.50,
        abstain_score_threshold: float = 0.20,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.temperature = float(temperature)
        self.not_log_threshold = float(not_log_threshold)
        self.abstain_score_threshold = float(abstain_score_threshold)

    @torch.no_grad()
    def predict_patches(self, patches_cv10: np.ndarray, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(not_log_prob (N,), indep_probs (N, 14), rank_probs (N, 14))`."""
        n = patches_cv10.shape[0]
        nl_list, ind_list, rk_list = [], [], []
        self.model.eval()
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        for i0 in range(0, n, batch_size):
            xb = torch.from_numpy(patches_cv10[i0 : i0 + batch_size]).to(self.device, dtype=torch.float32)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                ind15, rk15 = self.model(xb)
            ind15_f = ind15.float()
            rk15_f = rk15.float() / max(self.temperature, 0.1)

            prob15 = F.softmax(rk15_f, dim=-1)
            nl_p = 0.65 * prob15[:, NOT_LOG_IDX] + 0.35 * torch.sigmoid(ind15_f[:, NOT_LOG_IDX])
            rk14 = F.softmax(rk15_f[:, :N_CURVES], dim=-1)
            ind14 = torch.sigmoid(ind15_f[:, :N_CURVES])

            nl_list.append(nl_p.cpu().numpy())
            ind_list.append(ind14.cpu().numpy())
            rk_list.append(rk14.cpu().numpy())
        return (
            np.concatenate(nl_list, axis=0).astype(np.float32),
            np.concatenate(ind_list, axis=0).astype(np.float32),
            np.concatenate(rk_list, axis=0).astype(np.float32),
        )

    def predict_clips(
        self,
        frame_paths_list: list[list[Path]],
        workers: int = 10,
        patch_cache_path: Optional[Path] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cache_map: dict[str, np.ndarray] = {}
        if patch_cache_path is not None and patch_cache_path.is_file():
            with open(patch_cache_path, "rb") as f:
                cache_map = pickle.load(f)

        keys = ["|".join(str(p) for p in fp) for fp in frame_paths_list]
        missing = [(k, [str(p) for p in fp]) for k, fp in zip(keys, frame_paths_list) if k not in cache_map]

        if missing:
            w = max(1, min(workers, 12))
            if w <= 1 or len(missing) <= 4:
                for item in missing:
                    k, arr = _keyed_patch_worker(item)
                    cache_map[k] = arr
            else:
                import multiprocessing as mp

                with ProcessPoolExecutor(
                    max_workers=w,
                    mp_context=mp.get_context("spawn"),
                    initializer=init_worker_limits,
                    initargs=(1,),
                ) as ex:
                    for k, arr in ex.map(_keyed_patch_worker, missing, chunksize=16):
                        cache_map[k] = arr
            if patch_cache_path is not None:
                patch_cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(patch_cache_path, "wb") as f:
                    pickle.dump(cache_map, f)
                print(f"[inv-display] Cached {len(cache_map)} clip patch tensors -> {patch_cache_path}", flush=True)

        patches = np.stack([cache_map[k].astype(np.float32) for k in keys], axis=0)
        return self.predict_patches(patches)

    def save(self, path: Path, extra_metrics: Optional[dict[str, float]] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "temperature": self.temperature,
                "not_log_threshold": self.not_log_threshold,
                "abstain_score_threshold": self.abstain_score_threshold,
                "metrics": extra_metrics or {},
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: Optional[str] = None) -> "InverseDisplaySolverBundle":
        dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(path, map_location=dev, weights_only=False)
        model = InverseDisplayNaturalnessNet()
        model.load_state_dict(ckpt["state_dict"])
        return cls(
            model=model,
            device=dev,
            temperature=float(ckpt.get("temperature", 1.0)),
            not_log_threshold=float(ckpt.get("not_log_threshold", 0.50)),
            abstain_score_threshold=float(ckpt.get("abstain_score_threshold", 0.20)),
        )


def _gpu_augment_batch(xb: torch.Tensor, quant_jitter_cv: float = 3.5) -> torch.Tensor:
    """Fast vectorized GPU batch augmentation on `(B, 13, 3, 64, 64)` cv10 patches."""
    x = xb.clone()
    b = x.shape[0]
    dev = x.device
    # Random permutation within dark slots (0..2) and body slots (3..11)
    perm_d = torch.argsort(torch.rand((b, 3), device=dev), dim=1)
    idx_d = perm_d[:, :, None, None, None].expand(-1, -1, 3, PATCH_SIZE, PATCH_SIZE)
    x[:, :3] = torch.gather(x[:, :3], 1, idx_d)

    perm_b = torch.argsort(torch.rand((b, N_LOCAL_PATCHES - 3), device=dev), dim=1)
    idx_b = perm_b[:, :, None, None, None].expand(-1, -1, 3, PATCH_SIZE, PATCH_SIZE)
    x[:, 3:N_LOCAL_PATCHES] = torch.gather(x[:, 3:N_LOCAL_PATCHES], 1, idx_b)

    flip_m = (torch.rand((b, 1, 1, 1, 1), device=dev) < 0.5)
    x[:, :N_LOCAL_PATCHES] = torch.where(flip_m, torch.flip(x[:, :N_LOCAL_PATCHES], dims=[-1]), x[:, :N_LOCAL_PATCHES])

    if quant_jitter_cv > 0.0:
        jitter = (torch.rand_like(x) - 0.5) * float(quant_jitter_cv)
        x = torch.clamp(x + jitter, 0.0, 1023.0)
    return x


def train_inverse_display_solver(
    train_npz: Path,
    val_npz: Path,
    out_ckpt: Path,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    device_str: Optional[str] = None,
    quant_jitter_cv: float = 3.5,
) -> dict[str, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[inv-display] Loading cached patches onto {dev} (bf16={use_bf16})...", flush=True)

    tr_ds = InvPatchDataset(train_npz, augment=False)
    va_ds = InvPatchDataset(val_npz, augment=False)

    model = InverseDisplayNaturalnessNet().to(dev)
    model.fit_stat_baseline(tr_ds.patches, tr_ds.labels, batch_size=batch_size)

    # Keep float16/float32 patches resident on GPU (~460 MB in fp16 on 40GB A100) -> zero DataLoader fork/PCIe overhead!
    tr_x_dev = tr_ds.patches.to(dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)
    tr_y_dev = tr_ds.labels.to(dev)
    va_x_dev = va_ds.patches.to(dev, dtype=torch.float32)
    va_y_dev = va_ds.labels.to(dev)
    n_train = int(tr_y_dev.shape[0])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.03)

    # Class-balanced weights for 15-way classification + 1-vs-14 BCE naturalness critic
    counts = np.bincount(tr_ds.labels.numpy(), minlength=N_HYPOTHESES).astype(np.float32)
    cls_w = (counts.sum() / (N_HYPOTHESES * np.maximum(counts, 1.0))).astype(np.float32)
    cls_w_t = torch.from_numpy(cls_w).to(dev)
    pos_w_15 = torch.tensor([12.0], device=dev)

    best_score = -1e9
    best_val_acc = 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_steps = 0
        perm = torch.randperm(n_train, device=dev)
        for i0 in range(0, n_train, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = _gpu_augment_batch(tr_x_dev[idx].float(), quant_jitter_cv=quant_jitter_cv)
            yb = tr_y_dev[idx]
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                ind15, rk15 = model(xb)
                # 1 positive vs 14 hard negatives across all 15 hypotheses (including genuine Rec.709 not_log!)
                y_ind15 = F.one_hot(yb, num_classes=N_HYPOTHESES).to(ind15.dtype)
                loss_ind = F.binary_cross_entropy_with_logits(ind15, y_ind15, pos_weight=pos_w_15)
                loss_rk = F.cross_entropy(rk15, yb, weight=cls_w_t, label_smoothing=0.04)

                # Margin ranking loss pushing true restoration naturalness above hardest wrong restoration
                true_ind = ind15.gather(1, yb.unsqueeze(1)).squeeze(1)
                masked_ind = ind15.masked_fill(y_ind15.bool(), -1e4)
                hardest_neg = masked_ind.max(dim=1).values
                loss_margin = F.relu(1.2 - (true_ind - hardest_neg)).mean()

                loss = loss_rk + 0.70 * loss_ind + 0.35 * loss_margin

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            n_steps += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            v_rk_l = []
            for i0 in range(0, len(va_y_dev), batch_size):
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, rk_b = model(va_x_dev[i0 : i0 + batch_size])
                v_rk_l.append(rk_b.float())
            rk_v = torch.cat(v_rk_l, dim=0)
            val_nll = float(F.cross_entropy(rk_v, va_y_dev).item())
            vm = (va_y_dev >= 0) & (va_y_dev < N_CURVES)
            val_top1 = float((rk_v[vm, :N_CURVES].argmax(dim=1) == va_y_dev[vm]).float().mean().item()) if torch.any(vm) else 0.0
            val_all15 = float((rk_v.argmax(dim=1) == va_y_dev).float().mean().item())
            sel_score = val_top1 + 0.25 * val_all15 - 0.03 * val_nll
            if sel_score > best_score:
                best_score = sel_score
                best_val_acc = val_top1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep % 5 == 0 or ep == epochs:
            print(
                f"[inv-display] epoch {ep}/{epochs} loss={tot_loss / max(n_steps, 1):.4f} "
                f"val_curve_top1={val_top1:.4f} val_15way={val_all15:.4f} nll={val_nll:.3f}",
                flush=True,
            )

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    # NLL temperature scaling + decoupled threshold calibration on synthetic val
    model.eval()
    with torch.no_grad():
        v_rk_l = []
        for i0 in range(0, len(va_y_dev), batch_size):
            _, rk_b = model(va_x_dev[i0 : i0 + batch_size])
            v_rk_l.append(rk_b.float())
        rk15_v = torch.cat(v_rk_l, dim=0)
        best_t_temp, best_nll = 1.0, 1e9
        for t_try in np.linspace(0.60, 3.00, 25):
            nll = float(F.cross_entropy(rk15_v / float(t_try), va_y_dev).item())
            if nll < best_nll:
                best_nll, best_t_temp = nll, float(t_try)
    del tr_x_dev, tr_y_dev, va_x_dev, va_y_dev

    bundle = InverseDisplaySolverBundle(model=model, device=dev, temperature=best_t_temp)
    metrics: dict[str, float] = {
        "best_val_top1_raw": round(best_val_acc, 4),
        "temperature": round(best_t_temp, 3),
    }

    nl_p, ind_p, rk_p = bundle.predict_patches(va_ds.patches.numpy(), batch_size=batch_size)
    y_va = va_ds.labels.numpy()
    is_nl = y_va == NOT_LOG_IDX
    if np.any(is_nl) and np.any(~is_nl):
        best_t, best_f1 = 0.50, -1.0
        for t in np.linspace(0.25, 0.75, 21):
            pr = nl_p >= t
            tp = float(np.sum(pr & is_nl))
            f1 = (2.0 * tp) / max(2.0 * tp + float(np.sum(pr & (~is_nl))) + float(np.sum((~pr) & is_nl)), 1e-6)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        bundle.not_log_threshold = best_t

    log_m = (y_va >= 0) & (y_va < N_CURVES)
    if np.any(log_m):
        r_l = rk_p[log_m]
        i_l = ind_p[log_m]
        y_l = y_va[log_m]
        arg_p = np.argmax(r_l, axis=1)
        max_ind_p = np.max(i_l, axis=1)
        i_mask = i_l.copy()
        i_mask[np.arange(len(y_l)), y_l] = -1.0
        max_ind_abs = np.max(i_mask, axis=1)

        best_tau, best_obj, best_feasible = 0.20, -1e9, False
        for tau in np.linspace(0.05, 0.65, 61):
            fa = float(np.mean(max_ind_p < tau))
            feasible = fa <= 0.025
            reg_ok = (max_ind_p >= tau) & (arg_p == y_l)
            abs_ok = max_ind_abs < tau
            obj = 0.80 * float(np.mean(reg_ok)) + 0.30 * float(np.mean(reg_ok & abs_ok)) - 0.50 * fa
            if (feasible and not best_feasible) or (feasible == best_feasible and obj > best_obj):
                best_feasible, best_obj, best_tau = feasible, obj, float(tau)
                metrics["val_curve_acc"] = round(float(np.mean(reg_ok)), 4)
                metrics["val_false_abstain"] = round(fa, 4)
                metrics["val_probe_abstain"] = round(float(np.mean(abs_ok)), 4)
                metrics["val_dual"] = round(float(np.mean(reg_ok & abs_ok)), 4)
        bundle.abstain_score_threshold = best_tau

    metrics["not_log_threshold"] = round(bundle.not_log_threshold, 4)
    metrics["abstain_score_threshold"] = round(bundle.abstain_score_threshold, 4)
    bundle.save(out_ckpt, extra_metrics=metrics)
    release_gpu_memory()
    return metrics


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synth-root", type=Path, default=DATA_ROOT_DEFAULT / "synth_clips_v2")
    ap.add_argument("--cache-dir", type=Path, default=DATA_ROOT_DEFAULT / "features_cache_v2")
    ap.add_argument("--out-ckpt", type=Path, default=DATA_ROOT_DEFAULT / "runs" / "checkpoints_v2" / "inv_display_v1.pt")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)

    out_ckpt = args.out_ckpt.resolve()
    workers = max(1, min(args.workers, 14))
    gpu_ids = parse_monitor_gpu_ids()

    with managed_job(out_ckpt.parent, "train_inv_display", num_workers=workers, monitor_gpu_ids=gpu_ids or None):
        tr_patch = args.cache_dir / "inv_patches64_train.npz"
        va_patch = args.cache_dir / "inv_patches64_val.npz"
        build_patch_cache_from_manifest(args.synth_root / "train.jsonl", args.synth_root, tr_patch, workers=workers)
        build_patch_cache_from_manifest(args.synth_root / "val.jsonl", args.synth_root, va_patch, workers=workers)
        metrics = train_inverse_display_solver(
            train_npz=tr_patch,
            val_npz=va_patch,
            out_ckpt=out_ckpt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_str=args.device,
        )
        out_ckpt.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"[inv-display] Saved checkpoint -> {out_ckpt} | metrics: {metrics}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
