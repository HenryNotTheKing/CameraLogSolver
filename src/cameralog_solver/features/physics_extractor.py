"""Zero-semantic physics-informed radiometric feature extractor and unordered set / 3D histogram builder.

Guarantees zero spatial/semantic leakage:
  - 3D RGB code-value histogram (`64x64x64`) and 1D channel histograms depend strictly on the multiset of
    pixel RGB values (exact invariance under arbitrary pixel permutation).
  - Symmetric edge-blending color triplets `(M1, Mp, M2)` (Lin et al., CVPR 2004) and detrended micro-patch
    noise statistics (Matsushita & Lin, CVPR 2007; Takamatsu et al., ECCV 2008) discard all `(x, y)` coordinates,
    orient pairs canonically by luminance, and are strictly invariant to flips, 90-degree rotations, and patch shuffling.
  - Supports pooling across `K=3` frames of a clip (`p25`, `p50`, `p75`) or single-frame inputs.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from cameralogbench import curves

from cameralog_solver import CANDIDATE_CURVE_IDS

_GPU_EXTRACT_LOCK = threading.Lock()

HIST3D_BINS = 64
MAX_EDGE_TRIPLETS = 2048
MAX_FLAT_PATCHES = 2048
N_HUE_SECTORS = 8
CHROM2D_BINS = 32
PROF1D_BINS = 32
PROF_CV_EDGES = np.concatenate([np.linspace(64.0, 280.0, 17), np.linspace(280.0, 980.0, 17)[1:]]).astype(np.float64)

# Precompute per-candidate gamut matrices, whitepaper anchors, and linear-toe knee CV
_GAMUT_MATS: dict[str, np.ndarray] = {}
_CURVE_ANCHORS: dict[str, dict[str, Any]] = {}
_CURVE_TOE_KNEE_CV: dict[str, float] = {}
_CURVE_HAS_LINEAR_TOE: dict[str, float] = {}
for _cid in CANDIDATE_CURVE_IDS:
    _gid = curves.curve_gamut(_cid) or "rec709"
    _GAMUT_MATS[_cid] = curves.gamut_to_xyz(_gid).astype(np.float64)
    _anch = curves.expected_code_values(_cid)
    _CURVE_ANCHORS[_cid] = _anch
    _blk = float(_anch["cv10_float"]["black"])
    # Measure g''(y)/g'(y) across [black+10, black+130] to locate exact linear-to-log knee
    _ys = np.linspace(_blk + 10.0, min(_blk + 130.0, 350.0), 121) / 1023.0
    _h = 1e-4
    _g0 = np.asarray(curves.decode(_cid, _ys), dtype=np.float64)
    _gp = (np.asarray(curves.decode(_cid, _ys + _h), dtype=np.float64) - np.asarray(curves.decode(_cid, _ys - _h), dtype=np.float64)) / (2.0 * _h)
    _gpp = (np.asarray(curves.decode(_cid, _ys + _h), dtype=np.float64) - 2.0 * _g0 + np.asarray(curves.decode(_cid, _ys - _h), dtype=np.float64)) / (_h * _h)
    _curv = np.abs(_gpp / np.maximum(_gp, 1e-9))
    _is_lin_toe = bool(_curv[15] < 0.5)  # at black + 25 CV
    _CURVE_HAS_LINEAR_TOE[_cid] = 1.0 if _is_lin_toe else 0.0
    if _is_lin_toe:
        _bend = np.where(_curv > 1.5)[0]
        _CURVE_TOE_KNEE_CV[_cid] = float(_ys[int(_bend[0])] * 1023.0) if _bend.size > 0 else float(_blk + 60.0)
    else:
        _CURVE_TOE_KNEE_CV[_cid] = _blk

D65_XY_ARR = np.array([0.3127, 0.3290], dtype=np.float64)
D65_UV_ARR = np.array([0.19784, 0.46832], dtype=np.float64)
LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


@dataclass
class ClipRepresentation:
    """Unified zero-semantic representation of a clip (1 or 3 frames)."""

    global_features: np.ndarray           # (D_global,) float32 curve-agnostic statistics
    global_feature_names: list[str]
    candidate_features: np.ndarray        # (14, D_cand) float32 per-candidate inverse-physics features
    candidate_feature_names: list[str]
    hist3d_log: np.ndarray                # (64, 64, 64) float32 log(1 + normalized_count) in absolute code space
    flat_patch_tokens: np.ndarray         # (MAX_FLAT_PATCHES, 9) float32 [mean_RGB, haar_std_RGB, skew_RGB] in [0,1]
    edge_triplet_tokens: np.ndarray       # (MAX_EDGE_TRIPLETS, 9) float32 [M1_RGB, Mp_RGB, M2_RGB] in [0,1]
    cand_chrom2d: Optional[np.ndarray] = None  # (14, 3, 32, 32) float32 inverse-decoded CIE u'v' density maps
    cand_prof1d: Optional[np.ndarray] = None   # (14, 4, 32) float32 inverse-decoded toe/NLF/edge 1D profiles


def _load_raw_bgr_frames(paths: list[str | Path]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"Cannot read image: {p}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = np.ascontiguousarray(img[..., :3])
        out.append(img)
    return out


def load_frames_rgb_cv10(paths: list[str | Path]) -> list[np.ndarray]:
    """Load 8-bit or 16-bit lossless frames as RGB float32 on the 10-bit [0, 1023] code-value scale."""
    frames: list[np.ndarray] = []
    for img in _load_raw_bgr_frames(paths):
        rgb = img[..., ::-1]
        if rgb.dtype == np.uint8:
            cv10 = rgb.astype(np.float32) * np.float32(1023.0 / 255.0)
        elif rgb.dtype == np.uint16:
            cv10 = rgb.astype(np.float32) * np.float32(1023.0 / 65535.0)
        else:
            cv10 = rgb.astype(np.float32)
        frames.append(np.ascontiguousarray(cv10))
    return frames


def compute_3d_rgb_histogram(frames_cv10: list[np.ndarray], bins: int = HIST3D_BINS) -> np.ndarray:
    """Compute exact pixel-permutation-invariant 3D RGB joint histogram in absolute code space."""
    counts = np.zeros((bins * bins * bins,), dtype=np.int64)
    total_px = 0
    scale = bins / 1024.0
    for f in frames_cv10:
        idx = np.clip((f * scale).astype(np.int32), 0, bins - 1)
        flat_idx = idx[..., 0] * (bins * bins) + idx[..., 1] * bins + idx[..., 2]
        counts += np.bincount(flat_idx.ravel(), minlength=bins * bins * bins)
        total_px += flat_idx.size
    # Normalize to fixed 1M-pixel reference count before log1p so image resolution never shifts magnitude
    norm_counts = counts.astype(np.float32) * (1_000_000.0 / max(total_px, 1))
    return np.log1p(norm_counts).reshape(bins, bins, bins)


def extract_symmetric_edge_triplets(
    frames_cv10: list[np.ndarray],
    span: int = 3,
    max_triplets: int = MAX_EDGE_TRIPLETS,
) -> np.ndarray:
    """Extract orientation-canonicalized, coordinate-free color edge triplets `(M1, Mp, M2)` in [0, 1023].

    Checks both horizontal and vertical symmetric spans of `+-span` pixels so 90-degree rotations and
    flips produce the exact same candidate pool. Orders endpoints so `luma(M1) <= luma(M2)`.
    """
    m1_list, mp_list, m2_list, score_list = [], [], [], []
    s = span
    for f in frames_cv10:
        h, w = f.shape[:2]
        if h < 2 * s + 4 or w < 2 * s + 4:
            continue
        # Horizontal symmetric triplets with outer stability check (ensures M1, M2 sit on locally flat sides)
        if w >= 2 * s + 3:
            a_out = f[:, 0 : w - 2 * s - 2]
            a = f[:, 1 : w - 2 * s - 1]
            m = f[:, 1 + s : w - s - 1]
            b = f[:, 1 + 2 * s : w - 1]
            b_out = f[:, 2 + 2 * s : w]
            _collect_valid_triplets(a_out, a, m, b, b_out, m1_list, mp_list, m2_list, score_list)

        # Vertical symmetric triplets with outer stability check
        if h >= 2 * s + 3:
            a_out = f[0 : h - 2 * s - 2, :]
            a = f[1 : h - 2 * s - 1, :]
            m = f[1 + s : h - s - 1, :]
            b = f[1 + 2 * s : h - 1, :]
            b_out = f[2 + 2 * s :, :]
            _collect_valid_triplets(a_out, a, m, b, b_out, m1_list, mp_list, m2_list, score_list)

    if not m1_list:
        return np.zeros((0, 3, 3), dtype=np.float64)

    m1_all = np.concatenate(m1_list, axis=0)
    mp_all = np.concatenate(mp_list, axis=0)
    m2_all = np.concatenate(m2_list, axis=0)
    scores = np.concatenate(score_list, axis=0)

    # Canonicalize endpoint order: luma(M1) <= luma(M2) (tie-break by R, G, B)
    l1 = m1_all @ LUMA_WEIGHTS
    l2 = m2_all @ LUMA_WEIGHTS
    swap = (l1 > l2) | ((l1 == l2) & (m1_all[:, 0] > m2_all[:, 0]))
    m1_can = np.where(swap[:, None], m2_all, m1_all)
    m2_can = np.where(swap[:, None], m1_all, m2_all)

    if len(scores) > max_triplets:
        # Canonical tie-breaking by color values so selection is 100% independent of scan/frame order
        order = np.lexsort((mp_all[:, 2], mp_all[:, 1], mp_all[:, 0], m1_can[:, 0], -np.round(scores, 8)))[:max_triplets]
        m1_can, mp_all, m2_can = m1_can[order], mp_all[order], m2_can[order]
    else:
        order = np.lexsort((mp_all[:, 2], mp_all[:, 1], mp_all[:, 0], m1_can[:, 0]))
        m1_can, mp_all, m2_can = m1_can[order], mp_all[order], m2_can[order]

    return np.stack([m1_can, mp_all, m2_can], axis=1).astype(np.float64)


def _collect_valid_triplets(
    a_out: np.ndarray,
    a: np.ndarray,
    m: np.ndarray,
    b: np.ndarray,
    b_out: np.ndarray,
    m1_list: list[np.ndarray],
    mp_list: list[np.ndarray],
    m2_list: list[np.ndarray],
    score_list: list[np.ndarray],
) -> None:
    diff = b - a
    dist_sq = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1] + diff[..., 2] * diff[..., 2]
    pre = dist_sq >= (36.0 ** 2)
    if not np.any(pre):
        return

    pa_out = a_out[pre]
    pa = a[pre]
    pm = m[pre]
    pb = b[pre]
    pb_out = b_out[pre]

    valid = (
        (np.min(pa, axis=-1) > 8.0)
        & (np.min(pb, axis=-1) > 8.0)
        & (np.max(pa, axis=-1) < 1012.0)
        & (np.max(pb, axis=-1) < 1012.0)
        & (np.max(np.abs(pa - pa_out), axis=-1) < 14.0)
        & (np.max(np.abs(pb - pb_out), axis=-1) < 14.0)
    )
    if not np.any(valid):
        return

    va = pa[valid].astype(np.float64)
    vm = pm[valid].astype(np.float64)
    vb = pb[valid].astype(np.float64)
    vdiff = vb - va
    vd2 = np.sum(vdiff * vdiff, axis=-1)
    t = np.sum((vm - va) * vdiff, axis=-1) / np.maximum(vd2, 1e-6)
    # Midpoint must sit genuinely inside the transition [0.22, 0.78] and not be a 3rd occluded object
    proj = va + t[:, None] * vdiff
    ortho_err = np.linalg.norm(vm - proj, axis=-1) / np.sqrt(vd2)
    keep = (t >= 0.22) & (t <= 0.78) & (ortho_err <= 0.22)
    if not np.any(keep):
        return

    va, vm, vb, vd2, ortho_err = va[keep], vm[keep], vb[keep], vd2[keep], ortho_err[keep]
    # Score favors strong chroma/luminance span and clean edge transition
    chroma_span = np.std(vb - va, axis=-1) + 10.0
    snr_score = np.sqrt(vd2) * chroma_span / (1.0 + 10.0 * ortho_err)
    m1_list.append(va)
    mp_list.append(vm)
    m2_list.append(vb)
    score_list.append(snr_score)


def extract_detrended_micro_patches(
    frames_cv10: list[np.ndarray],
    patch_size: int = 8,
    max_patches: int = MAX_FLAT_PATCHES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract coordinate-free micro-patch statistics using 2D diagonal Haar wavelet residuals.

    The 2x2 saddle filter `[+1, -1; -1, +1] / 2` cancels any linear illumination gradient across the patch,
    yielding pure local noise variance and skewness invariant to 90-degree rotations and flips.

    Returns:
      means_cv10: (N, 3) float64
      haar_stds_cv10: (N, 3) float64
      skews: (N, 3) float64
    """
    means_all, stds_all, skews_all = [], [], []
    p = patch_size
    for f in frames_cv10:
        h, w = f.shape[:2]
        nh, nw = h // p, w // p
        if nh < 2 or nw < 2:
            continue
        cropped = f[: nh * p, : nw * p].reshape(nh, p, nw, p, 3).transpose(0, 2, 1, 3, 4)
        blocks = cropped.reshape(-1, p, p, 3).astype(np.float64)
        b_mean = blocks.mean(axis=(1, 2))
        # 2x2 diagonal Haar high-pass canceling planar shading gradients
        h00 = blocks[:, 0::2, 0::2, :]
        h01 = blocks[:, 0::2, 1::2, :]
        h10 = blocks[:, 1::2, 0::2, :]
        h11 = blocks[:, 1::2, 1::2, :]
        haar = 0.5 * (h00 - h01 - h10 + h11)
        b_haar_std = np.sqrt(np.mean(haar * haar, axis=(1, 2)) + 1e-8)

        centered = blocks - b_mean[:, None, None, :]
        c_std = np.sqrt(np.mean(centered * centered, axis=(1, 2))) + 1e-4

        # Reject textured edges BEFORE computing third-moment skewness
        not_edge = np.mean(c_std, axis=-1) <= (2.8 * np.mean(b_haar_std, axis=-1) + 6.0)
        valid = not_edge & (np.min(b_mean, axis=-1) > 1.0) & (np.max(b_mean, axis=-1) < 1020.0)
        if np.any(valid):
            z_val = centered[valid] / c_std[valid, None, None, :]
            b_skew_v = np.clip(np.mean(z_val * z_val * z_val, axis=(1, 2)), -5.0, 5.0)
            means_all.append(b_mean[valid])
            stds_all.append(b_haar_std[valid])
            skews_all.append(b_skew_v)

    if not means_all:
        z = np.zeros((1, 3), dtype=np.float64)
        return z, z + 1.0, z

    means = np.concatenate(means_all, axis=0)
    stds = np.concatenate(stds_all, axis=0)
    skews = np.concatenate(skews_all, axis=0)

    return _select_canonical_flat_patches(means, stds, skews, max_patches)


def _select_canonical_flat_patches(
    means: np.ndarray,
    stds: np.ndarray,
    skews: np.ndarray,
    max_patches: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    luma = means @ LUMA_WEIGHTS
    qs = np.quantile(luma, np.linspace(0.0, 1.0, 9))
    per_bin = max(1, max_patches // 8)
    chosen_idx: list[np.ndarray] = []
    mean_std = stds.mean(axis=-1)
    for bi in range(8):
        lo, hi = qs[bi], qs[bi + 1]
        mask = (luma >= lo) & (luma <= hi if bi == 7 else luma < hi)
        idxs = np.flatnonzero(mask)
        if idxs.size == 0:
            continue
        sub_order = np.lexsort((means[idxs, 2], means[idxs, 1], means[idxs, 0], np.round(mean_std[idxs], 8)))[:per_bin]
        chosen_idx.append(idxs[sub_order])

    if not chosen_idx:
        return means[:max_patches], stds[:max_patches], skews[:max_patches]
    sel = np.concatenate(chosen_idx, axis=0)[:max_patches]
    # Canonical sort by (luma, R, G, B) so block order is completely independent of image (x, y)
    sort_key = np.lexsort((means[sel, 2], means[sel, 1], means[sel, 0], luma[sel]))
    sel = sel[sort_key]
    return means[sel], stds[sel], skews[sel]


def _select_gamut_from_blocks(pts: np.ndarray, max_samples: int) -> np.ndarray:
    unclipped = pts[(np.max(pts, axis=-1) < 1010.0) & (np.min(pts, axis=-1) > 2.0)]
    if unclipped.shape[0] == 0:
        unclipped = pts
    chroma = np.max(unclipped, axis=-1) - np.min(unclipped, axis=-1)
    if unclipped.shape[0] > max_samples:
        n_hi = max_samples // 2
        hi_idx = np.lexsort((unclipped[:, 2], unclipped[:, 1], unclipped[:, 0], -np.round(chroma, 8)))[:n_hi]
        rem_mask = np.ones(unclipped.shape[0], dtype=bool)
        rem_mask[hi_idx] = False
        rem = unclipped[rem_mask]
        luma_rem = rem @ LUMA_WEIGHTS
        luma_order = np.lexsort((rem[:, 2], rem[:, 1], rem[:, 0], np.round(luma_rem, 8)))
        stride = max(1, len(luma_order) // (max_samples - n_hi))
        mid_pts = rem[luma_order[::stride][: max_samples - n_hi]]
        return np.concatenate([unclipped[hi_idx], mid_pts], axis=0)
    return unclipped


def extract_color_gamut_samples(frames_cv10: list[np.ndarray], max_samples: int = 4096) -> np.ndarray:
    """Coordinate-free sample of 8x8 block-averaged RGB values emphasizing both saturated and mid-tone colors."""
    blocks_all = []
    for f in frames_cv10:
        h, w = f.shape[:2]
        nh, nw = h // 8, w // 8
        if nh < 1 or nw < 1:
            blocks_all.append(f.reshape(-1, 3).astype(np.float64))
            continue
        b = f[: nh * 8, : nw * 8].reshape(nh, 8, nw, 8, 3).mean(axis=(1, 3)).reshape(-1, 3).astype(np.float64)
        blocks_all.append(b)
    pts = np.concatenate(blocks_all, axis=0)
    return _select_gamut_from_blocks(pts, max_samples)


def _detect_plateau_from_hist1024(hist: np.ndarray, n: int) -> tuple[float, float]:
    n = max(int(n), 1)
    nz = np.flatnonzero(hist)
    if nz.size == 0:
        return -1.0, 0.0
    p9995_idx = int(np.searchsorted(np.cumsum(hist), 0.9995 * n))
    hi = min(1023, p9995_idx + 4)
    lo = max(500, hi - 50)
    best_cv = -1.0
    best_mass = 0.0
    for c in range(hi, lo - 1, -1):
        mass = float(hist[max(0, c - 2) : min(1024, c + 3)].sum())
        if mass < max(150.0, 4e-5 * n):
            continue
        below_slice = hist[max(0, c - 32) : max(1, c - 6)]
        med_below = float(np.median(below_slice)) if below_slice.size else 0.0
        above_mass = float(hist[min(1024, c + 4) :].sum())
        if mass >= 3.0 * max(med_below * 5.0, 1.0) and above_mass <= 0.25 * mass:
            if mass > best_mass:
                best_mass = mass
                best_cv = float(c)
    if best_cv > 0:
        clip_frac = float(hist[max(0, int(best_cv) - 3) :].sum() / n)
    else:
        clip_frac = float(hist[1018:].sum() / n)
    return best_cv, clip_frac


def _detect_plateau_1d(vals_cv10: np.ndarray) -> tuple[float, float]:
    """Detect narrow highlight clipping spike in a 1D code-value array; returns (plateau_cv or -1, clipped_frac)."""
    bins = np.clip(np.rint(vals_cv10).astype(np.int32), 0, 1023)
    hist = np.bincount(bins, minlength=1024).astype(np.float64)
    return _detect_plateau_from_hist1024(hist, vals_cv10.size)


def compute_global_curve_agnostic_features(
    frames_cv10: list[np.ndarray],
    flat_means: np.ndarray,
    flat_stds: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Extract curve-agnostic pixel distribution, shadow floor, highlight spike, and 1D histogram smoothness."""
    all_rgb = np.concatenate([f.reshape(-1, 3) for f in frames_cv10], axis=0)
    luma = all_rgb @ LUMA_WEIGHTS.astype(np.float32)
    min_ch = np.min(all_rgb, axis=-1)
    max_ch = np.max(all_rgb, axis=-1)
    chroma = max_ch - min_ch

    pct_levels = [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 99.9]
    feats: list[float] = []
    names: list[str] = []

    for ch_idx, ch_name in enumerate(("R", "G", "B")):
        ps = np.percentile(all_rgb[:, ch_idx], pct_levels)
        for p, v in zip(pct_levels, ps):
            feats.append(float(v) / 1023.0)
            names.append(f"glob_{ch_name}_p{str(p).replace('.', '_')}")

    for arr, nm in ((luma, "Y"), (min_ch, "minRGB"), (max_ch, "maxRGB"), (chroma, "chroma")):
        ps = np.percentile(arr, [0.1, 1.0, 10.0, 50.0, 90.0, 99.0, 99.9])
        for p, v in zip([0.1, 1.0, 10.0, 50.0, 90.0, 99.0, 99.9], ps):
            feats.append(float(v) / 1023.0)
            names.append(f"glob_{nm}_p{str(p).replace('.', '_')}")

    # Dynamic range & contrast proxies (crucial for separating Not-Log / D-Log M from true Log)
    y_p1, y_p5, y_p10, y_p50, y_p90, y_p95, y_p99 = np.percentile(luma, [1, 5, 10, 50, 90, 95, 99])
    feats.extend(
        [
            float(y_p90 - y_p10) / 1023.0,
            float(y_p95 - y_p5) / 1023.0,
            float(y_p99 - y_p1) / 1023.0,
            float(np.std(luma)) / 1023.0,
            float(np.mean(chroma)) / 1023.0,
            float(np.percentile(chroma, 95) / max(float(y_p90 - y_p10), 10.0)),
            # Fraction of pixels below 90 CV (Log curves with black>=94 rarely have pixels <85 unless graded/video-0)
            float(np.mean(min_ch < 85.0)),
            float(np.mean(min_ch < 60.0)),
            float(np.mean(min_ch < 120.0)),
            float(np.mean(min_ch < 148.0)),
            float(np.mean(max_ch > 945.0)),
            float(np.mean(max_ch > 1005.0)),
        ]
    )
    names.extend(
        [
            "glob_contrast_p90_p10",
            "glob_contrast_p95_p5",
            "glob_contrast_p99_p1",
            "glob_luma_std",
            "glob_chroma_mean",
            "glob_chroma_to_contrast",
            "glob_frac_below_85cv",
            "glob_frac_below_60cv",
            "glob_frac_below_120cv",
            "glob_frac_below_148cv",
            "glob_frac_above_945cv",
            "glob_frac_above_1005cv",
        ]
    )

    # Dark floor from flat micro-patches & highlight clipping plateau
    flat_min = np.min(flat_means, axis=-1)
    floor_p01 = float(np.percentile(flat_min, 0.5))
    floor_p05 = float(np.percentile(flat_min, 5.0))
    floor_spread = floor_p05 - floor_p01
    noise_floor = float(np.median(flat_stds[flat_min <= np.percentile(flat_min, 10.0)]))
    plat_max, clip_frac = _detect_plateau_1d(max_ch)
    plat_r, _ = _detect_plateau_1d(all_rgb[:, 0])
    plat_g, _ = _detect_plateau_1d(all_rgb[:, 1])
    plat_b, _ = _detect_plateau_1d(all_rgb[:, 2])

    feats.extend(
        [
            floor_p01 / 1023.0,
            floor_p05 / 1023.0,
            floor_spread / 1023.0,
            noise_floor / 1023.0,
            float(floor_spread <= 6.0 and floor_p01 <= 165.0),
            (plat_max / 1023.0) if plat_max > 0 else -0.1,
            clip_frac,
            float(plat_r > 0 and plat_g > 0 and abs(plat_r - plat_g) > 8.0),
            (max(plat_r, plat_g, plat_b) - min(x for x in (plat_r, plat_g, plat_b) if x > 0)) / 1023.0
            if sum(x > 0 for x in (plat_r, plat_g, plat_b)) >= 2
            else 0.0,
        ]
    )
    names.extend(
        [
            "glob_flat_floor_p01",
            "glob_flat_floor_p05",
            "glob_flat_floor_spread",
            "glob_noise_at_floor",
            "glob_has_true_black_cluster",
            "glob_plateau_cv",
            "glob_clipped_frac",
            "glob_staggered_channel_clip",
            "glob_channel_plateau_spread",
        ]
    )

    # 8-bit histogram combing / smoothness indicator (detects LUT grading or re-quantization gaps)
    u8_luma = np.clip(np.rint(luma * (255.0 / 1023.0)).astype(np.int32), 0, 255)
    h256 = np.bincount(u8_luma, minlength=256).astype(np.float64)
    h256 /= max(h256.sum(), 1.0)
    active = h256[16:240]
    comb_roughness = float(np.mean(np.abs(np.diff(active, n=2))) / (np.mean(active) + 1e-6))
    zero_bin_frac = float(np.mean(active == 0.0))
    feats.extend([comb_roughness, zero_bin_frac, float(len(frames_cv10)) / 3.0])
    names.extend(["glob_hist256_roughness", "glob_hist256_zero_frac", "glob_n_frames_norm"])

    return np.asarray(feats, dtype=np.float32), names


def _decode_for_candidate(curve_id: str, code01: np.ndarray, ei: Optional[int] = None) -> np.ndarray:
    return np.asarray(curves.decode(curve_id, code01, ei), dtype=np.float64)


def compute_candidate_physics_matrix(
    edge_triplets_cv10: np.ndarray,
    flat_means_cv10: np.ndarray,
    flat_stds_cv10: np.ndarray,
    flat_skews: np.ndarray,
    gamut_pts_cv10: np.ndarray,
    floor_p01_cv: float,
    has_true_black: bool,
    plateau_cv: float,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Compute `(14, D_cand)` inverse-physics matrix plus `cand_chrom2d (14,3,32,32)` and `cand_prof1d (14,4,32)`."""
    edge01 = edge_triplets_cv10 / 1023.0 if edge_triplets_cv10.shape[0] > 0 else None
    flat_m01 = flat_means_cv10 / 1023.0
    flat_s01 = flat_stds_cv10 / 1023.0
    gamut01 = gamut_pts_cv10 / 1023.0

    # Precompute code-space 32-bin normalized noise profile (shared across candidates)
    flat_luma_cv = flat_means_cv10 @ LUMA_WEIGHTS if flat_means_cv10.shape[0] > 0 else np.zeros((0,), dtype=np.float64)
    flat_std_mean = np.mean(flat_stds_cv10, axis=-1) if flat_stds_cv10.shape[0] > 0 else np.zeros((0,), dtype=np.float64)
    raw_noise_prof = np.zeros((PROF1D_BINS,), dtype=np.float32)
    bin_centers = 0.5 * (PROF_CV_EDGES[:-1] + PROF_CV_EDGES[1:])
    if flat_luma_cv.size >= 8:
        med_all_std = float(np.median(flat_std_mean)) + 1e-4
        b_idx_flat = np.clip(np.searchsorted(PROF_CV_EDGES, flat_luma_cv, side="right") - 1, 0, PROF1D_BINS - 1)
        for bi in range(PROF1D_BINS):
            mb = b_idx_flat == bi
            if np.any(mb):
                raw_noise_prof[bi] = float(np.clip(np.median(flat_std_mean[mb]) / med_all_std, 0.0, 4.0))
        # Noise peak location in lower half [64..320 CV] where linear-to-log knee sits
        low_bins = raw_noise_prof[:18]
        if float(np.max(low_bins)) > 0.0:
            peak_bin = int(np.argmax(low_bins))
            noise_peak_cv = float(bin_centers[peak_bin])
        else:
            noise_peak_cv = 160.0
    else:
        b_idx_flat = np.zeros((0,), dtype=np.int64)
        noise_peak_cv = 160.0

    edge_mid_cv = edge_triplets_cv10[:, 1, :] @ LUMA_WEIGHTS if (edge01 is not None and edge01.shape[0] > 0) else np.zeros((0,), dtype=np.float64)
    b_idx_edge = np.clip(np.searchsorted(PROF_CV_EDGES, edge_mid_cv, side="right") - 1, 0, PROF1D_BINS - 1) if edge_mid_cv.size > 0 else np.zeros((0,), dtype=np.int64)
    gamut_luma_cv = gamut_pts_cv10 @ LUMA_WEIGHTS if gamut_pts_cv10.shape[0] > 0 else np.zeros((0,), dtype=np.float64)

    cand_chrom2d = np.zeros((len(CANDIDATE_CURVE_IDS), 3, CHROM2D_BINS, CHROM2D_BINS), dtype=np.float32)
    cand_prof1d = np.zeros((len(CANDIDATE_CURVE_IDS), 4, PROF1D_BINS), dtype=np.float32)

    raw_rows: list[list[float]] = []
    base_names = [
        # 1. Edge linear-blending collinearity invariants (Lin et al., CVPR 2004) - exposure & WB invariant!
        "edge_collinear_med",
        "edge_collinear_p25",
        "edge_collinear_p75",
        "edge_collinear_toe",
        "edge_collinear_lowmid",
        "edge_collinear_mid",
        "edge_collinear_bright",
        "edge_toe_to_mid_ratio",
        "edge_signed_bow_mean",
        "edge_signed_bow_abs",
        # 2. Noise Level Function (NLF) affine linearity, skewness & linear-toe knee alignment
        "nlf_affine_nrmse",
        "nlf_quad_curvature",
        "nlf_neg_slope_penalty",
        "nlf_decoded_skew_abs",
        "noise_peak_knee_err",
        "noise_toe_slope",
        "has_linear_toe_flag",
        # 3. 3D Gamut geometry & saturation-normalized CIE u'v' / xy manifold fit
        "gamut_neg_lin_frac_1e3",
        "gamut_neg_lin_frac_1e2",
        "gamut_neg_lin_min",
        "gamut_neg_ch_depth_p01",
        "gamut_imag_frac_1_00",
        "gamut_imag_frac_1_04",
        "gamut_purity_p50",
        "gamut_purity_p90",
        "gamut_purity_p98",
        "gamut_purity_p995",
        *[f"gamut_sector_rel_{si}" for si in range(N_HUE_SECTORS)],
        "uv_aspect_ratio",
        "uv_angle_sin",
        "uv_angle_cos",
        "uv_neutral_dist",
        # 4. Shadow black-level, video-levels & highlight clipping consistency
        "black_delta_norm",
        "black_below_violation",
        "black_true_match_err",
        "black_video_levels_err",
        "expo_log_key_stops",
        "expo_abs_stops",
        "clip_code1_violation",
        "clip_ei_table_match",
        "slope_per_stop_norm",
    ]

    for c_idx, cid in enumerate(CANDIDATE_CURVE_IDS):
        anch = _CURVE_ANCHORS[cid]
        black_cv = float(anch["cv10_float"]["black"])
        toe_knee_cv = _CURVE_TOE_KNEE_CV[cid]
        has_lin_toe = _CURVE_HAS_LINEAR_TOE[cid]
        video_black_cv = 64.0 + 876.0 * (black_cv / 1023.0)
        slope_cv = float(anch["slope_per_stop_at_grey"])
        mat_xyz = _GAMUT_MATS[cid]

        cand_prof1d[c_idx, 0, :] = raw_noise_prof

        # --- (1) Edge 3D collinearity & fine toe-to-highlight breakdown ---
        best_perp_err = None
        if edge01 is not None and edge01.shape[0] >= 8:
            eis_to_check = (400, 800, 1600) if cid == "arri_logc3" else (None,)
            best_edge_tuple = None
            for ei_try in eis_to_check:
                lin_tri = _decode_for_candidate(cid, edge01, ei_try)  # (N, 3, 3)
                l1, lp, l2 = lin_tri[:, 0, :], lin_tri[:, 1, :], lin_tri[:, 2, :]
                chord = l2 - l1
                rel = lp - l1
                cross = np.cross(chord, rel)
                chord_norm = np.linalg.norm(chord, axis=-1)
                scale_norm = np.linalg.norm(l1, axis=-1) + np.linalg.norm(l2, axis=-1) + 1e-6
                perp_err = np.linalg.norm(cross, axis=-1) / (chord_norm * scale_norm + 1e-9)

                alpha = np.clip(np.sum(rel * chord, axis=-1) / (chord_norm ** 2 + 1e-9), 0.0, 1.0)
                interp = l1 + alpha[:, None] * chord
                bow = np.sum((lp - interp) * LUMA_WEIGHTS[None, :], axis=-1) / (
                    np.sum((np.abs(l1) + np.abs(l2)) * LUMA_WEIGHTS[None, :], axis=-1) + 1e-6
                )
                med_err = float(np.median(perp_err))
                if best_edge_tuple is None or med_err < best_edge_tuple[0]:
                    toe_m = edge_mid_cv < 175.0
                    low_m = (edge_mid_cv >= 175.0) & (edge_mid_cv < 260.0)
                    mid_m = (edge_mid_cv >= 260.0) & (edge_mid_cv < 440.0)
                    hi_m = edge_mid_cv >= 440.0
                    e_toe = float(np.median(perp_err[toe_m])) if np.any(toe_m) else med_err
                    e_low = float(np.median(perp_err[low_m])) if np.any(low_m) else med_err
                    e_mid = float(np.median(perp_err[mid_m])) if np.any(mid_m) else med_err
                    e_hi = float(np.median(perp_err[hi_m])) if np.any(hi_m) else med_err
                    best_perp_err = perp_err
                    best_edge_tuple = (
                        med_err,
                        float(np.percentile(perp_err, 25)),
                        float(np.percentile(perp_err, 75)),
                        e_toe,
                        e_low,
                        e_mid,
                        e_hi,
                        float(np.clip(e_toe / (e_mid + 1e-4), 0.0, 5.0)),
                        float(np.mean(bow)),
                        float(np.abs(np.mean(bow))),
                    )
            assert best_edge_tuple is not None
            edge_feats = list(best_edge_tuple)
            if best_perp_err is not None:
                for bi in range(PROF1D_BINS):
                    mb = b_idx_edge == bi
                    if np.any(mb):
                        cand_prof1d[c_idx, 3, bi] = float(np.clip(np.median(best_perp_err[mb]) * 5.0, 0.0, 2.0))
        else:
            edge_feats = [0.05, 0.02, 0.09, 0.05, 0.05, 0.05, 0.05, 1.0, 0.0, 0.0]

        # --- (2) Noise Level Function (NLF) affine linearity, skewness & toe-knee alignment ---
        eps_step = 1.5 / 1023.0
        lin_m = _decode_for_candidate(cid, flat_m01)
        lin_hi = _decode_for_candidate(cid, np.minimum(flat_m01 + eps_step, 1.0))
        lin_lo = _decode_for_candidate(cid, np.maximum(flat_m01 - eps_step, 0.0))
        deriv = (lin_hi - lin_lo) / (2.0 * eps_step)
        var_lin = (deriv * flat_s01) ** 2  # (P, 3)

        valid_nlf = (lin_m > 0.002) & (flat_m01 > (black_cv + 8.0) / 1023.0) & (flat_m01 < 0.94)
        if np.sum(valid_nlf) >= 12:
            x_lin = lin_m[valid_nlf]
            v_lin = var_lin[valid_nlf]
            x_scale = float(np.percentile(x_lin, 95)) + 1e-6
            xn = np.clip(x_lin / x_scale, 0.0, 2.0)
            v_scale = float(np.percentile(v_lin, 90)) + 1e-12
            vn = np.clip(v_lin / v_scale, 0.0, 5.0)

            A1 = np.column_stack([xn, np.ones_like(xn)])
            coef1, _, _, _ = np.linalg.lstsq(A1, vn, rcond=None)
            pred1 = A1 @ coef1
            nrmse1 = float(np.sqrt(np.mean((vn - pred1) ** 2)) / (np.std(vn) + 1e-4))
            neg_slope_pen = float(max(0.0, -coef1[0]))

            A2 = np.column_stack([xn * xn, xn, np.ones_like(xn)])
            coef2, _, _, _ = np.linalg.lstsq(A2, vn, rcond=None)
            quad_curv = float(abs(coef2[0]) / (abs(coef2[1]) + abs(coef2[0]) + 0.1))

            d2 = (lin_hi - 2.0 * lin_m + lin_lo) / (eps_step ** 2)
            skew_lin = flat_skews[valid_nlf] + 3.0 * (d2[valid_nlf] / np.maximum(deriv[valid_nlf], 1e-6)) * flat_s01[valid_nlf]
            skew_abs = float(np.median(np.abs(np.clip(skew_lin, -5.0, 5.0))))

            # Populate 1D NLF profile channels 1 (log linear variance) and 2 (local affine residual)
            p_x_mean = np.mean(lin_m, axis=-1) / x_scale
            p_v_mean = np.mean(var_lin, axis=-1) / v_scale
            for bi in range(PROF1D_BINS):
                mb = b_idx_flat == bi
                if np.any(mb):
                    xm_b = float(np.clip(np.median(p_x_mean[mb]), 0.0, 2.0))
                    vm_b = float(np.clip(np.median(p_v_mean[mb]), 0.0, 5.0))
                    cand_prof1d[c_idx, 1, bi] = float(np.log1p(vm_b))
                    cand_prof1d[c_idx, 2, bi] = float(np.clip(vm_b - (coef1[0] * xm_b + coef1[1]), -2.0, 2.0))
        else:
            nrmse1, quad_curv, neg_slope_pen, skew_abs = 1.0, 0.5, 0.0, 0.5

        noise_peak_knee_err = float(abs(noise_peak_cv - toe_knee_cv) / 100.0)
        # Slope of code-space noise inside the candidate's theoretical toe window [black+5, max(knee, black+75)]
        toe_hi_cv = max(toe_knee_cv, black_cv + 75.0)
        m_toe_n = (flat_luma_cv >= black_cv + 5.0) & (flat_luma_cv <= toe_hi_cv)
        if np.sum(m_toe_n) >= 8:
            t_x = (flat_luma_cv[m_toe_n] - black_cv) / 100.0
            t_y = flat_std_mean[m_toe_n] / (float(np.median(flat_std_mean[m_toe_n])) + 1e-4)
            A_t = np.column_stack([t_x, np.ones_like(t_x)])
            c_t, _, _, _ = np.linalg.lstsq(A_t, t_y, rcond=None)
            noise_toe_slope = float(np.clip(c_t[0], -3.0, 3.0))
        else:
            noise_toe_slope = 0.0

        nlf_feats = [nrmse1, quad_curv, neg_slope_pen, skew_abs, noise_peak_knee_err, noise_toe_slope, has_lin_toe]

        # --- (3) 3D Gamut geometry, unclamped negative-channel depth & CIE u'v' 2D manifold ---
        g_lin = _decode_for_candidate(cid, gamut01)  # (G, 3)
        neg_1e3 = float(np.mean(np.any(g_lin < -0.001, axis=-1)))
        neg_1e2 = float(np.mean(np.any(g_lin < -0.010, axis=-1)))
        neg_min = float(np.clip(np.percentile(np.min(g_lin, axis=-1), 1.0), -1.0, 0.5))
        g_luma_lin = np.maximum(g_lin @ LUMA_WEIGHTS, 1e-4)
        neg_ch_depth_p01 = float(np.clip(np.percentile(np.min(g_lin, axis=-1) / g_luma_lin, 1.0), -2.0, 0.5))

        above_black = np.min(gamut_pts_cv10, axis=-1) >= (black_cv + 10.0)
        if np.sum(above_black) >= 8:
            # Use unclamped g_lin for true chromaticity geometry (avoid clipping negative channels to 0)
            xyz = g_lin[above_black] @ mat_xyz.T
            s_xyz = np.sum(xyz, axis=-1)
            denom_uv = xyz[:, 0] + 15.0 * xyz[:, 1] + 3.0 * xyz[:, 2]
            ok_xyz = (s_xyz > 1e-6) & (xyz[:, 1] > 1e-6) & (denom_uv > 1e-6)
            if np.sum(ok_xyz) >= 8:
                xyz_ok = xyz[ok_xyz]
                xy = xyz_ok[:, :2] / s_xyz[ok_xyz, None]
                pur = np.clip(curves.relative_purity(xy), 0.0, 3.0)
                imag_100 = float(np.mean(pur > 1.0))
                imag_104 = float(np.mean(pur > 1.04))
                p50, p90, p98, p995 = [float(x) for x in np.percentile(pur, [50, 90, 98, 99.5])]

                dxy = xy - D65_XY_ARR[None, :]
                ang = (np.arctan2(dxy[:, 1], dxy[:, 0]) + math.pi) / (2.0 * math.pi) * N_HUE_SECTORS
                sec_idx = np.clip(ang.astype(np.int32), 0, N_HUE_SECTORS - 1)
                sec_rel = []
                denom_p = max(p98, 0.05) + 0.05
                for si in range(N_HUE_SECTORS):
                    m_s = sec_idx == si
                    sec_rel.append(float(np.percentile(pur[m_s], 95) / denom_p) if np.any(m_s) else 0.0)

                # CIE 1976 (u', v') 2D manifold geometry + (3, 32, 32) density map
                duv_denom = denom_uv[ok_xyz]
                u_p = 4.0 * xyz_ok[:, 0] / duv_denom
                v_p = 9.0 * xyz_ok[:, 1] / duv_denom
                uv = np.stack([u_p, v_p], axis=-1)
                duv = uv - D65_UV_ARR[None, :]
                cov = (duv.T @ duv) / max(len(duv), 1)
                eigvals, eigvecs = np.linalg.eigh(cov)
                lam2, lam1 = max(float(eigvals[0]), 1e-8), max(float(eigvals[1]), 1e-8)
                uv_aspect = float(np.clip(lam1 / lam2, 1.0, 20.0))
                # Canonicalize principal eigenvector sign so angle is invariant
                v1 = eigvecs[:, 1]
                if v1[0] < 0:
                    v1 = -v1
                uv_sin = float(v1[1])
                uv_cos = float(v1[0])
                # Neutral cluster centroid distance from D65 (lowest 25% purity points)
                low_p_m = pur <= np.percentile(pur, 25)
                if np.any(low_p_m):
                    uv_neut_dist = float(np.linalg.norm(np.median(duv[low_p_m], axis=0)))
                else:
                    uv_neut_dist = float(np.linalg.norm(np.median(duv, axis=0)))

                # Fill cand_chrom2d (3, 32, 32) on u' in [0.0, 0.64], v' in [0.04, 0.60]
                ui = np.clip(((u_p - 0.0) / 0.64 * CHROM2D_BINS).astype(np.int32), 0, CHROM2D_BINS - 1)
                vi = np.clip(((v_p - 0.04) / 0.56 * CHROM2D_BINS).astype(np.int32), 0, CHROM2D_BINS - 1)
                flat_uv = vi * CHROM2D_BINS + ui
                n_ok = float(len(flat_uv))
                h0 = np.bincount(flat_uv, minlength=CHROM2D_BINS * CHROM2D_BINS).astype(np.float32)
                h0 = np.log1p(h0 * (1000.0 / max(n_ok, 1.0)))
                h0 /= max(float(h0.max()), 1e-6)
                cand_chrom2d[c_idx, 0] = h0.reshape(CHROM2D_BINS, CHROM2D_BINS)

                luma_ok = gamut_luma_cv[above_black][ok_xyz]
                w_mid = np.clip((luma_ok - 180.0) / 400.0, 0.05, 1.5).astype(np.float32)
                h1 = np.bincount(flat_uv, weights=w_mid, minlength=CHROM2D_BINS * CHROM2D_BINS).astype(np.float32)
                h1 = np.log1p(h1 * (1000.0 / max(float(w_mid.sum()), 1.0)))
                h1 /= max(float(h1.max()), 1e-6)
                cand_chrom2d[c_idx, 1] = h1.reshape(CHROM2D_BINS, CHROM2D_BINS)

                w_pur = np.clip(pur, 0.0, 2.0).astype(np.float32) ** 2
                h2 = np.bincount(flat_uv, weights=w_pur, minlength=CHROM2D_BINS * CHROM2D_BINS).astype(np.float32)
                h2 = np.log1p(h2 * (1000.0 / max(float(w_pur.sum()), 1e-3)))
                h2 /= max(float(h2.max()), 1e-6)
                cand_chrom2d[c_idx, 2] = h2.reshape(CHROM2D_BINS, CHROM2D_BINS)
            else:
                imag_100, imag_104, p50, p90, p98, p995 = 0.0, 0.0, 0.2, 0.4, 0.6, 0.7
                sec_rel = [0.0] * N_HUE_SECTORS
                uv_aspect, uv_sin, uv_cos, uv_neut_dist = 1.0, 0.0, 1.0, 0.0
        else:
            imag_100, imag_104, p50, p90, p98, p995 = 0.0, 0.0, 0.2, 0.4, 0.6, 0.7
            sec_rel = [0.0] * N_HUE_SECTORS
            uv_aspect, uv_sin, uv_cos, uv_neut_dist = 1.0, 0.0, 1.0, 0.0

        # Exposure plausibility on decoded luminance
        xyz_flat = np.maximum(lin_m, 0.0) @ mat_xyz.T
        y_pos = xyz_flat[:, 1][xyz_flat[:, 1] > 1e-5]
        if y_pos.size >= 4:
            log_key = float(np.exp(np.mean(np.log(y_pos))))
            expo_stops = float(np.clip(math.log2(max(log_key, 1e-6) / 0.18), -8.0, 8.0))
        else:
            expo_stops = -6.0

        # --- (4) Black-level, video-levels & highlight plateau checks ---
        black_delta = (floor_p01_cv - black_cv) / 100.0
        black_below_viol = max(0.0, (black_cv - 5.0 - floor_p01_cv) / 50.0)
        true_match_err = abs(floor_p01_cv - black_cv) / 50.0 if has_true_black else 0.25
        vid_levels_err = abs(floor_p01_cv - video_black_cv) / 50.0

        spec = curves.CURVE_SPECS[cid]
        ei_match = 0.0
        if plateau_cv > 0 and spec.clip_cv10_by_ei:
            min_clip_dist = min(abs(plateau_cv - float(cv_ei)) for cv_ei in spec.clip_cv10_by_ei.values())
            ei_match = float(max(0.0, 1.0 - min_clip_dist / 10.0))
        max_doc_cv = max(spec.clip_cv10_by_ei.values()) if spec.clip_cv10_by_ei else 1023.0
        clip_viol = max(0.0, (plateau_cv - max_doc_cv - 6.0) / 50.0) if plateau_cv > 0 else 0.0

        row = (
            edge_feats
            + nlf_feats
            + [neg_1e3, neg_1e2, neg_min, neg_ch_depth_p01, imag_100, imag_104, p50, p90, p98, p995]
            + sec_rel
            + [uv_aspect, uv_sin, uv_cos, uv_neut_dist]
            + [
                black_delta,
                black_below_viol,
                true_match_err,
                vid_levels_err,
                expo_stops / 4.0,
                abs(expo_stops) / 4.0,
                clip_viol,
                ei_match,
                slope_cv / 100.0,
            ]
        )
        raw_rows.append(row)

    mat = np.asarray(raw_rows, dtype=np.float32)  # (14, D_base)

    # --- (5) Cross-candidate relative delta & Z-score features ---
    rel_cols_idx = [
        base_names.index("edge_collinear_med"),
        base_names.index("edge_collinear_toe"),
        base_names.index("edge_toe_to_mid_ratio"),
        base_names.index("edge_signed_bow_abs"),
        base_names.index("nlf_affine_nrmse"),
        base_names.index("nlf_quad_curvature"),
        base_names.index("nlf_decoded_skew_abs"),
        base_names.index("noise_peak_knee_err"),
        base_names.index("gamut_neg_lin_frac_1e3"),
        base_names.index("gamut_neg_ch_depth_p01"),
        base_names.index("gamut_imag_frac_1_00"),
        base_names.index("gamut_purity_p98"),
        base_names.index("uv_aspect_ratio"),
        base_names.index("uv_neutral_dist"),
        base_names.index("black_below_violation"),
        base_names.index("expo_abs_stops"),
    ]
    extra_cols = []
    extra_names = []
    for ci in rel_cols_idx:
        col = mat[:, ci]
        c_min = np.min(col)
        c_mean = np.mean(col)
        c_std = np.std(col) + 1e-5
        extra_cols.append(col - c_min)
        extra_cols.append((col - c_mean) / c_std)
        nm = base_names[ci]
        extra_names.append(f"{nm}__delta_min")
        extra_names.append(f"{nm}__zscore")

    full_mat = np.concatenate([mat, np.column_stack(extra_cols).astype(np.float32)], axis=1)
    full_mat = np.nan_to_num(full_mat, nan=0.0, posinf=10.0, neginf=-10.0)
    cand_chrom2d = np.nan_to_num(cand_chrom2d, nan=0.0, posinf=1.0, neginf=0.0)
    cand_prof1d = np.nan_to_num(cand_prof1d, nan=0.0, posinf=5.0, neginf=-5.0)
    return full_mat, base_names + extra_names, cand_chrom2d, cand_prof1d


def _pad_or_sample_tokens(arr: np.ndarray, target_n: int) -> np.ndarray:
    """Deterministic pad/truncate of `(N, D)` coordinate-free token array to fixed `(target_n, D)`."""
    n, d = arr.shape
    if n == 0:
        return np.zeros((target_n, d), dtype=np.float32)
    if n >= target_n:
        return arr[:target_n].astype(np.float32)
    reps = int(math.ceil(target_n / n))
    tiled = np.tile(arr, (reps, 1))[:target_n]
    return tiled.astype(np.float32)


def _collect_valid_triplets_cuda(
    a_out: Any,
    a: Any,
    m: Any,
    b: Any,
    b_out: Any,
    m1_list: list[np.ndarray],
    mp_list: list[np.ndarray],
    m2_list: list[np.ndarray],
    score_list: list[np.ndarray],
    torch_mod: Any,
) -> None:
    diff = b - a
    dist_sq = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1] + diff[..., 2] * diff[..., 2]
    pre = dist_sq >= (36.0 ** 2)
    if not bool(pre.any().item()):
        return

    pa_out = a_out[pre]
    pa = a[pre]
    pm = m[pre]
    pb = b[pre]
    pb_out = b_out[pre]

    valid = (
        (pa.amin(dim=-1) > 8.0)
        & (pb.amin(dim=-1) > 8.0)
        & (pa.amax(dim=-1) < 1012.0)
        & (pb.amax(dim=-1) < 1012.0)
        & ((pa - pa_out).abs().amax(dim=-1) < 14.0)
        & ((pb - pb_out).abs().amax(dim=-1) < 14.0)
    )
    if not bool(valid.any().item()):
        return

    va = pa[valid].double()
    vm = pm[valid].double()
    vb = pb[valid].double()
    vdiff = vb - va
    vd2 = (vdiff * vdiff).sum(dim=-1)
    t = ((vm - va) * vdiff).sum(dim=-1) / torch_mod.clamp(vd2, min=1e-6)
    proj = va + t[:, None] * vdiff
    ortho_err = torch_mod.linalg.norm(vm - proj, dim=-1) / torch_mod.sqrt(vd2)
    keep = (t >= 0.22) & (t <= 0.78) & (ortho_err <= 0.22)
    if not bool(keep.any().item()):
        return

    va, vm, vb, vd2, ortho_err = va[keep], vm[keep], vb[keep], vd2[keep], ortho_err[keep]
    chroma_span = torch_mod.std(vb - va, dim=-1, correction=0) + 10.0
    snr_score = torch_mod.sqrt(vd2) * chroma_span / (1.0 + 10.0 * ortho_err)
    m1_list.append(va.cpu().numpy())
    mp_list.append(vm.cpu().numpy())
    m2_list.append(vb.cpu().numpy())
    score_list.append(snr_score.cpu().numpy())


def _extract_summaries_cuda(
    frames_in: list[np.ndarray],
    raw_bgr_input: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray],
    np.ndarray,
    tuple[np.ndarray, list[str]],
]:
    """GPU-accelerated exact zero-semantic summary extraction on CUDA."""
    import torch

    bins = HIST3D_BINS
    span = 3
    patch_size = 8
    scale = bins / 1024.0

    with torch.no_grad(), _GPU_EXTRACT_LOCK:
        dev = torch.device("cuda")
        f_tensors = []
        for f in frames_in:
            if raw_bgr_input:
                if f.dtype == np.uint8:
                    t_bgr = torch.from_numpy(f).to(dev, non_blocking=True)
                    ft = t_bgr[..., [2, 1, 0]].float() * (1023.0 / 255.0)
                elif f.dtype == np.uint16:
                    t_bgr = torch.from_numpy(f.astype(np.int32)).to(dev, non_blocking=True)
                    ft = t_bgr[..., [2, 1, 0]].float() * (1023.0 / 65535.0)
                else:
                    t_bgr = torch.from_numpy(np.ascontiguousarray(f, dtype=np.float32)).to(dev, non_blocking=True)
                    ft = t_bgr[..., [2, 1, 0]]
            else:
                ft = torch.from_numpy(np.ascontiguousarray(f, dtype=np.float32)).to(dev, non_blocking=True)
            f_tensors.append(ft)

        # 1. 3D RGB joint histogram
        counts_t = torch.zeros((bins * bins * bins,), dtype=torch.int64, device=dev)
        total_px = 0
        for ft in f_tensors:
            idx = torch.clamp((ft * scale).to(torch.int64), 0, bins - 1)
            flat_idx = (idx[..., 0] * (bins * bins) + idx[..., 1] * bins + idx[..., 2]).reshape(-1)
            counts_t += torch.bincount(flat_idx, minlength=bins * bins * bins)
            total_px += int(flat_idx.numel())
        norm_counts = counts_t.float().cpu().numpy() * (1_000_000.0 / max(total_px, 1))
        hist3d = np.log1p(norm_counts).reshape(bins, bins, bins)

        # 2. Symmetric coordinate-free edge triplets
        m1_list: list[np.ndarray] = []
        mp_list: list[np.ndarray] = []
        m2_list: list[np.ndarray] = []
        score_list: list[np.ndarray] = []
        s = span
        for ft in f_tensors:
            h, w = ft.shape[:2]
            if h < 2 * s + 4 or w < 2 * s + 4:
                continue
            if w >= 2 * s + 3:
                _collect_valid_triplets_cuda(
                    ft[:, 0 : w - 2 * s - 2],
                    ft[:, 1 : w - 2 * s - 1],
                    ft[:, 1 + s : w - s - 1],
                    ft[:, 1 + 2 * s : w - 1],
                    ft[:, 2 + 2 * s : w],
                    m1_list,
                    mp_list,
                    m2_list,
                    score_list,
                    torch,
                )
            if h >= 2 * s + 3:
                _collect_valid_triplets_cuda(
                    ft[0 : h - 2 * s - 2, :],
                    ft[1 : h - 2 * s - 1, :],
                    ft[1 + s : h - s - 1, :],
                    ft[1 + 2 * s : h - 1, :],
                    ft[2 + 2 * s : h, :],
                    m1_list,
                    mp_list,
                    m2_list,
                    score_list,
                    torch,
                )

        if not m1_list:
            edge_triplets = np.zeros((0, 3, 3), dtype=np.float64)
        else:
            m1_all = np.concatenate(m1_list, axis=0)
            mp_all = np.concatenate(mp_list, axis=0)
            m2_all = np.concatenate(m2_list, axis=0)
            scores = np.concatenate(score_list, axis=0)
            l1 = m1_all @ LUMA_WEIGHTS
            l2 = m2_all @ LUMA_WEIGHTS
            swap = (l1 > l2) | ((l1 == l2) & (m1_all[:, 0] > m2_all[:, 0]))
            m1_can = np.where(swap[:, None], m2_all, m1_all)
            m2_can = np.where(swap[:, None], m1_all, m2_all)
            if len(scores) > MAX_EDGE_TRIPLETS:
                order = np.lexsort((mp_all[:, 2], mp_all[:, 1], mp_all[:, 0], m1_can[:, 0], -np.round(scores, 8)))[:MAX_EDGE_TRIPLETS]
                m1_can, mp_all, m2_can = m1_can[order], mp_all[order], m2_can[order]
            else:
                order = np.lexsort((mp_all[:, 2], mp_all[:, 1], mp_all[:, 0], m1_can[:, 0]))
                m1_can, mp_all, m2_can = m1_can[order], mp_all[order], m2_can[order]
            edge_triplets = np.stack([m1_can, mp_all, m2_can], axis=1).astype(np.float64)

        # 3. Detrended flat micro-patches & 4. Gamut block samples
        means_all: list[np.ndarray] = []
        stds_all: list[np.ndarray] = []
        skews_all: list[np.ndarray] = []
        gamut_blocks_all: list[np.ndarray] = []
        p = patch_size
        for ft in f_tensors:
            h, w = ft.shape[:2]
            nh, nw = h // p, w // p
            if nh >= 1 and nw >= 1:
                gb = ft[: nh * 8, : nw * 8].reshape(nh, 8, nw, 8, 3).mean(dim=(1, 3)).reshape(-1, 3)
                gamut_blocks_all.append(gb.double().cpu().numpy())
            else:
                gamut_blocks_all.append(ft.reshape(-1, 3).double().cpu().numpy())

            if nh < 2 or nw < 2:
                continue
            blocks = ft[: nh * p, : nw * p].reshape(nh, p, nw, p, 3).permute(0, 2, 1, 3, 4).reshape(-1, p, p, 3).double()
            b_mean = blocks.mean(dim=(1, 2))
            haar = 0.5 * (blocks[:, 0::2, 0::2, :] - blocks[:, 0::2, 1::2, :] - blocks[:, 1::2, 0::2, :] + blocks[:, 1::2, 1::2, :])
            b_haar_std = torch.sqrt(torch.mean(haar * haar, dim=(1, 2)) + 1e-8)
            centered = blocks - b_mean[:, None, None, :]
            c_std = torch.sqrt(torch.mean(centered * centered, dim=(1, 2))) + 1e-4
            not_edge = c_std.mean(dim=-1) <= (2.8 * b_haar_std.mean(dim=-1) + 6.0)
            valid = not_edge & (b_mean.amin(dim=-1) > 1.0) & (b_mean.amax(dim=-1) < 1020.0)
            if bool(valid.any().item()):
                z_val = centered[valid] / c_std[valid, None, None, :]
                b_skew_v = torch.clamp(torch.mean(z_val * z_val * z_val, dim=(1, 2)), -5.0, 5.0)
                means_all.append(b_mean[valid].cpu().numpy())
                stds_all.append(b_haar_std[valid].cpu().numpy())
                skews_all.append(b_skew_v.cpu().numpy())

        if not means_all:
            z0 = np.zeros((1, 3), dtype=np.float64)
            flat_tuple = (z0, z0 + 1.0, z0)
        else:
            flat_tuple = _select_canonical_flat_patches(
                np.concatenate(means_all, axis=0),
                np.concatenate(stds_all, axis=0),
                np.concatenate(skews_all, axis=0),
                MAX_FLAT_PATCHES,
            )

        gamut_pts = _select_gamut_from_blocks(np.concatenate(gamut_blocks_all, axis=0), 4096)

        # 5. Global curve-agnostic features
        all_rgb_t = torch.cat([ft.reshape(-1, 3) for ft in f_tensors], dim=0)
        n_total_px = int(all_rgb_t.shape[0])
        w_luma_t = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32, device=dev)
        luma_t = all_rgb_t @ w_luma_t
        min_ch_t = all_rgb_t.amin(dim=-1)
        max_ch_t = all_rgb_t.amax(dim=-1)
        chroma_t = max_ch_t - min_ch_t

        # Subsample only for quantile calls if tensor > 12M pixels (PyTorch quantile 16.7M cap)
        q_step = max(1, (n_total_px // 12_000_000) + 1)
        rgb_q = all_rgb_t[::q_step] if q_step > 1 else all_rgb_t
        luma_q = luma_t[::q_step] if q_step > 1 else luma_t
        min_q = min_ch_t[::q_step] if q_step > 1 else min_ch_t
        max_q = max_ch_t[::q_step] if q_step > 1 else max_ch_t
        chr_q = chroma_t[::q_step] if q_step > 1 else chroma_t

        pct_levels = [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 99.9]
        q11 = torch.tensor([p / 100.0 for p in pct_levels], dtype=torch.float32, device=dev)
        q7_levels = [0.1, 1.0, 10.0, 50.0, 90.0, 99.0, 99.9]
        q7 = torch.tensor([p / 100.0 for p in q7_levels], dtype=torch.float32, device=dev)
        q_y7 = torch.tensor([0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99], dtype=torch.float32, device=dev)

        feats: list[float] = []
        names: list[str] = []
        for ch_idx, ch_name in enumerate(("R", "G", "B")):
            ps = torch.quantile(rgb_q[:, ch_idx], q11).cpu().numpy()
            for p_lvl, v in zip(pct_levels, ps):
                feats.append(float(v) / 1023.0)
                names.append(f"glob_{ch_name}_p{str(p_lvl).replace('.', '_')}")

        for arr_t, nm in ((luma_q, "Y"), (min_q, "minRGB"), (max_q, "maxRGB"), (chr_q, "chroma")):
            ps = torch.quantile(arr_t, q7).cpu().numpy()
            for p_lvl, v in zip(q7_levels, ps):
                feats.append(float(v) / 1023.0)
                names.append(f"glob_{nm}_p{str(p_lvl).replace('.', '_')}")

        y_p1, y_p5, y_p10, y_p50, y_p90, y_p95, y_p99 = [
            float(x) for x in torch.quantile(luma_q, q_y7).cpu().numpy()
        ]
        chr_p95 = float(torch.quantile(chr_q, torch.tensor(0.95, device=dev)).item())
        feats.extend(
            [
                float(y_p90 - y_p10) / 1023.0,
                float(y_p95 - y_p5) / 1023.0,
                float(y_p99 - y_p1) / 1023.0,
                float(torch.std(luma_t, correction=0).item()) / 1023.0,
                float(torch.mean(chroma_t).item()) / 1023.0,
                float(chr_p95 / max(float(y_p90 - y_p10), 10.0)),
                float((min_ch_t < 85.0).float().mean().item()),
                float((min_ch_t < 60.0).float().mean().item()),
                float((min_ch_t < 120.0).float().mean().item()),
                float((min_ch_t < 148.0).float().mean().item()),
                float((max_ch_t > 945.0).float().mean().item()),
                float((max_ch_t > 1005.0).float().mean().item()),
            ]
        )
        names.extend(
            [
                "glob_contrast_p90_p10",
                "glob_contrast_p95_p5",
                "glob_contrast_p99_p1",
                "glob_luma_std",
                "glob_chroma_mean",
                "glob_chroma_to_contrast",
                "glob_frac_below_85cv",
                "glob_frac_below_60cv",
                "glob_frac_below_120cv",
                "glob_frac_below_148cv",
                "glob_frac_above_945cv",
                "glob_frac_above_1005cv",
            ]
        )

        # Histograms for plateau & 8-bit smoothness
        def _hist1024_gpu(t1d: Any) -> np.ndarray:
            b10 = torch.clamp(torch.round(t1d).to(torch.int64), 0, 1023)
            return torch.bincount(b10, minlength=1024).double().cpu().numpy()

        h_max = _hist1024_gpu(max_ch_t)
        h_r = _hist1024_gpu(all_rgb_t[:, 0])
        h_g = _hist1024_gpu(all_rgb_t[:, 1])
        h_b = _hist1024_gpu(all_rgb_t[:, 2])
        u8_luma_t = torch.clamp(torch.round(luma_t * (255.0 / 1023.0)).to(torch.int64), 0, 255)
        h256 = torch.bincount(u8_luma_t, minlength=256).double().cpu().numpy()

        del f_tensors, all_rgb_t, luma_t, min_ch_t, max_ch_t, chroma_t

    flat_means, flat_stds, _ = flat_tuple
    flat_min = np.min(flat_means, axis=-1)
    floor_p01 = float(np.percentile(flat_min, 0.5))
    floor_p05 = float(np.percentile(flat_min, 5.0))
    floor_spread = floor_p05 - floor_p01
    noise_floor = float(np.median(flat_stds[flat_min <= np.percentile(flat_min, 10.0)]))
    plat_max, clip_frac = _detect_plateau_from_hist1024(h_max, n_total_px)
    plat_r, _ = _detect_plateau_from_hist1024(h_r, n_total_px)
    plat_g, _ = _detect_plateau_from_hist1024(h_g, n_total_px)
    plat_b, _ = _detect_plateau_from_hist1024(h_b, n_total_px)

    feats.extend(
        [
            floor_p01 / 1023.0,
            floor_p05 / 1023.0,
            floor_spread / 1023.0,
            noise_floor / 1023.0,
            float(floor_spread <= 6.0 and floor_p01 <= 165.0),
            (plat_max / 1023.0) if plat_max > 0 else -0.1,
            clip_frac,
            float(plat_r > 0 and plat_g > 0 and abs(plat_r - plat_g) > 8.0),
            (max(plat_r, plat_g, plat_b) - min(x for x in (plat_r, plat_g, plat_b) if x > 0)) / 1023.0
            if sum(x > 0 for x in (plat_r, plat_g, plat_b)) >= 2
            else 0.0,
        ]
    )
    names.extend(
        [
            "glob_flat_floor_p01",
            "glob_flat_floor_p05",
            "glob_flat_floor_spread",
            "glob_noise_at_floor",
            "glob_has_true_black_cluster",
            "glob_plateau_cv",
            "glob_clipped_frac",
            "glob_staggered_channel_clip",
            "glob_channel_plateau_spread",
        ]
    )

    h256 /= max(h256.sum(), 1.0)
    active = h256[16:240]
    comb_roughness = float(np.mean(np.abs(np.diff(active, n=2))) / (np.mean(active) + 1e-6))
    zero_bin_frac = float(np.mean(active == 0.0))
    feats.extend([comb_roughness, zero_bin_frac, float(len(frames_in)) / 3.0])
    names.extend(["glob_hist256_roughness", "glob_hist256_zero_frac", "glob_n_frames_norm"])

    return hist3d, edge_triplets, flat_tuple, gamut_pts, (np.asarray(feats, dtype=np.float32), names)


def _should_use_cuda_extractor() -> bool:
    if os.environ.get("CAMERALOG_DISABLE_GPU_FEATURES") == "1":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _finish_representation_from_summaries(
    hist3d: np.ndarray,
    edge_triplets: np.ndarray,
    flat_means: np.ndarray,
    flat_stds: np.ndarray,
    flat_skews: np.ndarray,
    gamut_pts: np.ndarray,
    glob_feats: np.ndarray,
    glob_names: list[str],
) -> ClipRepresentation:
    floor_p01 = float(glob_feats[glob_names.index("glob_flat_floor_p01")] * 1023.0)
    has_true_black = bool(glob_feats[glob_names.index("glob_has_true_black_cluster")] > 0.5)
    plat_norm = float(glob_feats[glob_names.index("glob_plateau_cv")])
    plateau_cv = plat_norm * 1023.0 if plat_norm > 0 else -1.0

    cand_mat, cand_names, cand_chrom2d, cand_prof1d = compute_candidate_physics_matrix(
        edge_triplets_cv10=edge_triplets,
        flat_means_cv10=flat_means,
        flat_stds_cv10=flat_stds,
        flat_skews=flat_skews,
        gamut_pts_cv10=gamut_pts,
        floor_p01_cv=floor_p01,
        has_true_black=has_true_black,
        plateau_cv=plateau_cv,
    )

    flat_tok_raw = np.concatenate(
        [flat_means / 1023.0, flat_stds / 64.0, np.clip(flat_skews / 3.0, -1.0, 1.0)],
        axis=-1,
    )
    flat_tokens = _pad_or_sample_tokens(flat_tok_raw, MAX_FLAT_PATCHES)

    if edge_triplets.shape[0] > 0:
        edge_tok_raw = (edge_triplets / 1023.0).reshape(-1, 9)
    else:
        edge_tok_raw = np.zeros((0, 9), dtype=np.float32)
    edge_tokens = _pad_or_sample_tokens(edge_tok_raw, MAX_EDGE_TRIPLETS)

    return ClipRepresentation(
        global_features=glob_feats,
        global_feature_names=glob_names,
        candidate_features=cand_mat,
        candidate_feature_names=cand_names,
        hist3d_log=hist3d,
        flat_patch_tokens=flat_tokens,
        edge_triplet_tokens=edge_tokens,
        cand_chrom2d=cand_chrom2d,
        cand_prof1d=cand_prof1d,
    )


def extract_clip_representation(frame_paths: list[str | Path]) -> ClipRepresentation:
    """Main entry point: read 1 or 3 WebP/PNG frames and compute complete zero-semantic ClipRepresentation."""
    if _should_use_cuda_extractor():
        raw_bgr = _load_raw_bgr_frames(frame_paths)
        hist3d, edge_triplets, (flat_means, flat_stds, flat_skews), gamut_pts, (glob_feats, glob_names) = (
            _extract_summaries_cuda(raw_bgr, raw_bgr_input=True)
        )
        return _finish_representation_from_summaries(
            hist3d, edge_triplets, flat_means, flat_stds, flat_skews, gamut_pts, glob_feats, glob_names
        )
    frames_cv10 = load_frames_rgb_cv10(frame_paths)
    return extract_clip_representation_from_arrays(frames_cv10, use_gpu=False)


def extract_clip_representation_from_arrays(
    frames_cv10: list[np.ndarray],
    use_gpu: Optional[bool] = None,
) -> ClipRepresentation:
    """Compute ClipRepresentation directly from in-memory float32 RGB arrays on [0, 1023] scale."""
    run_gpu = _should_use_cuda_extractor() if use_gpu is None else bool(use_gpu)
    if run_gpu:
        hist3d, edge_triplets, (flat_means, flat_stds, flat_skews), gamut_pts, (glob_feats, glob_names) = (
            _extract_summaries_cuda(frames_cv10, raw_bgr_input=False)
        )
    else:
        hist3d = compute_3d_rgb_histogram(frames_cv10, bins=HIST3D_BINS)
        edge_triplets = extract_symmetric_edge_triplets(frames_cv10, span=3, max_triplets=MAX_EDGE_TRIPLETS)
        flat_means, flat_stds, flat_skews = extract_detrended_micro_patches(
            frames_cv10, patch_size=8, max_patches=MAX_FLAT_PATCHES
        )
        gamut_pts = extract_color_gamut_samples(frames_cv10, max_samples=4096)
        glob_feats, glob_names = compute_global_curve_agnostic_features(frames_cv10, flat_means, flat_stds)
    return _finish_representation_from_summaries(
        hist3d, edge_triplets, flat_means, flat_stds, flat_skews, gamut_pts, glob_feats, glob_names
    )


def flatten_for_multiclass_gbdt(rep: ClipRepresentation) -> tuple[np.ndarray, list[str]]:
    """Flatten global + all 14 candidate physics vectors into a single 1D feature vector for GBDT."""
    parts = [rep.global_features, rep.candidate_features.ravel()]
    names = list(rep.global_feature_names) + [
        f"{cid}__{fn}" for cid in CANDIDATE_CURVE_IDS for fn in rep.candidate_feature_names
    ]
    return np.concatenate(parts, axis=0).astype(np.float32), names
