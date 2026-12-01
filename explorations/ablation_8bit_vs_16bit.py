#!/usr/bin/env python3
"""Strictly Paired 8-bit Lossless WebP vs 16-bit PNG Bit-Depth Ablation Study.

Answers the exact scientific question:
  "On our own physical ISP + 10-bit ProRes synthetic dataset, how much higher accuracy
   can native 16-bit PNG data achieve compared to 8-bit lossless WebP (`img16 >> 8`)?"

Experimental Protocol (Zero Scene Overlap, 100% Paired Same-Seed Scenes):
  - All 210 scene-linear CIE XYZ source clips are split strictly by `scene_group` into
    disjoint `train` (67%), `val` (14%), and `test` (19%) splits.
  - Every `(source_clip, target_class)` sample is rendered ONCE with identical random seed,
    exposure, lens glare, metameric sensor matrix, shot/read noise, and Bayer ISP, yielding
    three strictly paired bit-depth representations:
      1. `8bit_webp`:        10-bit ProRes 4:2:2 -> `(img16 >> 8)` 8-bit WebP (official CameraLogBench input)
      2. `16bit_png_prores`: 10-bit ProRes 4:2:2 -> 16-bit PNG (`uint16`, exact camera ProRes master before `>> 8`)
      3. `16bit_png_pure`:   Pure uncompressed 16-bit ISP PNG (`uint16`, upper bound without 4:2:2 codec loss)
  - Also evaluates `8bit_webp_nopool` (nearest-neighbor point sampling without `4x4` sub-bit box pooling)
    on `InverseDisplayNaturalnessNet` to quantify the gain from `4x4` sub-bit pooling.
  - Trains identical `PhysicsGBDTSolver`, `InverseDisplayNaturalnessNet`, and `Ensemble` from scratch
    on each representation's `train` split, calibrates on `val`, and blind-tests on `test`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from cameralogbench.frames import WEBP_LOSSLESS

from cameralog_solver import ALL_TRAIN_CLASSES, CANDIDATE_CURVE_IDS, DATA_ROOT_DEFAULT
from cameralog_solver.data.fetch_linear_clips import load_standardized_xyz_exr
from cameralog_solver.data.isp_prores_synth import synthesize_clip_from_xyz
from cameralog_solver.features.physics_extractor import extract_clip_representation_from_arrays
from cameralog_solver.models.gbdt_ranker import PhysicsGBDTSolver
from cameralog_solver.models.inverse_display_net import (
    N_LOCAL_PATCHES,
    N_TOTAL_PATCHES,
    PATCH_SIZE,
    InverseDisplaySolverBundle,
    _canonicalize_patch_d4,
    extract_inv_display_patches_from_arrays,
    train_inverse_display_solver,
)
from cameralog_solver.resources import managed_job, parse_monitor_gpu_ids, release_gpu_memory

CLASS_TO_IDX = {c: i for i, c in enumerate(ALL_TRAIN_CLASSES)}
N_CURVES = len(CANDIDATE_CURVE_IDS)

# Physical curve groups for fine-grained bit-depth gain attribution
LINEAR_TOE_CURVES = {"arri_logc3", "arri_logc4", "dji_dlog", "sony_slog3", "canon_clog3", "red_log3g10"}
TWIN_GAMUT_CURVES = {"apple_log", "apple_log2", "fuji_flog2", "fuji_flog2c"}


def _bgr_to_cv10(frames_bgr: list[np.ndarray]) -> list[np.ndarray]:
    out = []
    for img in frames_bgr:
        rgb = img[..., ::-1]
        if rgb.dtype == np.uint8:
            out.append(np.ascontiguousarray(rgb.astype(np.float32) * np.float32(1023.0 / 255.0)))
        elif rgb.dtype == np.uint16:
            out.append(np.ascontiguousarray(rgb.astype(np.float32) * np.float32(1023.0 / 65535.0)))
        else:
            out.append(np.ascontiguousarray(rgb.astype(np.float32)))
    return out


def _extract_nopool_patches_from_arrays(frames_cv10: list[np.ndarray]) -> np.ndarray:
    """Ablation control: nearest-neighbor subsampling instead of `4x4` sub-bit area pooling."""
    nn_frames = []
    for f in frames_cv10:
        h, w = f.shape[:2]
        factor = max(2, int(round(max(h, w) / 480.0)))
        nh, nw = max(PATCH_SIZE, h // factor), max(PATCH_SIZE, w // factor)
        # Subsample single top-left pixel of each block -> preserves raw 8-bit staircase quantization!
        nn_f = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_NEAREST)
        nn_frames.append(nn_f)
    # Pass <=192 check bypass by running the exact same patch selection on unpooled-step frames
    cand_tiles = []
    mosaic_samples = []
    for pf in nn_frames:
        h, w = pf.shape[:2]
        grid_48 = cv2.resize(pf, (48, 48), interpolation=cv2.INTER_NEAREST)
        mosaic_samples.append(grid_48.reshape(-1, 3))
        stride = PATCH_SIZE if min(h, w) >= PATCH_SIZE * 3 else max(24, PATCH_SIZE // 2)
        ys = sorted(set(np.round(np.linspace(0, max(0, h - PATCH_SIZE), max(2, int(round((h - PATCH_SIZE) / stride)) + 1))).astype(int).tolist()))
        xs = sorted(set(np.round(np.linspace(0, max(0, w - PATCH_SIZE), max(2, int(round((w - PATCH_SIZE) / stride)) + 1))).astype(int).tolist()))
        for y0 in ys:
            for x0 in xs:
                tile = pf[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
                luma = 0.2126 * tile[..., 0] + 0.7152 * tile[..., 1] + 0.0722 * tile[..., 2]
                mean_y = float(np.mean(luma))
                chroma = np.max(tile, axis=-1) - np.min(tile, axis=-1)
                sat_s = float(np.percentile(chroma, 90))
                edge_s = float(np.abs(np.diff(luma, axis=1)).mean() + np.abs(np.diff(luma, axis=0)).mean())
                std_y = float(np.std(luma))
                dark_s = (1023.0 - mean_y) * (1.0 if std_y > 0.4 else 0.2)
                mid_s = std_y + 0.5 * sat_s - 0.5 * abs(mean_y - 420.0)
                cand_tiles.append((dark_s, sat_s, edge_s, mid_s, tile))

    picked_ids: set[int] = set()
    picked_patches: list[np.ndarray] = []
    for axis_idx in range(4):
        ranked = sorted(range(len(cand_tiles)), key=lambda idx: (-cand_tiles[idx][axis_idx], -cand_tiles[idx][2]))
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

    all_px = np.concatenate(mosaic_samples, axis=0).astype(np.float64)
    luma_px = 0.2126 * all_px[:, 0] + 0.7152 * all_px[:, 1] + 0.0722 * all_px[:, 2]
    chroma_px = np.max(all_px, axis=-1) - np.min(all_px, axis=-1)
    sort_key = luma_px + 1e-4 * chroma_px + 1e-7 * all_px[:, 0] + 1e-9 * all_px[:, 1] + 1e-11 * all_px[:, 2]
    order = np.argsort(sort_key, kind="mergesort")
    sel = order[np.linspace(0, len(order) - 1, PATCH_SIZE * PATCH_SIZE, dtype=int)]
    picked_patches.append(all_px[sel].reshape(PATCH_SIZE, PATCH_SIZE, 3).astype(np.float32))
    arr = np.stack(picked_patches[:N_TOTAL_PATCHES], axis=0)
    return np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)), dtype=np.float32)


def build_paired_ablation_caches(
    manifest_path: Path,
    ablation_dir: Path,
    curves_per_source: int = 8,
    workers: int = 10,
) -> dict[str, dict[str, Path]]:
    """Build strictly paired feature & patch caches for 8-bit WebP, 16-bit ProRes PNG, and 16-bit Pure PNG."""
    variants = ["8bit_webp", "8bit_webp_nopool", "16bit_png_prores", "16bit_png_pure"]
    splits = ["train", "val", "test"]
    cache_paths: dict[str, dict[str, Path]] = {
        v: {s: ablation_dir / f"paired_{v}_{s}.pt" for s in splits} for v in variants
    }
    if all(cache_paths[v][s].is_file() for v in variants for s in splits):
        print(f"[ablation] Reusing complete paired caches in {ablation_dir}", flush=True)
        return cache_paths

    rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scene_groups = sorted({r.get("scene_group", r["clip_id"]) for r in rows})
    ranked_groups = sorted(
        scene_groups,
        key=lambda g: hashlib.sha1(f"ablation_split_v1::{g}".encode("utf-8")).hexdigest(),
    )
    n_tot = len(ranked_groups)
    n_test = max(1, round(n_tot * 0.19))
    n_val = max(1, round(n_tot * 0.14))
    test_groups = set(ranked_groups[:n_test])
    val_groups = set(ranked_groups[n_test : n_test + n_val])

    # Verify lossless disk round-trip identity on real 16-bit PNG & 8-bit WebP files
    sample_img_dir = ablation_dir / "sample_paired_files"
    sample_img_dir.mkdir(parents=True, exist_ok=True)
    verified_disk_io = False

    def _process_source(row_idx_and_row: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        row_idx, src_row = row_idx_and_row
        sg = src_row.get("scene_group", src_row["clip_id"])
        split = "test" if sg in test_groups else ("val" if sg in val_groups else "train")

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

        chosen_classes = [
            CANDIDATE_CURVE_IDS[(row_idx * curves_per_source + j) % N_CURVES]
            for j in range(curves_per_source)
        ] + ["not_log"]

        out_items = []
        for cls_name in chosen_classes:
            sample_id = f"{src_row['clip_id']}__{cls_name}"
            seed = int(hashlib.sha1(f"abl_pair::{sample_id}".encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)

            bgr8, bgr16_pr, bgr16_pure, meta = synthesize_clip_from_xyz(
                xyz_frames,
                target_class=cls_name,
                rng=rng,
                use_prores_codec=True,
                use_bayer_isp=True,
                return_pure_u16_bgr=True,
            )

            # Save & verify exact byte-identical round-trip for sample clip #0
            if row_idx == 0 and cls_name == chosen_classes[0]:
                p_webp = sample_img_dir / f"{sample_id}_p50_8bit.webp"
                p_png16 = sample_img_dir / f"{sample_id}_p50_16bit_prores.png"
                p_pure16 = sample_img_dir / f"{sample_id}_p50_16bit_pure.png"
                cv2.imwrite(str(p_webp), bgr8[1], WEBP_LOSSLESS)
                cv2.imwrite(str(p_png16), bgr16_pr[1])
                cv2.imwrite(str(p_pure16), bgr16_pure[1])
                r_w = cv2.imread(str(p_webp), cv2.IMREAD_UNCHANGED)
                r_p = cv2.imread(str(p_png16), cv2.IMREAD_UNCHANGED)
                assert r_w is not None and r_w.dtype == np.uint8 and np.array_equal(r_w, bgr8[1])
                assert r_p is not None and r_p.dtype == np.uint16 and np.array_equal(r_p, bgr16_pr[1])

            cv10_8 = _bgr_to_cv10(bgr8)
            cv10_16pr = _bgr_to_cv10(bgr16_pr)
            cv10_16pu = _bgr_to_cv10(bgr16_pure)

            rep_8 = extract_clip_representation_from_arrays(cv10_8, use_gpu=True)
            rep_16pr = extract_clip_representation_from_arrays(cv10_16pr, use_gpu=True)
            rep_16pu = extract_clip_representation_from_arrays(cv10_16pu, use_gpu=True)

            pat_8_pool = extract_inv_display_patches_from_arrays(cv10_8).astype(np.float16)
            pat_8_nopool = _extract_nopool_patches_from_arrays(cv10_8).astype(np.float16)
            pat_16pr = extract_inv_display_patches_from_arrays(cv10_16pr).astype(np.float16)
            pat_16pu = extract_inv_display_patches_from_arrays(cv10_16pu).astype(np.float16)

            out_items.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "label": CLASS_TO_IDX[cls_name],
                    "8bit_webp": (rep_8.global_features, rep_8.candidate_features, pat_8_pool),
                    "8bit_webp_nopool": (rep_8.global_features, rep_8.candidate_features, pat_8_nopool),
                    "16bit_png_prores": (rep_16pr.global_features, rep_16pr.candidate_features, pat_16pr),
                    "16bit_png_pure": (rep_16pu.global_features, rep_16pu.candidate_features, pat_16pu),
                }
            )
        return {"row_idx": row_idx, "items": out_items}

    t0 = time.time()
    buckets: dict[str, dict[str, list[Any]]] = {
        v: {s: [] for s in splits} for v in variants
    }
    print(
        f"[ablation] Synthesizing & extracting {len(rows) * (curves_per_source + 1)} paired clips "
        f"(8-bit WebP + 16-bit ProRes PNG + 16-bit Pure PNG) on GPU...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 10))) as ex:
        futs = [ex.submit(_process_source, (i, r)) for i, r in enumerate(rows)]
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res["row_idx"] == 0:
                verified_disk_io = True
            for it in res["items"]:
                sp = it["split"]
                lbl = it["label"]
                sid = it["sample_id"]
                for v in variants:
                    gf, cf, pt = it[v]
                    buckets[v][sp].append((sid, lbl, gf, cf, pt))
            if done % 30 == 0 or done == len(rows):
                print(
                    f"[ablation] Processed {done}/{len(rows)} source scenes ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    assert verified_disk_io, "Sample 16-bit PNG / 8-bit WebP lossless round-trip check did not run!"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    for v in variants:
        for sp in splits:
            # Sort deterministically by sample_id so all variants have 100% identical row order!
            arr_list = sorted(buckets[v][sp], key=lambda x: x[0])
            sids = [x[0] for x in arr_list]
            labels = torch.tensor([x[1] for x in arr_list], dtype=torch.int64)
            glob_f = torch.from_numpy(np.stack([x[2] for x in arr_list], axis=0).astype(np.float32))
            cand_f = torch.from_numpy(np.stack([x[3] for x in arr_list], axis=0).astype(np.float32))
            patches = torch.from_numpy(np.stack([x[4] for x in arr_list], axis=0))  # float16
            torch.save(
                {
                    "sample_ids": sids,
                    "labels": labels,
                    "global_features": glob_f,
                    "candidate_features": cand_f,
                    "patches_cv10": patches,
                },
                cache_paths[v][sp],
            )
    print(f"[ablation] Saved all uncompressed paired `.pt` caches -> {ablation_dir}", flush=True)
    return cache_paths


def _eval_predictions(
    nl_prob: np.ndarray,
    rk_scores: np.ndarray,
    ind_scores: np.ndarray,
    y_true: np.ndarray,
    nl_thresh: float,
    abs_thresh: float,
) -> dict[str, Any]:
    """Compute comprehensive metrics on the blind test split."""
    n = len(y_true)
    is_nl = y_true == N_CURVES
    log_m = (y_true >= 0) & (y_true < N_CURVES)

    # 15-way decision (matching benchmark `curve` task with `not_log` + 14 curves + `undetermined`)
    best_cand = np.argmax(rk_scores, axis=1)
    best_rk_s = np.max(rk_scores, axis=1)
    max_ind = np.max(ind_scores, axis=1)

    pred_15 = best_cand.copy()
    choose_nl = (nl_prob >= nl_thresh) & (nl_prob >= best_rk_s)
    choose_abs = (~choose_nl) & (max_ind < abs_thresh)
    pred_15[choose_nl] = N_CURVES
    pred_15[choose_abs] = -1  # undetermined

    all15_acc = float(np.mean(pred_15 == y_true))

    # Pure 14-way Log ranking metrics (paper leaderboard pure-Log protocol + Top-2)
    y_log = y_true[log_m]
    rk_log = rk_scores[log_m]
    top1_log_pred = np.argmax(rk_log, axis=1)
    top2_log_preds = np.argsort(-rk_log, axis=1)[:, :2]
    pure_log_top1 = float(np.mean(top1_log_pred == y_log))
    pure_log_top2 = float(np.mean((top2_log_preds[:, 0] == y_log) | (top2_log_preds[:, 1] == y_log)))

    # Pure-Log with Not-Log & Abstain gate active (official `curve` task on Log items)
    gated_log_top1 = float(np.mean(pred_15[log_m] == y_log))

    # Not-Log F1
    pr_nl = pred_15 == N_CURVES
    tp_nl = float(np.sum(pr_nl & is_nl))
    nl_f1 = (2.0 * tp_nl) / max(2.0 * tp_nl + float(np.sum(pr_nl & (~is_nl))) + float(np.sum((~pr_nl) & is_nl)), 1e-6)

    # Group breakdowns on Pure Log
    toe_m = np.array([CANDIDATE_CURVE_IDS[c] in LINEAR_TOE_CURVES for c in y_log], dtype=bool)
    twin_m = np.array([CANDIDATE_CURVE_IDS[c] in TWIN_GAMUT_CURVES for c in y_log], dtype=bool)
    other_m = ~(toe_m | twin_m)

    per_curve = {}
    for k, cid in enumerate(CANDIDATE_CURVE_IDS):
        cm = y_log == k
        if np.any(cm):
            per_curve[cid] = round(float(np.mean(top1_log_pred[cm] == k)), 4)

    return {
        "n_test": int(n),
        "n_test_log": int(np.sum(log_m)),
        "all15_top1": round(all15_acc, 4),
        "gated_log_top1": round(gated_log_top1, 4),
        "pure_log_top1": round(pure_log_top1, 4),
        "pure_log_top2": round(pure_log_top2, 4),
        "not_log_f1": round(nl_f1, 4),
        "group_linear_toe_top1": round(float(np.mean(top1_log_pred[toe_m] == y_log[toe_m])), 4) if np.any(toe_m) else 0.0,
        "group_twin_gamut_top1": round(float(np.mean(top1_log_pred[twin_m] == y_log[twin_m])), 4) if np.any(twin_m) else 0.0,
        "group_other_top1": round(float(np.mean(top1_log_pred[other_m] == y_log[other_m])), 4) if np.any(other_m) else 0.0,
        "per_curve_top1": per_curve,
    }


def run_ablation_suite(cache_paths: dict[str, dict[str, Path]], out_dir: Path, threads: int = 12) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    # Verify strict pairing across variants
    ref_ids = torch.load(cache_paths["8bit_webp"]["test"], map_location="cpu", weights_only=False)["sample_ids"]
    for v in ("16bit_png_prores", "16bit_png_pure"):
        v_ids = torch.load(cache_paths[v]["test"], map_location="cpu", weights_only=False)["sample_ids"]
        assert ref_ids == v_ids, f"Test sample IDs mismatch for {v}!"

    # 1. Special sub-ablation: 8-bit WebP WITHOUT 4x4 sub-bit pooling vs WITH 4x4 sub-bit pooling (InvDisplayNet)
    print("\n[ablation] === Sub-Ablation: 8-bit WebP Raw Point Sampling vs 4x4 Sub-bit Box Pooling ===", flush=True)
    ckpt_nopool = out_dir / "inv_8bit_nopool.pt"
    train_inverse_display_solver(
        train_npz=cache_paths["8bit_webp_nopool"]["train"],
        val_npz=cache_paths["8bit_webp_nopool"]["val"],
        out_ckpt=ckpt_nopool,
        epochs=45,
        batch_size=64,
        lr=1.2e-3,
        quant_jitter_cv=3.5,
    )
    inv_nopool = InverseDisplaySolverBundle.load(ckpt_nopool)
    te_np = torch.load(cache_paths["8bit_webp_nopool"]["test"], map_location="cpu", weights_only=False)
    nl_np, ind_np, rk_np = inv_nopool.predict_patches(te_np["patches_cv10"].float().numpy())
    summary["8bit_webp_nopool"] = {
        "inv_display": _eval_predictions(
            nl_np, rk_np, ind_np, te_np["labels"].numpy(), inv_nopool.not_log_threshold, inv_nopool.abstain_score_threshold
        )
    }
    del inv_nopool
    release_gpu_memory()

    # 2. Main 3-Tier Paired Bit-Depth Ablation (`8bit_webp` vs `16bit_png_prores` vs `16bit_png_pure`)
    for variant, jitter_cv in (
        ("8bit_webp", 3.5),
        ("16bit_png_prores", 0.35),
        ("16bit_png_pure", 0.15),
    ):
        print(f"\n[ablation] === Training & Blind-Testing Variant: {variant} ===", flush=True)
        tr_d = torch.load(cache_paths[variant]["train"], map_location="cpu", weights_only=False)
        va_d = torch.load(cache_paths[variant]["val"], map_location="cpu", weights_only=False)
        te_d = torch.load(cache_paths[variant]["test"], map_location="cpu", weights_only=False)

        # A. Train PhysicsGBDTSolver (Ranker variant) from scratch
        gbdt = PhysicsGBDTSolver(iterations=950, depth=6, learning_rate=0.045, thread_count=threads, v1_style=False)
        gbdt.fit(
            tr_d["global_features"].numpy(),
            tr_d["candidate_features"].numpy(),
            tr_d["labels"].numpy(),
            va_d["global_features"].numpy(),
            va_d["candidate_features"].numpy(),
            va_d["labels"].numpy(),
        )
        gbdt.save(out_dir / f"gbdt_{variant}.pkl")

        # B. Train InverseDisplayNaturalnessNet from scratch on GPU
        ckpt_inv = out_dir / f"inv_{variant}.pt"
        train_inverse_display_solver(
            train_npz=cache_paths[variant]["train"],
            val_npz=cache_paths[variant]["val"],
            out_ckpt=ckpt_inv,
            epochs=45,
            batch_size=64,
            lr=1.2e-3,
            quant_jitter_cv=jitter_cv,
        )
        inv = InverseDisplaySolverBundle.load(ckpt_inv)

        # C. Calibrate Ensemble weight strictly on `val`
        bg_va = gbdt.predict_batch(va_d["global_features"].numpy(), va_d["candidate_features"].numpy())
        rk_g_va, ind_g_va, nl_g_va = gbdt.ranking_curve_scores(bg_va), bg_va.cand_indep_probs, bg_va.not_log_prob
        nl_i_va, ind_i_va, rk_i_va = inv.predict_patches(va_d["patches_cv10"].float().numpy())
        y_va = va_d["labels"].numpy()
        log_va = (y_va >= 0) & (y_va < N_CURVES)

        best_w, best_va_acc = 0.65, -1.0
        for w_try in np.linspace(0.20, 0.85, 14):
            rk_mix = w_try * rk_g_va[log_va] + (1.0 - w_try) * rk_i_va[log_va]
            acc_mix = float(np.mean(np.argmax(rk_mix, axis=1) == y_va[log_va]))
            if acc_mix > best_va_acc:
                best_va_acc, best_w = acc_mix, float(w_try)

        nl_f_va = best_w * nl_g_va + (1.0 - best_w) * nl_i_va
        is_nl_va = y_va == N_CURVES
        best_nl_t, best_f1 = 0.50, -1.0
        for t in np.linspace(0.30, 0.75, 19):
            pr = nl_f_va >= t
            tp = float(np.sum(pr & is_nl_va))
            f1 = (2.0 * tp) / max(2.0 * tp + float(np.sum(pr & (~is_nl_va))) + float(np.sum((~pr) & is_nl_va)), 1e-6)
            if f1 > best_f1:
                best_f1, best_nl_t = f1, float(t)
        abs_t_f = best_w * gbdt.abstain_score_threshold + (1.0 - best_w) * inv.abstain_score_threshold

        # D. Blind-evaluate all 3 models on `test`
        y_te = te_d["labels"].numpy()
        bg_te = gbdt.predict_batch(te_d["global_features"].numpy(), te_d["candidate_features"].numpy())
        rk_g_te, ind_g_te, nl_g_te = gbdt.ranking_curve_scores(bg_te), bg_te.cand_indep_probs, bg_te.not_log_prob
        nl_i_te, ind_i_te, rk_i_te = inv.predict_patches(te_d["patches_cv10"].float().numpy())

        nl_ens = best_w * nl_g_te + (1.0 - best_w) * nl_i_te
        rk_ens = best_w * rk_g_te + (1.0 - best_w) * rk_i_te
        ind_ens = best_w * ind_g_te + (1.0 - best_w) * ind_i_te

        summary[variant] = {
            "val_best_w_gbdt": round(best_w, 3),
            "gbdt": _eval_predictions(nl_g_te, rk_g_te, ind_g_te, y_te, gbdt.not_log_threshold, gbdt.abstain_score_threshold),
            "inv_display": _eval_predictions(nl_i_te, rk_i_te, ind_i_te, y_te, inv.not_log_threshold, inv.abstain_score_threshold),
            "ensemble": _eval_predictions(nl_ens, rk_ens, ind_ens, y_te, best_nl_t, abs_t_f),
        }
        print(
            f"[ablation-result] {variant} | "
            f"GBDT pureLog={summary[variant]['gbdt']['pure_log_top1']:.4f} (all15={summary[variant]['gbdt']['all15_top1']:.4f}) | "
            f"InvDisp pureLog={summary[variant]['inv_display']['pure_log_top1']:.4f} (all15={summary[variant]['inv_display']['all15_top1']:.4f}) | "
            f"Ensemble pureLog={summary[variant]['ensemble']['pure_log_top1']:.4f} (top2={summary[variant]['ensemble']['pure_log_top2']:.4f}, all15={summary[variant]['ensemble']['all15_top1']:.4f})",
            flush=True,
        )
        del inv
        release_gpu_memory()

    out_json = out_dir / "ablation_8bit_vs_16bit_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ablation] Saved complete quantitative summary -> {out_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=DATA_ROOT_DEFAULT / "raw_linear_sources" / "standardized_xyz" / "manifest.jsonl",
    )
    ap.add_argument("--ablation-dir", type=Path, default=DATA_ROOT_DEFAULT / "ablation_bitdepth")
    ap.add_argument("--curves-per-source", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args(argv)

    workers = max(1, min(args.workers, 14))
    ablation_dir = args.ablation_dir.resolve()
    gpu_ids = parse_monitor_gpu_ids()

    with managed_job(ablation_dir, "ablation_8v16", num_workers=workers, monitor_gpu_ids=gpu_ids or None):
        caches = build_paired_ablation_caches(
            manifest_path=args.manifest.resolve(),
            ablation_dir=ablation_dir,
            curves_per_source=args.curves_per_source,
            workers=workers,
        )
        run_ablation_suite(caches, ablation_dir / "runs", threads=workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
