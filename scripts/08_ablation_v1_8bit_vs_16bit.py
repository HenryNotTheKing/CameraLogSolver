#!/usr/bin/env python3
"""Paired 8-bit WebP vs 16-bit PNG Ablation using `v1-style GBDT` + `InverseDisplayNaturalnessNet`.

Phase 1 (GPU, ~3s): Run `InverseDisplayNaturalnessNet` inference on val/test splits and exit CUDA cleanly (0 MiB).
Phase 2 (CPU): Train `v1_gbdt_58f` and `v1_gbdt_80f` from scratch on each bit-depth and evaluate ensembles.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cameralog_solver import CANDIDATE_CURVE_IDS, DATA_ROOT_DEFAULT
from cameralog_solver.models.gbdt_ranker import PhysicsGBDTSolver
from cameralog_solver.resources import managed_job, parse_monitor_gpu_ids, release_gpu_memory

N_CURVES = len(CANDIDATE_CURVE_IDS)
LINEAR_TOE_CURVES = {"arri_logc3", "arri_logc4", "dji_dlog", "sony_slog3", "canon_clog3", "red_log3g10"}
TWIN_GAMUT_CURVES = {"apple_log", "apple_log2", "fuji_flog2", "fuji_flog2c"}


def _build_v2_to_v1_58_mapper() -> tuple[list[str], list[str]]:
    v1_names = [str(x) for x in np.load(DATA_ROOT_DEFAULT / "features_cache" / "train_cache.npz")["candidate_feature_names"]]
    v2_names = [str(x) for x in np.load(DATA_ROOT_DEFAULT / "features_cache_v2" / "train_cache.npz")["candidate_feature_names"]]
    return v1_names, v2_names


def map_cand_v2_to_v1_58(cand_v2: np.ndarray, v1_names: list[str], v2_names: list[str]) -> np.ndarray:
    idx_map = {n: i for i, n in enumerate(v2_names)}
    n, k, _ = cand_v2.shape
    out = np.zeros((n, k, len(v1_names)), dtype=np.float32)
    p98 = cand_v2[:, :, idx_map["gamut_purity_p98"]]
    denom = np.maximum(p98, 0.05) + 0.05

    for j, name in enumerate(v1_names):
        if name in idx_map:
            out[:, :, j] = cand_v2[:, :, idx_map[name]]
        elif name == "edge_collinear_dark":
            out[:, :, j] = 0.5 * (cand_v2[:, :, idx_map["edge_collinear_toe"]] + cand_v2[:, :, idx_map["edge_collinear_lowmid"]])
        elif name.startswith("gamut_sector_p95_"):
            sec_i = name.split("_")[-1]
            out[:, :, j] = cand_v2[:, :, idx_map[f"gamut_sector_rel_{sec_i}"]] * denom
        else:
            raise KeyError(f"Unmapped v1 feature: {name}")
    return out


def _eval_predictions(
    nl_prob: np.ndarray,
    rk_scores: np.ndarray,
    ind_scores: np.ndarray,
    y_true: np.ndarray,
    nl_thresh: float,
    abs_thresh: float,
) -> dict[str, Any]:
    n = len(y_true)
    is_nl = y_true == N_CURVES
    log_m = (y_true >= 0) & (y_true < N_CURVES)

    best_cand = np.argmax(rk_scores, axis=1)
    best_rk_s = np.max(rk_scores, axis=1)
    max_ind = np.max(ind_scores, axis=1)

    pred_15 = best_cand.copy()
    choose_nl = (nl_prob >= nl_thresh) & (nl_prob >= best_rk_s)
    choose_abs = (~choose_nl) & (max_ind < abs_thresh)
    pred_15[choose_nl] = N_CURVES
    pred_15[choose_abs] = -1

    y_log = y_true[log_m]
    rk_log = rk_scores[log_m]
    top1_log_pred = np.argmax(rk_log, axis=1)
    top2_log_preds = np.argsort(-rk_log, axis=1)[:, :2]

    pr_nl = pred_15 == N_CURVES
    tp_nl = float(np.sum(pr_nl & is_nl))
    nl_f1 = (2.0 * tp_nl) / max(2.0 * tp_nl + float(np.sum(pr_nl & (~is_nl))) + float(np.sum((~pr_nl) & is_nl)), 1e-6)

    toe_m = np.array([CANDIDATE_CURVE_IDS[c] in LINEAR_TOE_CURVES for c in y_log], dtype=bool)
    twin_m = np.array([CANDIDATE_CURVE_IDS[c] in TWIN_GAMUT_CURVES for c in y_log], dtype=bool)
    per_curve = {
        cid: round(float(np.mean(top1_log_pred[y_log == k] == k)), 4)
        for k, cid in enumerate(CANDIDATE_CURVE_IDS)
        if np.any(y_log == k)
    }

    return {
        "n_test": int(n),
        "n_test_log": int(np.sum(log_m)),
        "all15_top1": round(float(np.mean(pred_15 == y_true)), 4),
        "gated_log_top1": round(float(np.mean(pred_15[log_m] == y_log)), 4),
        "pure_log_top1": round(float(np.mean(top1_log_pred == y_log)), 4),
        "pure_log_top2": round(float(np.mean((top2_log_preds[:, 0] == y_log) | (top2_log_preds[:, 1] == y_log))), 4),
        "not_log_f1": round(nl_f1, 4),
        "group_linear_toe_top1": round(float(np.mean(top1_log_pred[toe_m] == y_log[toe_m])), 4),
        "group_twin_gamut_top1": round(float(np.mean(top1_log_pred[twin_m] == y_log[twin_m])), 4),
        "per_curve_top1": per_curve,
    }


def _export_inv_preds_only(ablation_dir: Path, runs_dir: Path) -> None:
    from cameralog_solver.models.inverse_display_net import InverseDisplaySolverBundle

    gpu_ids = parse_monitor_gpu_ids()
    with managed_job(runs_dir, "inv_preds_export", num_workers=4, monitor_gpu_ids=gpu_ids or None):
        for variant in ("8bit_webp", "16bit_png_prores", "16bit_png_pure"):
            out_npz = runs_dir / f"inv_preds_{variant}.npz"
            if out_npz.is_file():
                continue
            va_d = torch.load(ablation_dir / f"paired_{variant}_val.pt", map_location="cpu", weights_only=False)
            te_d = torch.load(ablation_dir / f"paired_{variant}_test.pt", map_location="cpu", weights_only=False)
            ckpt_p = runs_dir / f"inv_{variant}.pt"
            inv = InverseDisplaySolverBundle.load(ckpt_p)
            nl_va, ind_va, rk_va = inv.predict_patches(va_d["patches_cv10"].float().numpy())
            nl_te, ind_te, rk_te = inv.predict_patches(te_d["patches_cv10"].float().numpy())
            np.savez(
                out_npz,
                nl_va=nl_va,
                ind_va=ind_va,
                rk_va=rk_va,
                nl_te=nl_te,
                ind_te=ind_te,
                rk_te=rk_te,
                abstain_t=np.array([inv.abstain_score_threshold], dtype=np.float32),
            )
            del inv
            release_gpu_memory()


def main() -> int:
    ablation_dir = DATA_ROOT_DEFAULT / "ablation_bitdepth"
    runs_dir = ablation_dir / "runs"

    if "--gpu-export-only" in sys.argv:
        _export_inv_preds_only(ablation_dir, runs_dir)
        return 0

    # Phase 1: Isolated subprocess exports GPU predictions and completely frees CUDA context (0 MiB)!
    subprocess.run([sys.executable, __file__, "--gpu-export-only"], check=True)

    # Phase 2: Pure CPU GBDT training & paired ensemble evaluation (0 GPU memory held)
    v1_names, v2_names = _build_v2_to_v1_58_mapper()
    threads = 12
    results: dict[str, Any] = {}

    with managed_job(runs_dir, "ablation_v1_8v16_cpu", num_workers=threads, monitor_gpu_ids=None):
        for variant in ("8bit_webp", "16bit_png_prores", "16bit_png_pure"):
            tr_d = torch.load(ablation_dir / f"paired_{variant}_train.pt", map_location="cpu", weights_only=False)
            va_d = torch.load(ablation_dir / f"paired_{variant}_val.pt", map_location="cpu", weights_only=False)
            te_d = torch.load(ablation_dir / f"paired_{variant}_test.pt", map_location="cpu", weights_only=False)
            ip = np.load(runs_dir / f"inv_preds_{variant}.npz")
            nl_i_va, ind_i_va, rk_i_va = ip["nl_va"], ip["ind_va"], ip["rk_va"]
            nl_i_te, ind_i_te, rk_i_te = ip["nl_te"], ip["ind_te"], ip["rk_te"]
            inv_ab_t = float(ip["abstain_t"][0])

            y_tr = tr_d["labels"].numpy()
            y_va = va_d["labels"].numpy()
            y_te = te_d["labels"].numpy()
            log_va = (y_va >= 0) & (y_va < N_CURVES)
            is_nl_va = y_va == N_CURVES

            var_res: dict[str, Any] = {}
            for feat_tag, use_58 in (("v1_58f", True), ("v1_80f", False)):
                c_tr = tr_d["candidate_features"].numpy()
                c_va = va_d["candidate_features"].numpy()
                c_te = te_d["candidate_features"].numpy()
                if use_58:
                    c_tr = map_cand_v2_to_v1_58(c_tr, v1_names, v2_names)
                    c_va = map_cand_v2_to_v1_58(c_va, v1_names, v2_names)
                    c_te = map_cand_v2_to_v1_58(c_te, v1_names, v2_names)

                gbdt = PhysicsGBDTSolver(iterations=1000, depth=6, learning_rate=0.045, thread_count=threads, v1_style=True)
                gbdt.fit(
                    tr_d["global_features"].numpy(),
                    c_tr,
                    y_tr,
                    va_d["global_features"].numpy(),
                    c_va,
                    y_va,
                )
                gbdt.save(runs_dir / f"gbdt_{feat_tag}_{variant}.pkl")

                bg_va = gbdt.predict_batch(va_d["global_features"].numpy(), c_va)
                rk_g_va, ind_g_va, nl_g_va = gbdt.ranking_curve_scores(bg_va), bg_va.cand_indep_probs, bg_va.not_log_prob

                bg_te = gbdt.predict_batch(te_d["global_features"].numpy(), c_te)
                rk_g_te, ind_g_te, nl_g_te = gbdt.ranking_curve_scores(bg_te), bg_te.cand_indep_probs, bg_te.not_log_prob

                best_w, best_va_acc = 0.65, -1.0
                for w_try in np.linspace(0.25, 0.85, 13):
                    acc_mix = float(np.mean(np.argmax(w_try * rk_g_va[log_va] + (1.0 - w_try) * rk_i_va[log_va], axis=1) == y_va[log_va]))
                    if acc_mix > best_va_acc:
                        best_va_acc, best_w = acc_mix, float(w_try)

                nl_f_va = best_w * nl_g_va + (1.0 - best_w) * nl_i_va
                best_nl_t, best_f1 = 0.50, -1.0
                for t in np.linspace(0.30, 0.75, 19):
                    pr = nl_f_va >= t
                    tp = float(np.sum(pr & is_nl_va))
                    f1 = (2.0 * tp) / max(2.0 * tp + float(np.sum(pr & (~is_nl_va))) + float(np.sum((~pr) & is_nl_va)), 1e-6)
                    if f1 > best_f1:
                        best_f1, best_nl_t = f1, float(t)
                abs_t_f = best_w * gbdt.abstain_score_threshold + (1.0 - best_w) * inv_ab_t

                res_g = _eval_predictions(nl_g_te, rk_g_te, ind_g_te, y_te, gbdt.not_log_threshold, gbdt.abstain_score_threshold)
                res_e = _eval_predictions(
                    best_w * nl_g_te + (1.0 - best_w) * nl_i_te,
                    best_w * rk_g_te + (1.0 - best_w) * rk_i_te,
                    best_w * ind_g_te + (1.0 - best_w) * ind_i_te,
                    y_te,
                    best_nl_t,
                    abs_t_f,
                )
                var_res[feat_tag] = {"val_best_w": round(best_w, 3), "gbdt": res_g, "ensemble": res_e}
                print(
                    f"[{variant} | {feat_tag}] GBDT pureLog={res_g['pure_log_top1']:.4f} (all15={res_g['all15_top1']:.4f}, toe={res_g['group_linear_toe_top1']:.4f}) | "
                    f"Ens(w={best_w:.2f}) pureLog={res_e['pure_log_top1']:.4f} (top2={res_e['pure_log_top2']:.4f}, all15={res_e['all15_top1']:.4f})",
                    flush=True,
                )

            results[variant] = var_res

    out_p = runs_dir / "ablation_v1_8bit_vs_16bit_results.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[ablation-v1] Saved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
