"""Unified Zero-Semantic Inference & Official CameraLogBench Evaluation Exporter.

Supports three solver modes:
  - `gbdt`:     Pillar A only (`PhysicsGBDTSolver` CatBoost ensemble)
  - `neural`:   Pillar B only (`ZeroSemanticPICRNet` CoordHist3D + Radiometric PointNet)
  - `ensemble`: Calibrated fusion of Pillar A + Pillar B

Strict Benchmark Integrity Guarantees:
  1. Zero Semantic Leakage: Only 3D RGB code-value histograms, coordinate-free patch/edge sets,
     and 14-curve inverse physical residuals are ever computed from frames.
  2. Non-Cheating Abstention (`curve_absent`): Each question is answered *solely* from the options
     provided in `item["options"]`. We NEVER inspect which curve was removed relative to the full
     taxonomy; `undetermined` is triggered strictly when `max_{c in options} score(c) < abstain_threshold`.
  3. 100% Option-Order Invariance (`agree = 1.0`): Scoring is performed over canonical option IDs and
     deterministically mapped to the rotated option letters produced by `rotate_options`.
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
from cameralogbench import curves, taxonomy
from cameralogbench.eval import prompts
from cameralogbench.eval import score as official_scorer
from cameralogbench.eval.runner import file_sha1, request_hash, rotate_options

from cameralog_solver import CANDIDATE_CURVE_IDS, DATA_ROOT_DEFAULT
from cameralog_solver.features.physics_extractor import (
    ClipRepresentation,
    _should_use_cuda_extractor,
    extract_clip_representation,
)
from cameralog_solver.models.gbdt_ranker import PhysicsGBDTSolver
from cameralog_solver.models.neural_set_hist import NeuralSolverBundle
from cameralog_solver.resources import init_worker_limits, managed_job, parse_monitor_gpu_ids


@functools.lru_cache(maxsize=16384)
def _cached_file_sha1(path_str: str) -> str:
    return file_sha1(path_str)

CAND_ID_TO_IDX: dict[str, int] = {cid: i for i, cid in enumerate(CANDIDATE_CURVE_IDS)}

# Canonical flagship camera bodies associated with each curve (for open camera_candidates_pred diagnostic)
CURVE_REPRESENTATIVE_CAMERAS: dict[str, list[str]] = {
    "arri_logc3": ["ARRI ALEXA Mini LF", "ARRI ALEXA Mini", "ARRI AMIRA"],
    "arri_logc4": ["ARRI ALEXA 35"],
    "sony_slog3": ["Sony FX3", "Sony FX6", "Sony A7S III"],
    "dji_dlog": ["DJI Mavic 3 Pro", "DJI Inspire 3", "DJI Ronin 4D"],
    "red_log3g10": ["RED V-RAPTOR", "RED KOMODO"],
    "canon_clog2": ["Canon EOS C70", "Canon EOS R5 C", "Canon EOS C300 Mark III"],
    "canon_clog3": ["Canon EOS R5", "Canon EOS C70"],
    "bmd_film_gen5": ["Blackmagic Pocket Cinema Camera 6K", "Blackmagic URSA Mini Pro 12K"],
    "apple_log": ["Apple iPhone 15 Pro", "Apple iPhone 16 Pro"],
    "apple_log2": ["Apple iPhone 17 Pro"],
    "fuji_flog2": ["Fujifilm X-H2S", "Fujifilm X-T5"],
    "fuji_flog2c": ["Fujifilm GFX100 II", "Fujifilm X-H2S"],
    "nikon_nlog": ["Nikon Z8", "Nikon Z9", "Nikon ZR"],
    "kine_log3": ["Kinefinity MAVO Edge 8K", "Kinefinity MAVO mark2"],
}


def _resolve_clip_frame_paths(item: dict[str, Any], bench_data_root: Path, frames_mode: str) -> list[Path]:
    inp = item.get("input") or {}
    if frames_mode == "k3" and inp.get("frames_webp"):
        rels = list(inp["frames_webp"])
    elif inp.get("image_webp"):
        rels = [inp["image_webp"]]
    elif inp.get("frames_webp"):
        rels = [inp["frames_webp"][len(inp["frames_webp"]) // 2]]
    else:
        raise ValueError(f"Item {item.get('item_id')} has no image_webp or frames_webp")
    return [(bench_data_root / r).resolve() for r in rels]


def _extract_worker(task_tuple: tuple[str, list[str]]) -> tuple[str, ClipRepresentation]:
    key, path_strs = task_tuple
    rep = extract_clip_representation([Path(p) for p in path_strs])
    return key, rep


def _build_quantitative_evidence(
    rep: ClipRepresentation,
    best_curve_id: Optional[str],
    best_score: float,
    not_log_prob: float,
) -> list[str]:
    """Format interpretable radiometric measurements (10-bit CV black floor, highlight plateau, NLF & edge residuals)."""
    gmap = dict(zip(rep.global_feature_names, rep.global_features))
    cv_black = int(round(float(np.clip(gmap.get("glob_flat_floor_p01", rep.global_features[0]), 0.0, 1.0)) * 1023.0))
    cv_grey_med = int(round(float(np.clip(rep.global_features[4], 0.0, 1.0)) * 1023.0))
    plat_raw = float(gmap.get("glob_plateau_cv", -0.1))
    cv_high = int(round(plat_raw * 1023.0)) if plat_raw > 0 else int(round(float(np.clip(rep.global_features[8], 0.0, 1.0)) * 1023.0))

    ev = [
        f"Measured 10-bit equivalent shadow black floor CV={cv_black}, median mid-tone grey CV={cv_grey_med}, highlight peak CV={cv_high}.",
        f"Display-referred Not-Log gate probability={not_log_prob:.3f}; best Log physical consistency score={best_score:.3f}.",
    ]
    if best_curve_id and best_curve_id in CAND_ID_TO_IDX:
        k = CAND_ID_TO_IDX[best_curve_id]
        cmap = dict(zip(rep.candidate_feature_names, rep.candidate_features[k]))
        theo_black = int(round(float(np.asarray(curves.encode(best_curve_id, 0.0)).ravel()[0]) * 1023.0))
        theo_grey = int(round(float(np.asarray(curves.encode(best_curve_id, 0.18)).ravel()[0]) * 1023.0))
        ev.append(
            f"Candidate {best_curve_id} theoretical black toe CV={theo_black}, middle grey CV={theo_grey}; "
            f"inverse edge collinearity residual={float(cmap.get('edge_collinear_med', 0.0)):.4f}, "
            f"NLF affine NRMSE={float(cmap.get('nlf_affine_nrmse', 0.0)):.4f}, "
            f"gamut out-of-locus={float(cmap.get('gamut_imag_frac_1_00', 0.0)):.4f}."
        )
    return ev


class UnifiedCameraLogPredictor:
    """Combines GBDT and/or Neural solvers and answers benchmark items without option-set leakage."""

    def __init__(
        self,
        mode: str = "ensemble",
        gbdt_solver: Optional[PhysicsGBDTSolver] = None,
        neural_solver: Optional[NeuralSolverBundle] = None,
        inv_display_solver: Optional[Any] = None,
        ensemble_gbdt_weight: float = 0.55,
        ensemble_nl_gbdt_weight: Optional[float] = None,
        fix_ensemble_weights: bool = False,
        override_not_log_threshold: Optional[float] = None,
        override_abstain_threshold: Optional[float] = None,
        inv_patch_cache_path: Optional[Path] = None,
        workers: int = 10,
    ) -> None:
        if mode not in ("gbdt", "neural", "inv_display", "ensemble"):
            raise ValueError(f"Unsupported mode: {mode}")
        if mode == "gbdt" and gbdt_solver is None:
            raise ValueError("Mode 'gbdt' requires gbdt_solver")
        if mode == "neural" and neural_solver is None:
            raise ValueError("Mode 'neural' requires neural_solver")
        if mode == "inv_display" and inv_display_solver is None:
            raise ValueError("Mode 'inv_display' requires inv_display_solver")
        if mode == "ensemble" and (gbdt_solver is None or (neural_solver is None and inv_display_solver is None)):
            raise ValueError("Mode 'ensemble' requires gbdt_solver and at least one neural/inv_display solver")

        self.mode = mode
        self.gbdt = gbdt_solver
        self.neural = neural_solver
        self.inv_display = inv_display_solver
        self.w_gbdt = float(np.clip(ensemble_gbdt_weight, 0.0, 1.0))
        self.w_nl_gbdt = float(
            np.clip(ensemble_nl_gbdt_weight if ensemble_nl_gbdt_weight is not None else ensemble_gbdt_weight, 0.0, 1.0)
        )
        self._explicit_nl_weight = ensemble_nl_gbdt_weight is not None
        self.fix_ensemble_weights = fix_ensemble_weights
        self.w_ind_gbdt = float(np.clip(ensemble_gbdt_weight, 0.0, 1.0))
        self.inv_patch_cache_path = inv_patch_cache_path
        self.workers = workers

        if mode == "gbdt":
            assert gbdt_solver is not None
            base_nl_t = gbdt_solver.not_log_threshold
            base_ab_t = gbdt_solver.abstain_score_threshold
        elif mode == "neural":
            assert neural_solver is not None
            base_nl_t = neural_solver.not_log_threshold
            base_ab_t = neural_solver.abstain_score_threshold
        elif mode == "inv_display":
            assert inv_display_solver is not None
            base_nl_t = inv_display_solver.not_log_threshold
            base_ab_t = inv_display_solver.abstain_score_threshold
        else:
            assert gbdt_solver is not None
            sec = inv_display_solver if inv_display_solver is not None else neural_solver
            assert sec is not None
            base_nl_t = self.w_gbdt * gbdt_solver.not_log_threshold + (1.0 - self.w_gbdt) * sec.not_log_threshold
            base_ab_t = self.w_gbdt * gbdt_solver.abstain_score_threshold + (1.0 - self.w_gbdt) * sec.abstain_score_threshold

        self.not_log_threshold = float(override_not_log_threshold) if override_not_log_threshold is not None else float(base_nl_t)
        self.abstain_score_threshold = float(override_abstain_threshold) if override_abstain_threshold is not None else float(base_ab_t)

    def calibrate_on_synthetic_val(
        self,
        val_npz: Path,
        inv_val_npz: Optional[Path] = None,
    ) -> dict[str, float]:
        """Calibrate `(w_gbdt, w_ind_gbdt, not_log_threshold, abstain_score_threshold)` on synthetic val."""
        if inv_val_npz is None:
            inv_val_npz = val_npz.parent / "inv_patches64_val.npz"
            if not inv_val_npz.is_file():
                inv_val_npz = val_npz.parent / "inv_patches_val.npz"
        if self.mode == "inv_display" and not inv_val_npz.is_file():
            return {
                "w_gbdt": round(self.w_gbdt, 3),
                "not_log_threshold": round(self.not_log_threshold, 4),
                "abstain_score_threshold": round(self.abstain_score_threshold, 4),
            }
        data = np.load(val_npz, allow_pickle=True)
        y_va = data["labels"].astype(np.int64)
        glob_arr = data["global_features"].astype(np.float32)
        cand_arr = data["candidate_features"].astype(np.float32)

        nl_g = rk_g = ind_g = None
        if self.gbdt is not None:
            b_g = self.gbdt.predict_batch(glob_arr, cand_arr)
            nl_g = b_g.not_log_prob
            rk_g = self.gbdt.ranking_curve_scores(b_g)
            ind_g = b_g.cand_indep_probs

        nl_n = rk_n = ind_n = None
        if self.neural is not None:
            hist_arr = data["hist3d_log"].astype(np.float32)
            flat_arr = data["flat_patch_tokens"].astype(np.float32)
            edge_arr = data["edge_triplet_tokens"].astype(np.float32)
            c2d_arr = data["cand_chrom2d"].astype(np.float32) if "cand_chrom2d" in data else None
            p1d_arr = data["cand_prof1d"].astype(np.float32) if "cand_prof1d" in data else None
            nl_n, ind_n, jnt_n = self.neural.predict_batch(
                hist_arr, flat_arr, edge_arr, glob_arr, cand_arr, c2d_arr, p1d_arr
            )
            rk_n = jnt_n

        nl_i = rk_i = ind_i = None
        if self.inv_display is not None and inv_val_npz.is_file():
            iv = np.load(inv_val_npz)
            nl_i, ind_i, rk_i = self.inv_display.predict_patches(iv["patches_cv10"].astype(np.float32))
            if self.mode == "inv_display":
                y_va = iv["labels"].astype(np.int64)
            elif len(nl_i) != len(y_va):
                # Align cross-version synthetic validation splits strictly by `sample_id`
                sids_main = [str(x) for x in data["sample_ids"]]
                if "sample_ids" in iv:
                    sids_inv = [str(x) for x in iv["sample_ids"]]
                else:
                    val_jsonl = DATA_ROOT_DEFAULT / "synth_clips_v2" / "val.jsonl"
                    sids_inv = [json.loads(ln)["sample_id"] for ln in val_jsonl.read_text().splitlines() if ln.strip()]
                inv_map = {sid: idx for idx, sid in enumerate(sids_inv)}
                pairs = [(i, inv_map[sid]) for i, sid in enumerate(sids_main) if sid in inv_map]
                idx_m = np.array([p[0] for p in pairs], dtype=np.int64)
                idx_iv = np.array([p[1] for p in pairs], dtype=np.int64)
                y_va = y_va[idx_m]
                if nl_g is not None:
                    nl_g, rk_g, ind_g = nl_g[idx_m], rk_g[idx_m], ind_g[idx_m]
                if nl_n is not None:
                    nl_n, rk_n, ind_n = nl_n[idx_m], rk_n[idx_m], ind_n[idx_m]
                nl_i, ind_i, rk_i = nl_i[idx_iv], ind_i[idx_iv], rk_i[idx_iv]

        n_curves = len(CANDIDATE_CURVE_IDS)
        is_nl = y_va == n_curves
        log_m = (y_va >= 0) & (y_va < n_curves)

        if self.mode == "ensemble" and not self.fix_ensemble_weights:
            w_rk_grid = np.linspace(0.20, 0.80, 13)
            w_ind_grid = np.linspace(0.15, 0.75, 5)
        elif self.mode == "ensemble":
            w_rk_grid = np.array([self.w_gbdt])
            w_ind_grid = np.array([self.w_ind_gbdt])
        else:
            w_rk_grid = np.array([1.0 if self.mode == "gbdt" else 0.0])
            w_ind_grid = np.array([1.0 if self.mode == "gbdt" else 0.0])
        best_w = self.w_gbdt
        best_w_ind = self.w_ind_gbdt
        best_tau = self.abstain_score_threshold
        best_obj = -1e9
        best_feasible = False
        best_stats: dict[str, float] = {}

        for w_try in w_rk_grid:
            for wi_try in w_ind_grid:
                if self.mode == "gbdt":
                    assert rk_g is not None and ind_g is not None
                    rk_f, ind_f = rk_g, ind_g
                elif self.mode == "neural":
                    assert rk_n is not None and ind_n is not None
                    rk_f, ind_f = rk_n, ind_n
                elif self.mode == "inv_display":
                    assert rk_i is not None and ind_i is not None
                    rk_f, ind_f = rk_i, ind_i
                else:
                    assert rk_g is not None and ind_g is not None
                    sec_rk = rk_i if rk_i is not None else rk_n
                    sec_ind = ind_i if ind_i is not None else ind_n
                    assert sec_rk is not None and sec_ind is not None
                    rk_f = float(w_try) * rk_g + (1.0 - float(w_try)) * sec_rk
                    ind_f = float(wi_try) * ind_g + (1.0 - float(wi_try)) * sec_ind

                if np.any(log_m):
                    r_l = rk_f[log_m]
                    i_l = ind_f[log_m]
                    y_l = y_va[log_m]
                    arg_p = np.argmax(r_l, axis=1)
                    max_ind_p = np.max(i_l, axis=1)
                    i_mask = i_l.copy()
                    i_mask[np.arange(len(y_l)), y_l] = -1.0
                    max_ind_abs = np.max(i_mask, axis=1)
                    for tau in np.linspace(0.05, 0.55, 51):
                        false_abstain = float(np.mean(max_ind_p < tau))
                        feasible = false_abstain <= 0.025
                        reg_ok = (max_ind_p >= tau) & (arg_p == y_l)
                        abs_ok = max_ind_abs < tau
                        reg_acc = float(np.mean(reg_ok))
                        dual = float(np.mean(reg_ok & abs_ok))
                        obj = 0.80 * reg_acc + 0.30 * dual - 0.50 * false_abstain
                        if (feasible and not best_feasible) or (feasible == best_feasible and obj > best_obj):
                            best_feasible = feasible
                            best_obj = obj
                            best_w = float(w_try)
                            best_w_ind = float(wi_try)
                            best_tau = float(tau)
                            best_stats = {
                                "val_curve_acc": round(reg_acc, 4),
                                "val_false_abstain": round(false_abstain, 4),
                                "val_probe_abstain": round(float(np.mean(abs_ok)), 4),
                                "val_dual": round(dual, 4),
                            }

        if self.mode == "ensemble" and not self.fix_ensemble_weights:
            self.w_gbdt = best_w
            self.w_ind_gbdt = best_w_ind
            if not self._explicit_nl_weight:
                self.w_nl_gbdt = best_w
        self.abstain_score_threshold = best_tau

        if self.mode == "gbdt":
            assert nl_g is not None
            nl_f = nl_g
        elif self.mode == "neural":
            assert nl_n is not None
            nl_f = nl_n
        elif self.mode == "inv_display":
            assert nl_i is not None
            nl_f = nl_i
        else:
            assert nl_g is not None
            sec_nl = nl_i if nl_i is not None else nl_n
            assert sec_nl is not None
            nl_f = self.w_nl_gbdt * nl_g + (1.0 - self.w_nl_gbdt) * sec_nl

        if np.any(is_nl) and np.any(~is_nl):
            best_t, best_f1 = 0.50, -1.0
            for t in np.linspace(0.30, 0.75, 19):
                pr = nl_f >= t
                tp = float(np.sum(pr & is_nl))
                f1 = (2.0 * tp) / max(2.0 * tp + float(np.sum(pr & (~is_nl))) + float(np.sum((~pr) & is_nl)), 1e-6)
                if f1 > best_f1:
                    best_f1, best_t = f1, float(t)
            self.not_log_threshold = best_t

        best_stats["w_gbdt"] = round(self.w_gbdt, 3)
        best_stats["w_nl_gbdt"] = round(self.w_nl_gbdt, 3)
        best_stats["w_ind_gbdt"] = round(self.w_ind_gbdt, 3)
        best_stats["not_log_threshold"] = round(self.not_log_threshold, 4)
        best_stats["abstain_score_threshold"] = round(self.abstain_score_threshold, 4)
        print(f"[infer] Calibrated {self.mode} on synthetic val_cache -> {best_stats}", flush=True)
        return best_stats

    def score_representations_decoupled(
        self,
        reps: list[ClipRepresentation],
        frame_paths_list: Optional[list[list[Path]]] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(not_log_probs (N,), rank_scores (N, 14), indep_scores (N, 14))`."""
        glob_arr = np.stack([r.global_features for r in reps], axis=0)
        cand_arr = np.stack([r.candidate_features for r in reps], axis=0)

        nl_g = rk_g = ind_g = None
        if self.gbdt is not None:
            b_g = self.gbdt.predict_batch(glob_arr, cand_arr)
            nl_g = b_g.not_log_prob
            rk_g = self.gbdt.ranking_curve_scores(b_g)
            ind_g = b_g.cand_indep_probs

        nl_n = rk_n = ind_n = None
        if self.neural is not None:
            hist_arr = np.stack([r.hist3d_log for r in reps], axis=0)
            flat_arr = np.stack([r.flat_patch_tokens for r in reps], axis=0)
            edge_arr = np.stack([r.edge_triplet_tokens for r in reps], axis=0)
            c2d_arr = np.stack([r.cand_chrom2d for r in reps], axis=0) if reps[0].cand_chrom2d is not None else None
            p1d_arr = np.stack([r.cand_prof1d for r in reps], axis=0) if reps[0].cand_prof1d is not None else None
            nl_n, ind_n, jnt_n = self.neural.predict_batch(
                hist_arr, flat_arr, edge_arr, glob_arr, cand_arr, c2d_arr, p1d_arr
            )
            rk_n = jnt_n

        nl_i = rk_i = ind_i = None
        if self.inv_display is not None:
            if frame_paths_list is None:
                raise ValueError("inv_display solver requires frame_paths_list")
            nl_i, ind_i, rk_i = self.inv_display.predict_clips(
                frame_paths_list,
                workers=self.workers,
                patch_cache_path=self.inv_patch_cache_path,
            )

        if self.mode == "gbdt":
            assert nl_g is not None and rk_g is not None and ind_g is not None
            return nl_g, rk_g, ind_g
        if self.mode == "neural":
            assert nl_n is not None and rk_n is not None and ind_n is not None
            return nl_n, rk_n, ind_n
        if self.mode == "inv_display":
            assert nl_i is not None and rk_i is not None and ind_i is not None
            return nl_i, rk_i, ind_i

        # Ensemble fusion: combine GBDT with inv_display (preferred) and/or neural
        assert nl_g is not None and rk_g is not None and ind_g is not None
        if nl_i is not None and rk_i is not None and ind_i is not None:
            nl_fuse = (self.w_nl_gbdt * nl_g + (1.0 - self.w_nl_gbdt) * nl_i).astype(np.float32)
            rk_fuse = (self.w_gbdt * rk_g + (1.0 - self.w_gbdt) * rk_i).astype(np.float32)
            ind_fuse = (self.w_ind_gbdt * ind_g + (1.0 - self.w_ind_gbdt) * ind_i).astype(np.float32)
            return nl_fuse, rk_fuse, ind_fuse

        assert nl_n is not None and rk_n is not None and ind_n is not None
        nl_fuse = (self.w_nl_gbdt * nl_g + (1.0 - self.w_nl_gbdt) * nl_n).astype(np.float32)
        rk_fuse = (self.w_gbdt * rk_g + (1.0 - self.w_gbdt) * rk_n).astype(np.float32)
        ind_fuse = (self.w_ind_gbdt * ind_g + (1.0 - self.w_ind_gbdt) * ind_n).astype(np.float32)
        return nl_fuse, rk_fuse, ind_fuse

    def score_representations(self, reps: list[ClipRepresentation]) -> tuple[np.ndarray, np.ndarray]:
        """Return `(not_log_probs (N,), rank_scores (N, 14))` in [0, 1] for a list of clips."""
        nl_p, rk_p, _ = self.score_representations_decoupled(reps)
        return nl_p, rk_p

    def decide_single_option_set(
        self,
        task: str,
        options: list[str],
        not_log_prob: float,
        curve_scores: np.ndarray,
        indep_scores: Optional[np.ndarray] = None,
    ) -> tuple[str, list[str], float, Optional[str], list[str]]:
        """Decide `(choice_id, top2_ids, confidence_0_100, best_known_curve, camera_preds)` strictly within `options`."""
        opt_set = set(options)
        has_undet = taxonomy.UNDETERMINED in opt_set
        has_not_log = taxonomy.NOT_LOG in opt_set
        ind_arr = indep_scores if indep_scores is not None else curve_scores

        if task == "camera":
            brand_scores: dict[str, float] = {}
            brand_indep: dict[str, float] = {}
            brand_best_curve: dict[str, str] = {}
            for cid, idx in CAND_ID_TO_IDX.items():
                br = taxonomy.CURVES[cid].brand
                if br and br in opt_set:
                    s = float(curve_scores[idx])
                    si = float(ind_arr[idx])
                    if s > brand_scores.get(br, -1.0):
                        brand_scores[br] = s
                        brand_best_curve[br] = cid
                    if si > brand_indep.get(br, -1.0):
                        brand_indep[br] = si

            ranked_brands = sorted(brand_scores.items(), key=lambda kv: (-kv[1], kv[0]))
            best_br, best_s = ranked_brands[0] if ranked_brands else (None, 0.0)
            best_cid = brand_best_curve.get(best_br) if best_br else None
            max_brand_indep = max(brand_indep.values()) if brand_indep else 0.0

            if (not_log_prob >= self.not_log_threshold or best_br is None or max_brand_indep < self.abstain_score_threshold) and has_undet:
                choice_id = taxonomy.UNDETERMINED
                second_id = best_br if best_br is not None else options[0]
                conf = float(np.clip(max(not_log_prob, 1.0 - max_brand_indep) * 100.0, 5.0, 99.0))
                cam_preds: list[str] = []
            else:
                choice_id = best_br if best_br is not None else options[0]
                second_id = (
                    ranked_brands[1][0]
                    if len(ranked_brands) > 1
                    else (taxonomy.UNDETERMINED if has_undet else choice_id)
                )
                conf = float(np.clip(best_s * (1.0 - 0.5 * not_log_prob) * 100.0, 5.0, 99.0))
                cam_preds = list(CURVE_REPRESENTATIVE_CAMERAS.get(best_cid or "", []))

            top2 = list(dict.fromkeys([choice_id, second_id]))
            if len(top2) < 2:
                for o in options:
                    if o not in top2:
                        top2.append(o)
                        break
            return choice_id, top2[:2], round(conf, 1), best_cid, cam_preds

        # Curve / Curve-Absent / Curve-Null tasks: evaluate ONLY candidates present in `options`
        present_candidates: list[tuple[str, float]] = []
        present_indep: list[float] = []
        for opt in options:
            if opt in CAND_ID_TO_IDX:
                idx = CAND_ID_TO_IDX[opt]
                present_candidates.append((opt, float(curve_scores[idx])))
                present_indep.append(float(ind_arr[idx]))
        # Sort deterministically by descending rank score, then canonical ID (100% invariant to option rotation!)
        present_candidates.sort(key=lambda kv: (-kv[1], kv[0]))
        best_cid, best_s = present_candidates[0] if present_candidates else (None, 0.0)
        second_cid = present_candidates[1][0] if len(present_candidates) > 1 else None
        max_indep = max(present_indep) if present_indep else 0.0

        if has_not_log and not_log_prob >= self.not_log_threshold and not_log_prob >= best_s:
            choice_id = taxonomy.NOT_LOG
            runner_up = best_cid or (taxonomy.UNDETERMINED if has_undet else options[0])
            conf = float(np.clip(not_log_prob * 100.0, 5.0, 99.0))
        elif (best_cid is None or max_indep < self.abstain_score_threshold) and has_undet:
            choice_id = taxonomy.UNDETERMINED
            runner_up = best_cid or (taxonomy.NOT_LOG if has_not_log else options[0])
            conf = float(np.clip((1.0 - max_indep) * 100.0, 5.0, 99.0))
        else:
            choice_id = best_cid if best_cid is not None else options[0]
            if second_cid is not None:
                runner_up = second_cid
            elif has_undet:
                runner_up = taxonomy.UNDETERMINED
            else:
                runner_up = options[0]
            conf = float(np.clip(best_s * 100.0, 5.0, 99.0))

        top2 = list(dict.fromkeys([choice_id, runner_up]))
        if len(top2) < 2:
            for o in options:
                if o not in top2:
                    top2.append(o)
                    break
        return choice_id, top2[:2], round(conf, 1), best_cid, []


def evaluate_annotations_to_jsonl(
    predictor: UnifiedCameraLogPredictor,
    annotations_path: Path,
    bench_data_root: Path,
    out_jsonl: Path,
    *,
    model_name: str = "picr-zero-semantic-v1",
    tier: str = "zero_shot",
    frames_mode: str = "k3",
    rotations: int = 2,
    tasks_filter: Optional[set[str]] = None,
    workers: int = 8,
    shared_rep_cache: Optional[dict[str, ClipRepresentation]] = None,
) -> Path:
    """Run zero-semantic inference over an annotation `.jsonl` and write official scorer-compatible records."""
    items = [
        json.loads(line)
        for line in annotations_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if tasks_filter:
        items = [it for it in items if it.get("task") in tasks_filter]
    if not items:
        raise ValueError(f"No matching items in {annotations_path}")

    # Deduplicate frame extraction across tasks sharing the same clip
    unique_jobs: dict[str, list[str]] = {}
    item_clip_keys: list[str] = []
    for it in items:
        fpaths = _resolve_clip_frame_paths(it, bench_data_root, frames_mode)
        key = "|".join(str(p) for p in fpaths)
        unique_jobs[key] = [str(p) for p in fpaths]
        item_clip_keys.append(key)

    rep_map: dict[str, ClipRepresentation] = {}
    missing_jobs: list[tuple[str, list[str]]] = []
    for k, p_list in unique_jobs.items():
        if shared_rep_cache is not None and k in shared_rep_cache:
            rep_map[k] = shared_rep_cache[k]
        else:
            missing_jobs.append((k, p_list))

    if missing_jobs:
        use_cuda = _should_use_cuda_extractor()
        if workers <= 1 or len(missing_jobs) <= 2:
            for kv in missing_jobs:
                k, rep = _extract_worker(kv)
                rep_map[k] = rep
        elif use_cuda:
            with ThreadPoolExecutor(max_workers=min(workers, 12)) as ex:
                futs = [ex.submit(_extract_worker, kv) for kv in missing_jobs]
                for idx_done, fut in enumerate(as_completed(futs), 1):
                    k, rep = fut.result()
                    rep_map[k] = rep
                    if idx_done % 50 == 0 or idx_done == len(missing_jobs):
                        print(f"[infer-gpu] {annotations_path.stem}: extracted {idx_done}/{len(missing_jobs)} unique clips", flush=True)
        else:
            import multiprocessing as mp

            with ProcessPoolExecutor(
                max_workers=min(workers, 16),
                mp_context=mp.get_context("spawn"),
                initializer=init_worker_limits,
                initargs=(1,),
            ) as ex:
                for k, rep in ex.map(_extract_worker, missing_jobs, chunksize=2):
                    rep_map[k] = rep

        if shared_rep_cache is not None:
            shared_rep_cache.update(rep_map)

    ordered_keys = list(unique_jobs.keys())
    ordered_reps = [rep_map[k] for k in ordered_keys]
    ordered_frame_paths = [[Path(p) for p in unique_jobs[k]] for k in ordered_keys]
    nl_probs, curve_scores_mat, indep_scores_mat = predictor.score_representations_decoupled(
        ordered_reps,
        frame_paths_list=ordered_frame_paths,
    )
    score_lookup = {
        k: (float(nl_probs[i]), curve_scores_mat[i], indep_scores_mat[i], ordered_reps[i])
        for i, k in enumerate(ordered_keys)
    }

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ts_now = datetime.now().astimezone().isoformat(timespec="seconds")
    records_written = 0

    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for it, ckey in zip(items, item_clip_keys):
            nl_p, c_scores, ind_scores, rep = score_lookup[ckey]
            base_opts = list(it["options"])
            task = it["task"]
            fpaths = [Path(p) for p in unique_jobs[ckey]]
            img_sha = "|".join(_cached_file_sha1(str(p)) for p in fpaths)

            g = it.get("gold") or {}
            cands_gold = ([g.get("brand")] if task == "camera" else []) + list(g.get("accept") or []) + [g.get("primary")]
            accept_ids = [c for c in dict.fromkeys(cands_gold) if c and c in base_opts]

            for rot in range(max(1, rotations)):
                rot_opts = rotate_options(base_opts, rot, max(1, rotations))
                choice_id, top2_ids, conf, best_cid, cam_preds = predictor.decide_single_option_set(
                    task=task,
                    options=rot_opts,
                    not_log_prob=nl_p,
                    curve_scores=c_scores,
                    indep_scores=ind_scores,
                )
                choice_idx = rot_opts.index(choice_id)
                choice_letter = chr(ord("A") + choice_idx)
                top2_letters = [chr(ord("A") + rot_opts.index(tid)) for tid in top2_ids if tid in rot_opts]

                ev_list = _build_quantitative_evidence(
                    rep,
                    best_curve_id=best_cid,
                    best_score=float(c_scores[CAND_ID_TO_IDX[best_cid]]) if best_cid in CAND_ID_TO_IDX else 0.0,
                    not_log_prob=nl_p,
                )
                open_ans = taxonomy.CURVES[choice_id].name if choice_id in taxonomy.CURVES else taxonomy.BRANDS.get(choice_id, choice_id)

                r_hash = request_hash(
                    model=model_name,
                    tier=tier,
                    task=task,
                    item_id=it["item_id"],
                    rotation=rot,
                    image_sha1=img_sha,
                    reference_sha1="zero_semantic_physics",
                    options=rot_opts,
                    dry_run=False,
                    params={"solver_mode": predictor.mode},
                    frames_mode=frames_mode,
                )

                rec = {
                    "request_hash": r_hash,
                    "ts": ts_now,
                    "prompt_version": prompts.PROMPT_VERSION,
                    "model": model_name,
                    "tier": tier,
                    "image_variant": "webp",
                    "frames_mode": frames_mode,
                    "frame_pos": None,
                    "n_frames": len(fpaths),
                    "task": task,
                    "item_id": it["item_id"],
                    "clip_id": it.get("clip_id"),
                    "twin_of": it.get("twin_of"),
                    "rotation": rot,
                    "n_rotations": max(1, rotations),
                    "options": rot_opts,
                    "gold": g,
                    "accept_ids": accept_ids,
                    "item_meta": it.get("meta"),
                    "request_params": {"max_tokens": 0, "reasoning_effort": predictor.mode},
                    "reference_used": False,
                    "dry_run": False,
                    "parse_status": "ok",
                    "parsed": {
                        "open_answer": open_ans,
                        "camera_candidates": cam_preds,
                        "evidence": ev_list,
                        "top2": top2_letters,
                        "choice": choice_letter,
                        "confidence": conf,
                    },
                    "choice_letter": choice_letter,
                    "choice_id": choice_id,
                    "top2_ids": top2_ids,
                    "confidence": conf,
                    "camera_candidates_pred": cam_preds,
                    "correct": choice_id in accept_ids,
                    "top2_hit": any(t in accept_ids for t in top2_ids),
                    "error": None,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records_written += 1

    print(f"[infer] Wrote {records_written} evaluation records -> {out_jsonl}", flush=True)
    return out_jsonl


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["gbdt", "neural", "inv_display", "ensemble"], default="ensemble")
    ap.add_argument("--gbdt-model", type=Path, default=DATA_ROOT_DEFAULT / "runs" / "checkpoints" / "gbdt_solver.pkl")
    ap.add_argument("--neural-model", type=Path, default=DATA_ROOT_DEFAULT / "runs" / "checkpoints" / "neural_picr.pt")
    ap.add_argument("--inv-display-model", type=Path, default=None, help="Optional InverseDisplayNaturalnessNet checkpoint")
    ap.add_argument("--annotations", type=Path, nargs="+", required=True, help="One or more subset .jsonl files")
    ap.add_argument("--bench-root", type=Path, default=DATA_ROOT_DEFAULT / "benchmark" / "CameraLogBench")
    ap.add_argument("--out-dir", type=Path, default=DATA_ROOT_DEFAULT / "runs" / "eval_outputs")
    ap.add_argument("--model-name", default=None, help="Model identifier in official score tables")
    ap.add_argument("--frames", choices=["single", "k3"], default="k3")
    ap.add_argument("--rotations", type=int, default=2)
    ap.add_argument("--gbdt-weight", type=float, default=0.55)
    ap.add_argument("--nl-gbdt-weight", type=float, default=None, help="Optional separate GBDT weight for Not-Log gate")
    ap.add_argument("--fix-ensemble-weights", action="store_true", help="Keep --gbdt-weight fixed during threshold calibration")
    ap.add_argument("--not-log-threshold", type=float, default=None)
    ap.add_argument("--abstain-threshold", type=float, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--rep-cache",
        type=Path,
        default=None,
        help="Optional path to persist pure zero-semantic ClipRepresentation map across solver modes",
    )
    ap.add_argument(
        "--val-cache",
        type=Path,
        default=None,
        help="Optional synthetic val_cache.npz path to calibrate fused probabilities before blind benchmark evaluation",
    )
    ap.add_argument(
        "--inv-val-cache",
        type=Path,
        default=None,
        help="Optional synthetic inv_patches64_val.npz path for InverseDisplay calibration",
    )
    ap.add_argument(
        "--inv-patch-cache",
        type=Path,
        default=None,
        help="Optional pre-extracted benchmark patch cache (.pkl) for InverseDisplay",
    )
    ap.add_argument("--run-scorer", action="store_true", help="Invoke official cameralogbench.eval.score on outputs")
    args = ap.parse_args(argv)

    workers = max(1, min(args.workers, 16))
    out_dir = args.out_dir.resolve()
    gpu_ids = parse_monitor_gpu_ids()

    with managed_job(out_dir, f"infer_{args.mode}", num_workers=workers, monitor_gpu_ids=gpu_ids or None):
        gbdt = PhysicsGBDTSolver.load(args.gbdt_model) if args.mode in ("gbdt", "ensemble") else None
        inv_disp = None
        if args.mode == "inv_display" or (args.mode == "ensemble" and args.inv_display_model is not None):
            from cameralog_solver.models.inverse_display_net import InverseDisplaySolverBundle

            ckpt_inv = args.inv_display_model or (DATA_ROOT_DEFAULT / "runs" / "checkpoints_v2" / "inv_display_v1.pt")
            inv_disp = InverseDisplaySolverBundle.load(ckpt_inv, device=args.device)
        neural = (
            NeuralSolverBundle.load(args.neural_model, device=args.device)
            if (args.mode == "neural" or (args.mode == "ensemble" and inv_disp is None))
            else None
        )
        inv_patch_cache = (
            args.inv_patch_cache
            if args.inv_patch_cache is not None
            else (args.rep_cache.parent / f"bench_{args.frames}_inv_patches64.pkl" if args.rep_cache is not None else None)
        )
        predictor = UnifiedCameraLogPredictor(
            mode=args.mode,
            gbdt_solver=gbdt,
            neural_solver=neural,
            inv_display_solver=inv_disp,
            ensemble_gbdt_weight=args.gbdt_weight,
            ensemble_nl_gbdt_weight=args.nl_gbdt_weight,
            fix_ensemble_weights=args.fix_ensemble_weights,
            override_not_log_threshold=args.not_log_threshold,
            override_abstain_threshold=args.abstain_threshold,
            inv_patch_cache_path=inv_patch_cache,
            workers=workers,
        )
        if args.val_cache is not None and args.val_cache.is_file() and args.abstain_threshold is None:
            predictor.calibrate_on_synthetic_val(args.val_cache, inv_val_npz=args.inv_val_cache)
        mdl_name = args.model_name or f"picr-{args.mode}"

        shared_cache: Optional[dict[str, ClipRepresentation]] = None
        if args.rep_cache is not None:
            if args.rep_cache.is_file():
                with open(args.rep_cache, "rb") as cf:
                    shared_cache = pickle.load(cf)
                print(f"[infer] Loaded {len(shared_cache)} cached clip representations from {args.rep_cache}", flush=True)
            else:
                shared_cache = {}

        prev_cache_len = len(shared_cache) if shared_cache is not None else 0

        for ann_path in args.annotations:
            ann_path = ann_path.resolve()
            subset_stem = ann_path.stem
            res_jsonl = out_dir / f"{subset_stem}__{mdl_name}.jsonl"
            evaluate_annotations_to_jsonl(
                predictor=predictor,
                annotations_path=ann_path,
                bench_data_root=args.bench_root.resolve(),
                out_jsonl=res_jsonl,
                model_name=mdl_name,
                frames_mode=args.frames,
                rotations=args.rotations,
                workers=workers,
                shared_rep_cache=shared_cache,
            )
            if args.run_scorer:
                report_prefix = out_dir / f"{subset_stem}__{mdl_name}_report"
                rc = official_scorer.main(
                    [
                        "--annotations",
                        str(ann_path),
                        "--results",
                        str(res_jsonl),
                        "--report",
                        str(report_prefix),
                    ]
                )
                if rc != 0:
                    raise RuntimeError(f"Official scorer returned non-zero exit code {rc} for {res_jsonl}")

        if args.rep_cache is not None and shared_cache is not None and len(shared_cache) > prev_cache_len:
            args.rep_cache.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = args.rep_cache.with_suffix(".tmp.pkl")
            with open(tmp_p, "wb") as cf:
                pickle.dump(shared_cache, cf, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_p.replace(args.rep_cache)
            print(f"[infer] Saved {len(shared_cache)} cached clip representations -> {args.rep_cache}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
