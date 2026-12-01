"""Pillar A: Physics-informed CatBoost Candidate Scorer & Hierarchical Classifier.

Combines three complementary zero-semantic GBDT heads trained on balanced synthetic clips:
  1. `not_log_clf`: Binary CatBoost gate separating display-referred/graded `not_log` footage from raw Log.
  2. `cand_scorer`: Candidate-conditioned independent binary consistency scorer `P(valid_k | x_glob, x_cand_k)`.
     Evaluates each candidate curve *independently*, enabling principled, non-cheating abstention on
     `curve_absent` probes when all provided options yield low physical consistency.
  3. `multiclass_clf`: Joint 14-curve CatBoost classifier over flattened cross-candidate features for
     fine-grained tie-breaking among tightly clustered curves (e.g. S-Log3 vs D-Log, Apple Log vs Apple Log 2).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from cameralog_solver import ALL_TRAIN_CLASSES, CANDIDATE_CURVE_IDS, DATA_ROOT_DEFAULT
from cameralog_solver.resources import managed_job

NOT_LOG_IDX = ALL_TRAIN_CLASSES.index("not_log")  # 14
N_CURVES = len(CANDIDATE_CURVE_IDS)               # 14

_IDX_PURITY_P98 = 25
_IDX_SECTOR_REL = [27, 28, 29, 30, 31, 32, 33, 34]

V1_58_CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    "edge_collinear_med", "edge_collinear_p25", "edge_collinear_p75",
    "edge_collinear_dark", "edge_collinear_mid", "edge_collinear_bright",
    "edge_signed_bow_mean", "edge_signed_bow_abs",
    "nlf_affine_nrmse", "nlf_quad_curvature", "nlf_neg_slope_penalty", "nlf_decoded_skew_abs",
    "gamut_neg_lin_frac_1e3", "gamut_neg_lin_frac_1e2", "gamut_neg_lin_min",
    "gamut_imag_frac_1_00", "gamut_imag_frac_1_04",
    "gamut_purity_p50", "gamut_purity_p90", "gamut_purity_p98", "gamut_purity_p995",
    "gamut_sector_p95_0", "gamut_sector_p95_1", "gamut_sector_p95_2", "gamut_sector_p95_3",
    "gamut_sector_p95_4", "gamut_sector_p95_5", "gamut_sector_p95_6", "gamut_sector_p95_7",
    "black_delta_norm", "black_below_violation", "black_true_match_err", "black_video_levels_err",
    "expo_log_key_stops", "expo_abs_stops", "clip_code1_violation", "clip_ei_table_match", "slope_per_stop_norm",
    "edge_collinear_med__delta_min", "edge_collinear_med__zscore",
    "edge_signed_bow_abs__delta_min", "edge_signed_bow_abs__zscore",
    "nlf_affine_nrmse__delta_min", "nlf_affine_nrmse__zscore",
    "nlf_quad_curvature__delta_min", "nlf_quad_curvature__zscore",
    "nlf_decoded_skew_abs__delta_min", "nlf_decoded_skew_abs__zscore",
    "gamut_neg_lin_frac_1e3__delta_min", "gamut_neg_lin_frac_1e3__zscore",
    "gamut_imag_frac_1_00__delta_min", "gamut_imag_frac_1_00__zscore",
    "gamut_purity_p98__delta_min", "gamut_purity_p98__zscore",
    "black_below_violation__delta_min", "black_below_violation__zscore",
    "expo_abs_stops__delta_min", "expo_abs_stops__zscore",
)

V2_80_CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    "edge_collinear_med", "edge_collinear_p25", "edge_collinear_p75",
    "edge_collinear_toe", "edge_collinear_lowmid", "edge_collinear_mid", "edge_collinear_bright",
    "edge_toe_to_mid_ratio", "edge_signed_bow_mean", "edge_signed_bow_abs",
    "nlf_affine_nrmse", "nlf_quad_curvature", "nlf_neg_slope_penalty", "nlf_decoded_skew_abs",
    "noise_peak_knee_err", "noise_toe_slope", "has_linear_toe_flag",
    "gamut_neg_lin_frac_1e3", "gamut_neg_lin_frac_1e2", "gamut_neg_lin_min", "gamut_neg_ch_depth_p01",
    "gamut_imag_frac_1_00", "gamut_imag_frac_1_04",
    "gamut_purity_p50", "gamut_purity_p90", "gamut_purity_p98", "gamut_purity_p995",
    "gamut_sector_rel_0", "gamut_sector_rel_1", "gamut_sector_rel_2", "gamut_sector_rel_3",
    "gamut_sector_rel_4", "gamut_sector_rel_5", "gamut_sector_rel_6", "gamut_sector_rel_7",
    "uv_aspect_ratio", "uv_angle_sin", "uv_angle_cos", "uv_neutral_dist",
    "black_delta_norm", "black_below_violation", "black_true_match_err", "black_video_levels_err",
    "expo_log_key_stops", "expo_abs_stops", "clip_code1_violation", "clip_ei_table_match", "slope_per_stop_norm",
    "edge_collinear_med__delta_min", "edge_collinear_med__zscore",
    "edge_collinear_toe__delta_min", "edge_collinear_toe__zscore",
    "edge_toe_to_mid_ratio__delta_min", "edge_toe_to_mid_ratio__zscore",
    "edge_signed_bow_abs__delta_min", "edge_signed_bow_abs__zscore",
    "nlf_affine_nrmse__delta_min", "nlf_affine_nrmse__zscore",
    "nlf_quad_curvature__delta_min", "nlf_quad_curvature__zscore",
    "nlf_decoded_skew_abs__delta_min", "nlf_decoded_skew_abs__zscore",
    "noise_peak_knee_err__delta_min", "noise_peak_knee_err__zscore",
    "gamut_neg_lin_frac_1e3__delta_min", "gamut_neg_lin_frac_1e3__zscore",
    "gamut_neg_ch_depth_p01__delta_min", "gamut_neg_ch_depth_p01__zscore",
    "gamut_imag_frac_1_00__delta_min", "gamut_imag_frac_1_00__zscore",
    "gamut_purity_p98__delta_min", "gamut_purity_p98__zscore",
    "uv_aspect_ratio__delta_min", "uv_aspect_ratio__zscore",
    "uv_neutral_dist__delta_min", "uv_neutral_dist__zscore",
    "black_below_violation__delta_min", "black_below_violation__zscore",
    "expo_abs_stops__delta_min", "expo_abs_stops__zscore",
)
_V2_IDX_MAP: dict[str, int] = {n: i for i, n in enumerate(V2_80_CANDIDATE_FEATURE_NAMES)}


def project_cand_v2_to_v1_58(cand_feats: np.ndarray) -> np.ndarray:
    """Deterministically project `(N, 14, 80)` candidate features onto the canonical 58-feature subset."""
    if cand_feats.shape[2] == len(V1_58_CANDIDATE_FEATURE_NAMES):
        return cand_feats.astype(np.float32)
    if cand_feats.shape[2] != len(V2_80_CANDIDATE_FEATURE_NAMES):
        raise ValueError(f"Expected 58 or 80 candidate features, got {cand_feats.shape[2]}")
    n, k, _ = cand_feats.shape
    out = np.zeros((n, k, len(V1_58_CANDIDATE_FEATURE_NAMES)), dtype=np.float32)
    p98 = cand_feats[:, :, _V2_IDX_MAP["gamut_purity_p98"]]
    denom = np.maximum(p98, 0.05) + 0.05
    for j, name in enumerate(V1_58_CANDIDATE_FEATURE_NAMES):
        if name in _V2_IDX_MAP:
            out[:, :, j] = cand_feats[:, :, _V2_IDX_MAP[name]]
        elif name == "edge_collinear_dark":
            out[:, :, j] = 0.5 * (
                cand_feats[:, :, _V2_IDX_MAP["edge_collinear_toe"]]
                + cand_feats[:, :, _V2_IDX_MAP["edge_collinear_lowmid"]]
            )
        elif name.startswith("gamut_sector_p95_"):
            sec_i = name.split("_")[-1]
            out[:, :, j] = cand_feats[:, :, _V2_IDX_MAP[f"gamut_sector_rel_{sec_i}"]] * denom
    return out


def _append_abs_sector_p95(cand_feats: np.ndarray) -> np.ndarray:
    """Reconstruct and append absolute 8-sector gamut_sector_p95_0..7 from cached gamut_sector_rel & purity_p98."""
    p98 = cand_feats[:, :, _IDX_PURITY_P98 : _IDX_PURITY_P98 + 1]
    denom = np.maximum(p98, 0.05) + 0.05
    sec_abs = cand_feats[:, :, _IDX_SECTOR_REL] * denom
    return np.concatenate([cand_feats, sec_abs], axis=2).astype(np.float32)


def build_pairwise_candidate_table(
    global_feats: np.ndarray,
    cand_feats: np.ndarray,
    labels: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Expand `(N, 14, D_cand)` into strictly candidate-agnostic `(N * 14, D_cand)` rows (zero curve-ID one_hot)."""
    n, k, d_cand = cand_feats.shape
    assert k == N_CURVES
    X_pair = cand_feats.reshape(n * k, d_cand).astype(np.float32)

    if labels is None:
        return X_pair, None, None

    y_bin = np.zeros((n, k), dtype=np.int32)
    sample_weights = np.ones((n, k), dtype=np.float32)
    for i, lab in enumerate(labels):
        if 0 <= int(lab) < k:
            y_bin[i, int(lab)] = 1
            sample_weights[i, int(lab)] = float(k - 1)
        else:
            sample_weights[i, :] = 0.5
    return X_pair, y_bin.ravel(), sample_weights.ravel()


@dataclass
class GBDTPredictionBatch:
    not_log_prob: np.ndarray        # (N,) in [0, 1]
    cand_indep_probs: np.ndarray    # (N, 14) independent physical consistency score per curve in [0, 1]
    cand_joint_probs: np.ndarray    # (N, 14) joint softmax probability over the 14 curves (sums to 1)


class PhysicsGBDTSolver:
    """Self-contained Pillar-A GBDT ensemble with calibrated abstention thresholds."""

    def __init__(
        self,
        iterations: int = 900,
        depth: int = 6,
        learning_rate: float = 0.045,
        thread_count: int = 12,
        random_seed: int = 42,
        v1_style: bool = True,
        cand_subset: str = "v1_58",
    ) -> None:
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.thread_count = max(1, min(thread_count, 16))
        self.random_seed = random_seed
        self.v1_style = v1_style
        self.cand_subset = cand_subset if v1_style else "full"

        self.not_log_clf: Optional[CatBoostClassifier] = None
        self.cand_scorer: Optional[CatBoostClassifier] = None
        self.multiclass_clf: Optional[Any] = None
        self.joint_clf: Optional[CatBoostClassifier] = None
        self.curve_mu: Optional[np.ndarray] = None   # (14, D_cand) per-curve synthetic baseline mean
        self.curve_std: Optional[np.ndarray] = None  # (14, D_cand) per-curve synthetic baseline std

        # Thresholds calibrated purely on synthetic validation split (never benchmark data)
        self.not_log_threshold: float = 0.52
        self.abstain_score_threshold: float = 0.32
        self.joint_blend_alpha: float = 0.55

    def _fit_curve_baseline(self, train_cand: np.ndarray, train_labels: np.ndarray) -> None:
        """Compute per-curve synthetic baseline (mu_k, std_k) on ground-truth training clips only."""
        d_c = train_cand.shape[2]
        mu = np.zeros((N_CURVES, d_c), dtype=np.float32)
        sd = np.ones((N_CURVES, d_c), dtype=np.float32)
        all_log = train_cand[(train_labels >= 0) & (train_labels < N_CURVES)]
        g_mu = np.mean(all_log, axis=(0, 1)) if len(all_log) > 0 else np.zeros(d_c, dtype=np.float32)
        g_sd = np.std(all_log, axis=(0, 1)) + 1e-4 if len(all_log) > 0 else np.ones(d_c, dtype=np.float32)
        for k in range(N_CURVES):
            m = train_labels == k
            if int(np.sum(m)) >= 3:
                xk = train_cand[m, k, :]
                mu[k] = np.mean(xk, axis=0)
                sd[k] = np.maximum(np.std(xk, axis=0), 1e-4)
            else:
                mu[k] = g_mu
                sd[k] = np.maximum(g_sd, 1e-4)
        self.curve_mu = mu.astype(np.float32)
        self.curve_std = sd.astype(np.float32)

    def _build_calibrated_cand_table(
        self, global_feats: np.ndarray, cand_feats: np.ndarray, include_one_hot: bool = False
    ) -> np.ndarray:
        """Build `(N, 14, ...)` with absolute sector p95 + per-curve z-score calibration + global anchors."""
        cand_ext = _append_abs_sector_p95(cand_feats)
        n, k, _ = cand_ext.shape
        assert k == N_CURVES
        if self.curve_mu is not None and self.curve_std is not None and self.curve_mu.shape[1] == cand_ext.shape[2]:
            cand_z = np.clip((cand_ext - self.curve_mu[None, :, :]) / self.curve_std[None, :, :], -8.0, 8.0)
            cand_z_rel = cand_z - np.mean(cand_z, axis=1, keepdims=True)
        else:
            cand_z = np.zeros_like(cand_ext)
            cand_z_rel = np.zeros_like(cand_ext)
        glob_rep = np.repeat(global_feats[:, None, :], k, axis=1)
        parts = [cand_ext, cand_z, cand_z_rel, glob_rep]
        if include_one_hot:
            eye = np.broadcast_to(np.eye(k, dtype=np.float32)[None, :, :], (n, k, k))
            parts.append(eye)
        return np.concatenate(parts, axis=2).astype(np.float32)

    @staticmethod
    def _build_not_log_features(global_feats: np.ndarray, cand_feats: np.ndarray) -> np.ndarray:
        # Summarize best/median physical consistency across the 14 Log candidates + global distribution
        c_min = np.min(cand_feats, axis=1)
        c_med = np.median(cand_feats, axis=1)
        c_max = np.max(cand_feats, axis=1)
        return np.concatenate([global_feats, c_min, c_med, c_max], axis=1).astype(np.float32)

    @staticmethod
    def _build_joint_features(global_feats: np.ndarray, cand_feats: np.ndarray) -> np.ndarray:
        n = global_feats.shape[0]
        return np.concatenate([global_feats, cand_feats.reshape(n, -1)], axis=1).astype(np.float32)

    @staticmethod
    def _build_v1_pair_table(global_feats: np.ndarray, cand_feats: np.ndarray) -> np.ndarray:
        """Legacy v1 pair features `(N, 14, 14 + D_cand + D_glob)` = `[one_hot, cand, glob]`."""
        n, k, _ = cand_feats.shape
        glob_rep = np.repeat(global_feats[:, None, :], k, axis=1)
        eye = np.broadcast_to(np.eye(k, dtype=np.float32)[None, :, :], (n, k, k))
        return np.concatenate([eye, cand_feats, glob_rep], axis=2).astype(np.float32)

    def _is_v1_checkpoint(self) -> bool:
        return bool(getattr(self, "v1_style", False)) or (
            getattr(self, "curve_mu", None) is None and isinstance(self.multiclass_clf, CatBoostClassifier)
        )

    def _prepare_cand_features(self, global_feats: np.ndarray, cand_feats: np.ndarray) -> np.ndarray:
        """Align candidate feature dimensionality (58 vs 80) for training or legacy/v1 inference."""
        subset = getattr(self, "cand_subset", None)
        if subset == "v1_58":
            return project_cand_v2_to_v1_58(cand_feats)
        if subset is None and self._is_v1_checkpoint() and self.cand_scorer is not None:
            expected_pair_dim = len(getattr(self.cand_scorer, "feature_names_", []))
            if expected_pair_dim == N_CURVES + len(V1_58_CANDIDATE_FEATURE_NAMES) + global_feats.shape[1]:
                return project_cand_v2_to_v1_58(cand_feats)
        return cand_feats.astype(np.float32)

    def fit(
        self,
        train_glob: np.ndarray,
        train_cand: np.ndarray,
        train_labels: np.ndarray,
        val_glob: Optional[np.ndarray] = None,
        val_cand: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
    ) -> dict[str, float]:
        train_cand = self._prepare_cand_features(train_glob, train_cand)
        if val_glob is not None and val_cand is not None:
            val_cand = self._prepare_cand_features(val_glob, val_cand)

        if getattr(self, "v1_style", False):
            # Exact v1 architecture: Not-Log gate + v1 pair scorer + pure MultiClass Classifier (depth=6, no Ranker dilution)
            X_nl_tr = self._build_not_log_features(train_glob, train_cand)
            y_nl_tr = (train_labels == NOT_LOG_IDX).astype(np.int32)
            n_pos = max(1, int(y_nl_tr.sum()))
            n_neg = max(1, len(y_nl_tr) - n_pos)
            self.not_log_clf = CatBoostClassifier(
                iterations=self.iterations,
                depth=self.depth,
                learning_rate=self.learning_rate,
                loss_function="Logloss",
                scale_pos_weight=float(n_neg / n_pos),
                thread_count=self.thread_count,
                random_seed=self.random_seed,
                verbose=False,
            )
            if val_glob is not None and val_cand is not None and val_labels is not None:
                X_nl_va = self._build_not_log_features(val_glob, val_cand)
                y_nl_va = (val_labels == NOT_LOG_IDX).astype(np.int32)
                self.not_log_clf.fit(X_nl_tr, y_nl_tr, eval_set=(X_nl_va, y_nl_va), early_stopping_rounds=100, verbose=False)
            else:
                self.not_log_clf.fit(X_nl_tr, y_nl_tr, verbose=False)

            tr_pair_v1 = self._build_v1_pair_table(train_glob, train_cand)
            X_pair_tr, y_pair_tr, w_pair_tr = build_pairwise_candidate_table(train_glob, tr_pair_v1, train_labels)
            self.cand_scorer = CatBoostClassifier(
                iterations=self.iterations,
                depth=self.depth,
                learning_rate=self.learning_rate,
                loss_function="Logloss",
                thread_count=self.thread_count,
                random_seed=self.random_seed + 1,
                verbose=False,
            )
            if val_glob is not None and val_cand is not None and val_labels is not None:
                va_pair_v1 = self._build_v1_pair_table(val_glob, val_cand)
                X_pair_va, y_pair_va, _ = build_pairwise_candidate_table(val_glob, va_pair_v1, val_labels)
                self.cand_scorer.fit(
                    X_pair_tr, y_pair_tr, sample_weight=w_pair_tr, eval_set=(X_pair_va, y_pair_va), early_stopping_rounds=100, verbose=False
                )
            else:
                self.cand_scorer.fit(X_pair_tr, y_pair_tr, sample_weight=w_pair_tr, verbose=False)

            log_mask_tr = (train_labels >= 0) & (train_labels < N_CURVES)
            if int(np.sum(log_mask_tr)) >= 4 and len(np.unique(train_labels[log_mask_tr])) >= 2:
                X_mc_tr = self._build_joint_features(train_glob[log_mask_tr], train_cand[log_mask_tr])
                y_mc_tr = train_labels[log_mask_tr].astype(np.int32)
                self.multiclass_clf = CatBoostClassifier(
                    iterations=self.iterations,
                    depth=self.depth,
                    learning_rate=self.learning_rate,
                    loss_function="MultiClass",
                    auto_class_weights="Balanced",
                    thread_count=self.thread_count,
                    random_seed=self.random_seed + 2,
                    verbose=False,
                )
                if val_glob is not None and val_cand is not None and val_labels is not None:
                    m_va = (val_labels >= 0) & (val_labels < N_CURVES)
                    if int(np.sum(m_va)) >= 2 and set(np.unique(val_labels[m_va]).tolist()).issubset(set(np.unique(y_mc_tr).tolist())):
                        X_mc_va = self._build_joint_features(val_glob[m_va], val_cand[m_va])
                        y_mc_va = val_labels[m_va].astype(np.int32)
                        self.multiclass_clf.fit(
                            X_mc_tr, y_mc_tr, eval_set=(X_mc_va, y_mc_va), early_stopping_rounds=100, verbose=False
                        )
                    else:
                        self.multiclass_clf.fit(X_mc_tr, y_mc_tr, verbose=False)
                else:
                    self.multiclass_clf.fit(X_mc_tr, y_mc_tr, verbose=False)

            if val_glob is not None and val_cand is not None and val_labels is not None and len(val_labels) >= 5:
                return self.calibrate_thresholds(val_glob, val_cand, val_labels)
            return {}

        # 0. Fit per-curve synthetic baseline (mu_k, std_k) on training Log clips (with abs sector p95)
        train_cand_ext = _append_abs_sector_p95(train_cand)
        self._fit_curve_baseline(train_cand_ext, train_labels)
        train_cal_oh = self._build_calibrated_cand_table(train_glob, train_cand, include_one_hot=True)
        train_cal = self._build_calibrated_cand_table(train_glob, train_cand, include_one_hot=False)
        val_cal_oh = (
            self._build_calibrated_cand_table(val_glob, val_cand, include_one_hot=True)
            if (val_glob is not None and val_cand is not None)
            else None
        )
        val_cal = (
            self._build_calibrated_cand_table(val_glob, val_cand, include_one_hot=False)
            if (val_glob is not None and val_cand is not None)
            else None
        )

        # 1. Fit Not-Log binary gate
        X_nl_tr = self._build_not_log_features(train_glob, train_cand)
        y_nl_tr = (train_labels == NOT_LOG_IDX).astype(np.int32)
        n_pos = max(1, int(y_nl_tr.sum()))
        n_neg = max(1, len(y_nl_tr) - n_pos)
        self.not_log_clf = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            loss_function="Logloss",
            scale_pos_weight=float(n_neg / n_pos),
            thread_count=self.thread_count,
            random_seed=self.random_seed,
            verbose=200,
        )
        if val_glob is not None and val_cand is not None and val_labels is not None:
            X_nl_va = self._build_not_log_features(val_glob, val_cand)
            y_nl_va = (val_labels == NOT_LOG_IDX).astype(np.int32)
            self.not_log_clf.fit(X_nl_tr, y_nl_tr, eval_set=(X_nl_va, y_nl_va), early_stopping_rounds=100, verbose=False)
        else:
            self.not_log_clf.fit(X_nl_tr, y_nl_tr, verbose=False)

        # 2. Fit Candidate-Conditioned Independent Consistency Scorer (with abs sector p95 + curve z-score + one_hot)
        X_pair_tr, y_pair_tr, w_pair_tr = build_pairwise_candidate_table(train_glob, train_cal_oh, train_labels)
        self.cand_scorer = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            loss_function="Logloss",
            thread_count=self.thread_count,
            random_seed=self.random_seed + 1,
            verbose=False,
        )
        if val_glob is not None and val_cal_oh is not None and val_labels is not None:
            X_pair_va, y_pair_va, _ = build_pairwise_candidate_table(val_glob, val_cal_oh, val_labels)
            self.cand_scorer.fit(
                X_pair_tr,
                y_pair_tr,
                sample_weight=w_pair_tr,
                eval_set=(X_pair_va, y_pair_va),
                early_stopping_rounds=100,
                verbose=False,
            )
        else:
            self.cand_scorer.fit(X_pair_tr, y_pair_tr, sample_weight=w_pair_tr, verbose=False)

        # 3. Fit Shared-Weight Listwise QuerySoftMax Ranker (curve-calibrated + global anchors, zero curve-ID one_hot)
        log_mask_tr = (train_labels >= 0) & (train_labels < N_CURVES)
        if int(np.sum(log_mask_tr)) >= 4:
            tr_c = train_cal[log_mask_tr]
            tr_y = train_labels[log_mask_tr].astype(np.int32)
            n_tr = tr_c.shape[0]
            X_rk_tr = tr_c.reshape(n_tr * N_CURVES, -1).astype(np.float32)
            y_rk_tr = np.zeros((n_tr, N_CURVES), dtype=np.float32)
            y_rk_tr[np.arange(n_tr), tr_y] = 1.0
            g_tr = np.repeat(np.arange(n_tr, dtype=np.int32), N_CURVES)
            pool_tr = Pool(data=X_rk_tr, label=y_rk_tr.ravel(), group_id=g_tr)

            self.multiclass_clf = CatBoostRanker(
                iterations=self.iterations,
                depth=min(self.depth, 6),
                learning_rate=self.learning_rate,
                loss_function="QuerySoftMax",
                thread_count=self.thread_count,
                random_seed=self.random_seed + 2,
                verbose=False,
            )
            if val_glob is not None and val_cal is not None and val_labels is not None:
                m_va = (val_labels >= 0) & (val_labels < N_CURVES)
                if int(np.sum(m_va)) >= 2:
                    va_c = val_cal[m_va]
                    va_y = val_labels[m_va].astype(np.int32)
                    n_va = va_c.shape[0]
                    X_rk_va = va_c.reshape(n_va * N_CURVES, -1).astype(np.float32)
                    y_rk_va = np.zeros((n_va, N_CURVES), dtype=np.float32)
                    y_rk_va[np.arange(n_va), va_y] = 1.0
                    g_va = np.repeat(np.arange(n_va, dtype=np.int32), N_CURVES)
                    pool_va = Pool(data=X_rk_va, label=y_rk_va.ravel(), group_id=g_va)
                    self.multiclass_clf.fit(pool_tr, eval_set=pool_va, early_stopping_rounds=100, verbose=False)
                else:
                    self.multiclass_clf.fit(pool_tr, verbose=False)
            else:
                self.multiclass_clf.fit(pool_tr, verbose=False)

        # 4. Fit Joint 14-Curve MultiClass Classifier over cross-candidate features (with abs sector p95) + global anchors
        if int(np.sum(log_mask_tr)) >= 4 and len(np.unique(train_labels[log_mask_tr])) >= 2:
            tr_c_raw = train_cand_ext[log_mask_tr]
            X_mc_tr = self._build_joint_features(train_glob[log_mask_tr], tr_c_raw)
            y_mc_tr = train_labels[log_mask_tr].astype(np.int32)
            self.joint_clf = CatBoostClassifier(
                iterations=self.iterations,
                depth=min(self.depth, 5),
                learning_rate=self.learning_rate,
                loss_function="MultiClass",
                auto_class_weights="Balanced",
                thread_count=self.thread_count,
                random_seed=self.random_seed + 3,
                verbose=False,
            )
            if val_glob is not None and val_cand is not None and val_labels is not None:
                m_va = (val_labels >= 0) & (val_labels < N_CURVES)
                if int(np.sum(m_va)) >= 2 and set(np.unique(val_labels[m_va]).tolist()).issubset(set(np.unique(y_mc_tr).tolist())):
                    va_c_raw = _append_abs_sector_p95(val_cand[m_va])
                    X_mc_va = self._build_joint_features(val_glob[m_va], va_c_raw)
                    y_mc_va = val_labels[m_va].astype(np.int32)
                    self.joint_clf.fit(
                        X_mc_tr, y_mc_tr, eval_set=(X_mc_va, y_mc_va), early_stopping_rounds=100, verbose=False
                    )
                else:
                    self.joint_clf.fit(X_mc_tr, y_mc_tr, verbose=False)
            else:
                self.joint_clf.fit(X_mc_tr, y_mc_tr, verbose=False)

        metrics: dict[str, float] = {}
        if val_glob is not None and val_cand is not None and val_labels is not None and len(val_labels) >= 5:
            metrics = self.calibrate_thresholds(val_glob, val_cand, val_labels)
        return metrics

    def predict_batch(self, global_feats: np.ndarray, cand_feats: np.ndarray) -> GBDTPredictionBatch:
        assert self.not_log_clf is not None and self.cand_scorer is not None
        cand_feats = self._prepare_cand_features(global_feats, cand_feats)
        n = global_feats.shape[0]
        X_nl = self._build_not_log_features(global_feats, cand_feats)
        nl_prob = self.not_log_clf.predict_proba(X_nl)[:, 1].astype(np.float32)

        if self._is_v1_checkpoint():
            v1_pair = self._build_v1_pair_table(global_feats, cand_feats)
            X_pair_v1, _, _ = build_pairwise_candidate_table(global_feats, v1_pair, labels=None)
            indep_probs = self.cand_scorer.predict_proba(X_pair_v1)[:, 1].reshape(n, N_CURVES).astype(np.float32)

            if self.multiclass_clf is not None:
                X_mc = self._build_joint_features(global_feats, cand_feats)
                raw_mc = self.multiclass_clf.predict_proba(X_mc).astype(np.float32)
                mc_full = np.zeros((n, N_CURVES), dtype=np.float32)
                for col_i, cls_id in enumerate(self.multiclass_clf.classes_):
                    cid = int(cls_id)
                    if 0 <= cid < N_CURVES:
                        mc_full[:, cid] = raw_mc[:, col_i]
                joint_probs = mc_full / (mc_full.sum(axis=1, keepdims=True) + 1e-8)
            else:
                joint_probs = indep_probs / (indep_probs.sum(axis=1, keepdims=True) + 1e-8)
            return GBDTPredictionBatch(
                not_log_prob=nl_prob,
                cand_indep_probs=indep_probs,
                cand_joint_probs=joint_probs.astype(np.float32),
            )

        cal_cand_oh = self._build_calibrated_cand_table(global_feats, cand_feats, include_one_hot=True)
        X_pair_oh, _, _ = build_pairwise_candidate_table(global_feats, cal_cand_oh, labels=None)
        indep_probs = self.cand_scorer.predict_proba(X_pair_oh)[:, 1].reshape(n, N_CURVES).astype(np.float32)

        ranker_probs: Optional[np.ndarray] = None
        if self.multiclass_clf is not None:
            cal_cand = self._build_calibrated_cand_table(global_feats, cand_feats, include_one_hot=False)
            X_pair, _, _ = build_pairwise_candidate_table(global_feats, cal_cand, labels=None)
            raw_logits = self.multiclass_clf.predict(X_pair).reshape(n, N_CURVES).astype(np.float64)
            shifted = raw_logits - np.max(raw_logits, axis=1, keepdims=True)
            exp_l = np.exp(shifted)
            ranker_probs = (exp_l / np.sum(exp_l, axis=1, keepdims=True)).astype(np.float32)

        mc_probs: Optional[np.ndarray] = None
        if getattr(self, "joint_clf", None) is not None:
            c_ext = _append_abs_sector_p95(cand_feats)
            X_mc = self._build_joint_features(global_feats, c_ext)
            raw_mc = self.joint_clf.predict_proba(X_mc).astype(np.float32)
            mc_full = np.zeros((n, N_CURVES), dtype=np.float32)
            for col_i, cls_id in enumerate(self.joint_clf.classes_):
                cid = int(cls_id)
                if 0 <= cid < N_CURVES:
                    mc_full[:, cid] = raw_mc[:, col_i]
            mc_full = mc_full / (mc_full.sum(axis=1, keepdims=True) + 1e-8)
            mc_probs = mc_full

        if ranker_probs is not None and mc_probs is not None:
            joint_probs = (0.35 * ranker_probs + 0.65 * mc_probs).astype(np.float32)
        elif mc_probs is not None:
            joint_probs = mc_probs
        elif ranker_probs is not None:
            joint_probs = ranker_probs
        else:
            s = indep_probs.sum(axis=1, keepdims=True) + 1e-8
            joint_probs = indep_probs / s

        return GBDTPredictionBatch(
            not_log_prob=nl_prob,
            cand_indep_probs=indep_probs,
            cand_joint_probs=joint_probs,
        )

    def ranking_curve_scores(self, batch: GBDTPredictionBatch) -> np.ndarray:
        """Return `(N, 14)` ranking scores; v1 preserves pairwise+multiclass synergy (`combined_curve_scores`)."""
        if self._is_v1_checkpoint():
            return self.combined_curve_scores(batch)
        return batch.cand_joint_probs.astype(np.float32)

    def combined_curve_scores(self, batch: GBDTPredictionBatch) -> np.ndarray:
        """Compute calibrated `(N, 14)` curve plausibility score in [0, 1] combining independent & joint heads."""
        a = self.joint_blend_alpha
        joint_scaled = np.clip(batch.cand_joint_probs * 2.2, 0.0, 1.0)
        return ((1.0 - a) * batch.cand_indep_probs + a * np.sqrt(batch.cand_indep_probs * joint_scaled + 1e-8)).astype(
            np.float32
        )

    def calibrate_thresholds(
        self,
        val_glob: np.ndarray,
        val_cand: np.ndarray,
        val_labels: np.ndarray,
    ) -> dict[str, float]:
        """Grid-search `not_log_threshold` and decoupled `abstain_score_threshold` on synthetic validation set."""
        batch = self.predict_batch(val_glob, val_cand)
        is_nl = val_labels == NOT_LOG_IDX
        if np.any(is_nl) and np.any(~is_nl):
            best_nl_t, best_f1 = 0.52, -1.0
            for t in np.linspace(0.30, 0.75, 19):
                pred_nl = batch.not_log_prob >= t
                tp = float(np.sum(pred_nl & is_nl))
                fp = float(np.sum(pred_nl & (~is_nl)))
                fn = float(np.sum((~pred_nl) & is_nl))
                f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-6)
                if f1 > best_f1:
                    best_f1, best_nl_t = f1, float(t)
            self.not_log_threshold = best_nl_t

        log_mask = (val_labels >= 0) & (val_labels < N_CURVES)
        rank_scores = self.ranking_curve_scores(batch)
        indep_scores = batch.cand_indep_probs
        val_acc_curve = 0.0
        val_abstain_absent = 0.0
        val_dual = 0.0
        val_false_abstain = 0.0
        if np.any(log_mask):
            r_log = rank_scores[log_mask]
            i_log = indep_scores[log_mask]
            y_log = val_labels[log_mask]
            n_l = len(y_log)
            arg_present = np.argmax(r_log, axis=1)
            max_ind_present = np.max(i_log, axis=1)
            # Simulated curve_absent probe: remove gold option, check if remaining candidates all fail indep gate
            i_masked = i_log.copy()
            i_masked[np.arange(n_l), y_log] = -1.0
            max_ind_absent = np.max(i_masked, axis=1)

            best_tau, best_obj = 0.15, -1e9
            best_feasible = False
            for tau in np.linspace(0.05, 0.55, 51):
                false_abstain = float(np.mean(max_ind_present < tau))
                feasible = false_abstain <= 0.025
                reg_ok = (max_ind_present >= tau) & (arg_present == y_log)
                abs_ok = max_ind_absent < tau
                dual = float(np.mean(reg_ok & abs_ok))
                reg_acc = float(np.mean(reg_ok))
                obj = 0.80 * reg_acc + 0.30 * dual - 0.50 * false_abstain
                if (feasible and not best_feasible) or (feasible == best_feasible and obj > best_obj):
                    best_feasible = feasible
                    best_obj = obj
                    best_tau = float(tau)
                    val_acc_curve = reg_acc
                    val_abstain_absent = float(np.mean(abs_ok))
                    val_dual = dual
                    val_false_abstain = false_abstain
            self.abstain_score_threshold = best_tau

        return {
            "val_curve_acc": round(val_acc_curve, 4),
            "val_false_abstain": round(val_false_abstain, 4),
            "val_probe_abstain": round(val_abstain_absent, 4),
            "val_dual": round(val_dual, 4),
            "not_log_threshold": round(self.not_log_threshold, 4),
            "abstain_score_threshold": round(self.abstain_score_threshold, 4),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: Path) -> "PhysicsGBDTSolver":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected PhysicsGBDTSolver in {path}, got {type(obj)}")
        return obj


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DATA_ROOT_DEFAULT / "features_cache")
    ap.add_argument("--out-model", type=Path, default=DATA_ROOT_DEFAULT / "runs" / "checkpoints" / "gbdt_solver.pkl")
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.045)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--v1-style", dest="v1_style", action="store_true", default=True, help="Use optimal v1 pure classifier architecture (default)")
    ap.add_argument("--ranker-style", dest="v1_style", action="store_false", help="Exploratory: use QuerySoftMax CatBoostRanker + curve_mu z-score")
    ap.add_argument("--cand-subset", choices=["v1_58", "full"], default="v1_58", help="Candidate feature set ('v1_58' optimal default or 'full' 80f)")
    args = ap.parse_args(argv)

    workers = max(1, min(args.workers, 16))
    out_model = args.out_model.resolve()

    with managed_job(out_model.parent, "train_gbdt_ranker", num_workers=workers):
        tr = np.load(args.cache_dir / "train_cache.npz")
        va_path = args.cache_dir / "val_cache.npz"
        va = np.load(va_path) if va_path.is_file() else None

        solver = PhysicsGBDTSolver(
            iterations=args.iterations,
            depth=args.depth,
            learning_rate=args.lr,
            thread_count=workers,
            v1_style=args.v1_style,
            cand_subset=args.cand_subset,
        )
        metrics = solver.fit(
            train_glob=tr["global_features"],
            train_cand=tr["candidate_features"],
            train_labels=tr["labels"],
            val_glob=va["global_features"] if va is not None else None,
            val_cand=va["candidate_features"] if va is not None else None,
            val_labels=va["labels"] if va is not None else None,
        )
        solver.save(out_model)
        meta_path = out_model.with_suffix(".metrics.json")
        meta_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"[gbdt] Saved model -> {out_model} | metrics: {metrics}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
