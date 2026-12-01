"""Offline unit & integration tests verifying zero-semantic invariances, ProRes ISP loop,
and end-to-end closed-loop compatibility with official `cameralogbench.eval.score`.

Runs purely on CPU in a few seconds with zero GPU allocation and zero network calls.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import cameralogbench
import cv2
import numpy as np
import pytest
import torch
from cameralogbench import curves
from cameralogbench.eval import score as official_scorer

from cameralog_solver import ALL_TRAIN_CLASSES, CANDIDATE_CURVE_IDS
from cameralog_solver.data.isp_prores_synth import synthesize_clip_from_xyz
from cameralog_solver.features.cache_builder import build_cache_for_split
from cameralog_solver.features.physics_extractor import (
    compute_3d_rgb_histogram,
    extract_clip_representation_from_arrays,
    load_frames_rgb_cv10,
)
from cameralog_solver.models.ensemble_infer import (
    UnifiedCameraLogPredictor,
    evaluate_annotations_to_jsonl,
)
from cameralog_solver.models.gbdt_ranker import PhysicsGBDTSolver
from cameralog_solver.models.neural_set_hist import NeuralSolverBundle, train_neural_solver


def _resolve_mini_fixture_root(tmp_path: Path) -> Path:
    """Locate CameraLogBench mini fixtures if available locally, else synthesize an equivalent mini fixture."""
    env_dir = os.environ.get("CAMERALOGBENCH_MINI_FIXTURES")
    if env_dir and (Path(env_dir) / "annotations" / "real.jsonl").is_file():
        return Path(env_dir)
    pkg_candidate = Path(cameralogbench.__file__).resolve().parents[1] / "tests" / "fixtures" / "mini"
    if (pkg_candidate / "annotations" / "real.jsonl").is_file():
        return pkg_candidate

    root = tmp_path / "mini_bench_fixture"
    ann_dir = root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    xyz_r = _make_synthetic_xyz_scene(96, 144, seed=101)
    bgr_r, _ = synthesize_clip_from_xyz(xyz_r, "sony_slog3", rng, use_prores_codec=False, use_bayer_isp=False)
    r_dir = root / "frames" / "real" / "R0001"
    r_dir.mkdir(parents=True, exist_ok=True)
    for pos, img in zip(("p25", "p50", "p75"), bgr_r):
        cv2.imwrite(str(r_dir / f"{pos}.webp"), img, [cv2.IMWRITE_WEBP_QUALITY, 101])

    xyz_s = _make_synthetic_xyz_scene(96, 144, seed=202)
    bgr_s, _ = synthesize_clip_from_xyz(xyz_s, "arri_logc4", rng, use_prores_codec=False, use_bayer_isp=False)
    s_dir = root / "frames" / "synth_chart" / "S0001"
    s_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(s_dir / "frame.webp"), bgr_s[1], [cv2.IMWRITE_WEBP_QUALITY, 101])

    opts_all = list(CANDIDATE_CURVE_IDS) + ["dji_dlogm", "not_log", "undetermined"]
    real_rows = [
        {
            "item_id": "R0001__curve",
            "clip_id": "R0001",
            "task": "curve",
            "input": {
                "image_webp": "frames/real/R0001/p50.webp",
                "frames_webp": [
                    "frames/real/R0001/p25.webp",
                    "frames/real/R0001/p50.webp",
                    "frames/real/R0001/p75.webp",
                ],
                "frame_positions": ["p25", "p50", "p75"],
            },
            "options": opts_all,
            "gold": {
                "primary": "sony_slog3",
                "accept": ["sony_slog3"],
                "brand": "sony",
                "gamut_id": "sony_sgamut3cine",
                "camera_model": "Sony FX3",
            },
            "twin_of": None,
            "meta": {"subset": "real", "source_class": "R-main"},
        },
        {
            "item_id": "R0001__camera",
            "clip_id": "R0001",
            "task": "camera",
            "input": {
                "image_webp": "frames/real/R0001/p50.webp",
                "frames_webp": [
                    "frames/real/R0001/p25.webp",
                    "frames/real/R0001/p50.webp",
                    "frames/real/R0001/p75.webp",
                ],
                "frame_positions": ["p25", "p50", "p75"],
            },
            "options": ["arri", "sony", "dji", "red", "canon", "bmd", "apple", "fujifilm", "nikon", "kinefinity", "undetermined"],
            "gold": {
                "primary": "sony",
                "accept": ["sony"],
                "brand": "sony",
                "gamut_id": None,
                "camera_model": "Sony FX3",
            },
            "twin_of": None,
            "meta": {"subset": "real", "source_class": "R-main"},
        },
        {
            "item_id": "R0001__curve_absent",
            "clip_id": "R0001",
            "task": "curve_absent",
            "input": {
                "image_webp": "frames/real/R0001/p50.webp",
                "frames_webp": [
                    "frames/real/R0001/p25.webp",
                    "frames/real/R0001/p50.webp",
                    "frames/real/R0001/p75.webp",
                ],
                "frame_positions": ["p25", "p50", "p75"],
            },
            "options": [o for o in opts_all if o != "sony_slog3"],
            "gold": {
                "primary": "undetermined",
                "accept": ["undetermined"],
                "brand": None,
                "gamut_id": None,
                "camera_model": None,
            },
            "twin_of": "R0001__curve",
            "meta": {"subset": "real", "source_class": "R-absent"},
        },
    ]
    (ann_dir / "real.jsonl").write_text("\n".join(json.dumps(x) for x in real_rows) + "\n", encoding="utf-8")

    synth_row = {
        "item_id": "S0001__curve",
        "clip_id": "S0001",
        "task": "curve",
        "input": {"image_webp": "frames/synth_chart/S0001/frame.webp"},
        "options": opts_all,
        "gold": {
            "primary": "arri_logc4",
            "accept": ["arri_logc4"],
            "brand": "arri",
            "gamut_id": "arri_awg4",
            "camera_model": None,
        },
        "twin_of": None,
        "meta": {"subset": "synth_chart", "source_class": "S-chart"},
    }
    (ann_dir / "synth_chart.jsonl").write_text(json.dumps(synth_row) + "\n", encoding="utf-8")
    return root


def _make_synthetic_xyz_scene(h: int = 128, w: int = 192, seed: int = 7) -> list[np.ndarray]:
    """Create a 3-frame scene-linear CIE XYZ (D65) test scene with sharp bi-color edges, smooth ramps, and highlights."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    rec709_to_xyz = curves.gamut_to_xyz("rec709").astype(np.float32)
    frames = []
    for k in range(3):
        shift = 0.03 * k
        # Wide dynamic range linear RGB from deep shadow (0.002) to bright highlight (4.5)
        ramp = 0.002 * ((4.5 / 0.002) ** np.clip(xx + shift, 0.0, 1.0))
        r = ramp * (0.6 + 0.8 * (yy > 0.5).astype(np.float32))
        g = ramp * 1.0
        b = ramp * (1.3 - 0.6 * (yy > 0.5).astype(np.float32))
        # Smooth anti-aliased edge transition band around yy == 0.5
        alpha = np.clip((yy - 0.47) / 0.06, 0.0, 1.0)
        c1 = np.stack([ramp * 1.4, ramp * 0.7, ramp * 0.3], axis=-1)
        c2 = np.stack([ramp * 0.3, ramp * 0.9, ramp * 1.5], axis=-1)
        rgb_lin = (1.0 - alpha[..., None]) * c1 + alpha[..., None] * c2
        # Add subtle spatial variation
        rgb_lin *= (1.0 + 0.01 * rng.standard_normal(rgb_lin.shape).astype(np.float32))
        rgb_lin = np.maximum(rgb_lin, 0.0005)
        xyz = (rgb_lin.reshape(-1, 3) @ rec709_to_xyz.T).reshape(h, w, 3).astype(np.float32)
        frames.append(xyz)
    return frames


def test_hist3d_exact_pixel_permutation_invariance(tmp_path: Path) -> None:
    """Shuffling every pixel's (x, y) location across the entire image leaves the 3D RGB histogram 100% unchanged."""
    mini_root = _resolve_mini_fixture_root(tmp_path)
    sample_webp = mini_root / "frames" / "real" / "R0001" / "p50.webp"
    assert sample_webp.is_file()
    frames = load_frames_rgb_cv10([sample_webp])
    orig = frames[0]
    h, w, _ = orig.shape

    rng = np.random.default_rng(12345)
    perm = rng.permutation(h * w)
    scrambled = orig.reshape(-1, 3)[perm].reshape(h, w, 3)

    h_orig = compute_3d_rgb_histogram([orig])
    h_scram = compute_3d_rgb_histogram([scrambled])
    np.testing.assert_allclose(h_orig, h_scram, rtol=1e-6, atol=1e-6)


def test_dihedral_flip_frame_order_and_pointnet_token_permutation_invariance() -> None:
    """Flipping/transposing images (multiples of 8 px) and permuting token sets preserve zero-semantic outputs."""
    xyz = _make_synthetic_xyz_scene(128, 128, seed=11)
    rng = np.random.default_rng(99)
    bgr_frames, _ = synthesize_clip_from_xyz(xyz, "sony_slog3", rng, use_prores_codec=False, use_bayer_isp=False)
    cv10_frames = [f[..., ::-1].astype(np.float32) * (1023.0 / 255.0) for f in bgr_frames]

    # Flip horizontally, flip vertically, transpose 90 deg, and reverse temporal frame order [p75, p50, p25]
    transformed_frames = [
        np.ascontiguousarray(np.transpose(f[::-1, ::-1, :], (1, 0, 2)))
        for f in reversed(cv10_frames)
    ]

    rep_a = extract_clip_representation_from_arrays(cv10_frames)
    rep_b = extract_clip_representation_from_arrays(transformed_frames)

    np.testing.assert_allclose(rep_a.hist3d_log, rep_b.hist3d_log, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rep_a.global_features, rep_b.global_features, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rep_a.candidate_features, rep_b.candidate_features, rtol=1e-4, atol=1e-4)

    # Verify Neural PointNet branch is strictly invariant to arbitrary row permutation of patch & edge tokens
    from cameralog_solver.models.neural_set_hist import ZeroSemanticPICRNet

    torch.manual_seed(0)
    net = ZeroSemanticPICRNet(
        d_glob=len(rep_a.global_feature_names),
        d_cand=len(rep_a.candidate_feature_names),
    ).eval()

    h_t = torch.from_numpy(rep_a.hist3d_log[None])
    f_t = torch.from_numpy(rep_a.flat_patch_tokens[None])
    e_t = torch.from_numpy(rep_a.edge_triplet_tokens[None])
    g_t = torch.from_numpy(rep_a.global_features[None])
    c_t = torch.from_numpy(rep_a.candidate_features[None])

    p_flat = torch.randperm(f_t.shape[1])
    p_edge = torch.randperm(e_t.shape[1])
    with torch.no_grad():
        cls1, ind1 = net(h_t, f_t, e_t, g_t, c_t)
        cls2, ind2 = net(h_t, f_t[:, p_flat, :], e_t[:, p_edge, :], g_t, c_t)

    torch.testing.assert_close(cls1, cls2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ind1, ind2, rtol=1e-5, atol=1e-5)


def test_physics_edge_collinearity_favors_true_curve() -> None:
    """Clean bi-color linear blending edge decoded by its true inverse curve has near-zero 3D collinearity error."""
    h, w = 96, 128
    xx = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    # Smooth horizontal bi-color transition across different brightness levels
    alpha = np.clip((xx - 0.35) / 0.30, 0.0, 1.0)
    scale = 0.03 * (30.0 ** yy)
    c1 = np.concatenate([scale * 1.6, scale * 0.4, scale * 0.2], axis=-1) if False else np.stack(
        [np.broadcast_to(scale * 1.6, (h, w)), np.broadcast_to(scale * 0.4, (h, w)), np.broadcast_to(scale * 0.2, (h, w))],
        axis=-1,
    )
    c2 = np.stack(
        [np.broadcast_to(scale * 0.2, (h, w)), np.broadcast_to(scale * 1.3, (h, w)), np.broadcast_to(scale * 1.8, (h, w))],
        axis=-1,
    )
    lin_sgamut = (1.0 - alpha[..., None]) * c1 + alpha[..., None] * c2
    encoded01 = curves.encode("sony_slog3", lin_sgamut)
    cv10_frame = (encoded01 * 1023.0).astype(np.float32)

    rep = extract_clip_representation_from_arrays([cv10_frame])
    col_idx = rep.candidate_feature_names.index("edge_collinear_med")
    slog3_idx = CANDIDATE_CURVE_IDS.index("sony_slog3")
    clog2_idx = CANDIDATE_CURVE_IDS.index("canon_clog2")

    err_true = float(rep.candidate_features[slog3_idx, col_idx])
    err_wrong = float(rep.candidate_features[clog2_idx, col_idx])
    assert err_true < err_wrong


def test_isp_prores_422_roundtrip_synthesis() -> None:
    """Verify full camera physics + real `ffmpeg prores_ks yuv422p10le` encode/decode pipeline."""
    xyz = _make_synthetic_xyz_scene(144, 256, seed=21)
    rng = np.random.default_rng(2026)
    frames_bgr8, meta = synthesize_clip_from_xyz(
        xyz,
        target_class="arri_logc4",
        rng=rng,
        use_prores_codec=True,
        use_bayer_isp=True,
    )
    assert len(frames_bgr8) == 3
    assert meta["target_class"] == "arri_logc4"
    assert meta["prores_profile"] in (2, 3)
    for img in frames_bgr8:
        assert img.dtype == np.uint8
        assert img.ndim == 3 and img.shape[2] == 3
        assert img.std() > 1.0


def test_end_to_end_train_infer_and_official_scorer_closed_loop(tmp_path: Path) -> None:
    """Train mini GBDT + Neural solvers, run k3 2-rotation inference on official mini fixtures, and score."""
    synth_root = tmp_path / "mini_synth"
    cache_dir = tmp_path / "mini_cache"
    ckpt_dir = tmp_path / "ckpts"
    eval_dir = tmp_path / "eval_out"

    # Build a small synthetic dataset covering multiple Log curves + not_log for train & val
    subset_classes = ["sony_slog3", "arri_logc3", "arri_logc4", "apple_log", "not_log"]
    rng = np.random.default_rng(77)
    for split, n_rep in (("train", 2), ("val", 1)):
        rows = []
        for cls_name in subset_classes:
            for r_i in range(n_rep):
                sid = f"{split}_{cls_name}_{r_i}"
                xyz = _make_synthetic_xyz_scene(96, 144, seed=hash(sid) % 10000)
                bgr_list, _ = synthesize_clip_from_xyz(xyz, cls_name, rng, use_prores_codec=False, use_bayer_isp=False)
                cdir = synth_root / "frames" / split / sid
                cdir.mkdir(parents=True, exist_ok=True)
                rels = []
                for pos, img in zip(("p25", "p50", "p75"), bgr_list):
                    p = cdir / f"{pos}.webp"
                    cv2.imwrite(str(p), img, [cv2.IMWRITE_WEBP_QUALITY, 101])
                    rels.append(f"frames/{split}/{sid}/{pos}.webp")
                rows.append({"sample_id": sid, "target_class": cls_name, "frames_webp": rels})
        (synth_root / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in rows) + "\n",
            encoding="utf-8",
        )
        build_cache_for_split(synth_root / f"{split}.jsonl", synth_root, cache_dir / f"{split}_cache.npz", workers=1)

    # 1. Train Pillar-A GBDT
    tr = np.load(cache_dir / "train_cache.npz")
    va = np.load(cache_dir / "val_cache.npz")
    gbdt = PhysicsGBDTSolver(iterations=25, depth=4, learning_rate=0.1, thread_count=2)
    gbdt.fit(
        tr["global_features"],
        tr["candidate_features"],
        tr["labels"],
        va["global_features"],
        va["candidate_features"],
        va["labels"],
    )
    gbdt_path = ckpt_dir / "gbdt.pkl"
    gbdt.save(gbdt_path)

    # 2. Train Pillar-B Neural PICR on CPU (2 quick epochs)
    neural_path = ckpt_dir / "neural.pt"
    train_neural_solver(
        train_npz=cache_dir / "train_cache.npz",
        val_npz=cache_dir / "val_cache.npz",
        out_ckpt=neural_path,
        epochs=2,
        batch_size=4,
        lr=2e-3,
        device_str="cpu",
    )

    # 3. Load ensemble predictor and evaluate on official CameraLogBench mini fixtures (real + synth_chart)
    predictor = UnifiedCameraLogPredictor(
        mode="ensemble",
        gbdt_solver=PhysicsGBDTSolver.load(gbdt_path),
        neural_solver=NeuralSolverBundle.load(neural_path, device="cpu"),
    )

    mini_root = _resolve_mini_fixture_root(tmp_path)
    for sub in ("real", "synth_chart"):
        ann_file = mini_root / "annotations" / f"{sub}.jsonl"
        res_file = eval_dir / f"{sub}__picr-test.jsonl"
        evaluate_annotations_to_jsonl(
            predictor=predictor,
            annotations_path=ann_file,
            bench_data_root=mini_root,
            out_jsonl=res_file,
            model_name="picr-test",
            frames_mode="k3",
            rotations=2,
            workers=1,
        )
        rep_prefix = eval_dir / f"{sub}_report"
        rc = official_scorer.main(
            [
                "--annotations",
                str(ann_file),
                "--results",
                str(res_file),
                "--report",
                str(rep_prefix),
            ]
        )
        assert rc == 0
        md_file = eval_dir / f"{sub}_report.md"
        csv_file = eval_dir / f"{sub}_report.csv"
        assert md_file.is_file() and csv_file.is_file()

        with open(csv_file, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) >= 1
        for r in rows:
            # Zero parse failures, zero errors, and 100% option-rotation agreement!
            assert int(r["Z"]) == 0
            assert int(r["E"]) == 0
            assert float(r["agree"]) == pytest.approx(1.0)
            # Quantitative evidence v0 format verified
            assert float(r["ev_v0"]) == pytest.approx(1.0)

    # 4. Verify non-cheating abstention trigger when all provided candidate scores fall below threshold
    high_tau_pred = UnifiedCameraLogPredictor(
        mode="gbdt",
        gbdt_solver=PhysicsGBDTSolver.load(gbdt_path),
        override_not_log_threshold=0.99,
        override_abstain_threshold=0.99,
    )
    choice, _, _, _, _ = high_tau_pred.decide_single_option_set(
        task="curve_absent",
        options=["arri_logc3", "canon_clog2", "not_log", "undetermined"],
        not_log_prob=0.05,
        curve_scores=np.full(len(CANDIDATE_CURVE_IDS), 0.25, dtype=np.float32),
    )
    assert choice == "undetermined"


def test_inverse_display_patches_dihedral_invariance_and_forward() -> None:
    """Verify sub-bit 4x4 pooling, D4/frame-order invariance, and 7ch Rec.709 inverse critic forward pass."""
    from cameralog_solver.models.inverse_display_net import (
        InverseDisplayNaturalnessNet,
        extract_inv_display_patches_from_arrays,
    )

    xyz = _make_synthetic_xyz_scene(144, 144, seed=31)
    rng = np.random.default_rng(31)
    bgr_frames, _ = synthesize_clip_from_xyz(xyz, "sony_slog3", rng, use_prores_codec=False, use_bayer_isp=False)
    cv10_frames = [f[..., ::-1].astype(np.float32) * (1023.0 / 255.0) for f in bgr_frames]
    transformed_frames = [
        np.ascontiguousarray(np.transpose(f[::-1, ::-1, :], (1, 0, 2)))
        for f in reversed(cv10_frames)
    ]

    p_a = extract_inv_display_patches_from_arrays(cv10_frames)
    p_b = extract_inv_display_patches_from_arrays(transformed_frames)
    assert p_a.shape == (13, 3, 64, 64)
    np.testing.assert_allclose(p_a, p_b, rtol=1e-4, atol=1e-4)

    net = InverseDisplayNaturalnessNet(d_emb=64).eval()
    with torch.no_grad():
        ind_a, rk_a = net(torch.from_numpy(p_a[None]))
        ind_b, rk_b = net(torch.from_numpy(p_b[None]))
    assert ind_a.shape == (1, 15) and rk_a.shape == (1, 15)
    torch.testing.assert_close(ind_a, ind_b, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(rk_a, rk_b, rtol=1e-4, atol=1e-4)

