"""Pillar B: Zero-Semantic 3D Code-Value Histogram CNN + Unordered Radiometric PointNet (`ZeroSemanticPICRNet`).

Mathematical guarantee of zero spatial/semantic leakage:
  1. `CoordHist3DNet`: Operates on the `64x64x64` log-count 3D RGB joint histogram concatenated with fixed
     absolute code-value coordinate channels `(r_cv, g_cv, b_cv)` in [0, 1]. Uses GroupNorm (never BatchNorm)
     so absolute black-floor cutoffs and highlight clipping plateaus are preserved without dataset-mean drift.
  2. `RadiometricPointNet`: Operates on unordered sets of coordinate-free flat micro-patch statistics `(P, 9)`
     and bi-color edge triplets `(E, 9)`. Randomly permutes token order during training and aggregates via
     permutation-invariant multi-quantile pooling (`mean`, `max`, `p90`, `p99`).
  3. `CandidateConditionedHead`: Fuses the deep 3D/set representation with the `(14, D_cand)` inverse-physics
     features and outputs both:
       - `cand_indep_logits` `(B, 14)`: independent physical consistency logits per candidate curve (for abstention)
       - `class15_logits` `(B, 15)`: joint logits over the 14 curves + `not_log`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cameralog_solver import ALL_TRAIN_CLASSES, CANDIDATE_CURVE_IDS, DATA_ROOT_DEFAULT
from cameralog_solver.resources import managed_job, parse_monitor_gpu_ids, release_gpu_memory

N_CURVES = len(CANDIDATE_CURVE_IDS)       # 14
N_TOTAL_CLASSES = len(ALL_TRAIN_CLASSES)  # 15 (14 curves + not_log)
NOT_LOG_IDX = N_CURVES                    # 14


class CoordHist3DNet(nn.Module):
    """3D CNN over `64x64x64` RGB code-value cube with fixed `CoordConv3D` absolute code-value channels."""

    def __init__(self, out_dim: int = 192, bins: int = 64) -> None:
        super().__init__()
        grid_1d = torch.linspace(0.0, 1.0, steps=bins, dtype=torch.float32)
        rr, gg, bb = torch.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        coords = torch.stack([rr, gg, bb], dim=0).unsqueeze(0)  # (1, 3, 64, 64, 64)
        self.register_buffer("coord_grid", coords, persistent=False)

        self.net = nn.Sequential(
            nn.Conv3d(4, 24, kernel_size=3, stride=2, padding=1),   # -> 32^3
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv3d(24, 48, kernel_size=3, stride=2, padding=1),  # -> 16^3
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv3d(48, 96, kernel_size=3, stride=2, padding=1),  # -> 8^3
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv3d(96, 128, kernel_size=3, stride=2, padding=1), # -> 4^3
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(128 * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, hist3d_log: torch.Tensor) -> torch.Tensor:
        # hist3d_log: (B, 64, 64, 64)
        b = hist3d_log.shape[0]
        x = hist3d_log.unsqueeze(1)
        coords = self.coord_grid.expand(b, -1, -1, -1, -1)
        feat = self.net(torch.cat([x, coords], dim=1))  # (B, 128, 4, 4, 4)
        flat = feat.flatten(2)                          # (B, 128, 64)
        pooled = torch.cat([flat.mean(dim=-1), flat.amax(dim=-1)], dim=-1)
        return self.proj(pooled)


class SetEncoderBranch(nn.Module):
    """Permutation-invariant PointNet encoder with multi-quantile symmetric pooling."""

    def __init__(self, in_dim: int = 9, hidden_dim: int = 96, out_dim: int = 128) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, N, D) - strictly permutation invariant over dim=1
        h = self.point_mlp(tokens)  # (B, N, H)
        p_mean = h.mean(dim=1)
        p_max = h.amax(dim=1)
        # Compute 90th and 98th percentile activations across the set (in float32 for quantile stability)
        qs = torch.quantile(h.float(), torch.tensor([0.90, 0.98], device=h.device), dim=1)  # (2, B, H)
        pooled = torch.cat([p_mean, p_max, qs[0].to(h.dtype), qs[1].to(h.dtype)], dim=-1)
        return self.head(pooled)


class Chrom2DNet(nn.Module):
    """Shared-weight 2D CNN over candidate-decoded CIE u'v' density maps `(3, 32, 32)` with fixed `(u', v')` coords."""

    def __init__(self, out_dim: int = 96, bins: int = 32) -> None:
        super().__init__()
        grid = torch.linspace(0.0, 1.0, steps=bins, dtype=torch.float32)
        vv, uu = torch.meshgrid(grid, grid, indexing="ij")
        coords = torch.stack([uu, vv], dim=0).unsqueeze(0)  # (1, 2, 32, 32)
        self.register_buffer("coord_grid", coords, persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=3, stride=2, padding=1),   # -> 16x16
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),  # -> 8x8
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # -> 4x4
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 3, 32, 32)
        n = x.shape[0]
        coords = self.coord_grid.expand(n, -1, -1, -1)
        feat = self.net(torch.cat([x, coords], dim=1)).flatten(2)  # (N, 64, 16)
        pooled = torch.cat([feat.mean(dim=-1), feat.amax(dim=-1)], dim=-1)
        return self.proj(pooled)


class Profile1DNet(nn.Module):
    """Shared-weight 1D CNN over candidate-decoded 32-bin toe/NLF/edge profiles `(4, 32)`."""

    def __init__(self, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),  # -> 16
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),  # -> 8
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 4, 32)
        feat = self.net(x)  # (N, 64, 8)
        pooled = torch.cat([feat.mean(dim=-1), feat.amax(dim=-1)], dim=-1)
        return self.proj(pooled)


class ZeroSemanticPICRNet(nn.Module):
    """Pillar-B v2: Strictly candidate-equivariant inverse-decoded PICR network (zero curve-ID `cand_embed`)."""

    def __init__(self, d_glob: int, d_cand: int) -> None:
        super().__init__()
        self.d_glob = d_glob
        self.d_cand = d_cand

        # Shared-weight inverse-decoded candidate encoders (zero curve-ID bias!)
        self.chrom2d_branch = Chrom2DNet(out_dim=96, bins=32)
        self.prof1d_branch = Profile1DNet(out_dim=64)
        self.cand_phys_mlp = nn.Sequential(
            nn.Linear(d_cand, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        cand_dim = 96 + 64 + 96  # 256
        self.cand_fuse = nn.Sequential(
            nn.Linear(cand_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        # Independent candidate consistency logit (strictly depends ONLY on candidate k, for curve_absent)
        self.indep_logit_head = nn.Linear(160, 1)

        # Symmetric cross-candidate relative context (equivariant to curve identity!)
        self.rel_mlp = nn.Sequential(
            nn.Linear(160 * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

        # Dedicated Not-Log branch using 3D histogram + unordered sets + global stats (isolated from 14-curve head)
        self.hist_branch = CoordHist3DNet(out_dim=128, bins=64)
        self.flat_set_branch = SetEncoderBranch(in_dim=9, hidden_dim=64, out_dim=64)
        self.edge_set_branch = SetEncoderBranch(in_dim=9, hidden_dim=64, out_dim=64)
        self.glob_mlp = nn.Sequential(
            nn.Linear(d_glob, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.not_log_head = nn.Sequential(
            nn.Linear(128 + 64 + 64 + 96 + 160 * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        hist3d_log: torch.Tensor,
        flat_tokens: torch.Tensor,
        edge_tokens: torch.Tensor,
        global_feats: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_chrom2d: Optional[torch.Tensor] = None,
        cand_prof1d: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(class15_logits [B, 15], cand_indep_logits [B, 14])`."""
        b, k = cand_feats.shape[0], cand_feats.shape[1]
        if cand_chrom2d is None:
            cand_chrom2d = torch.zeros((b, k, 3, 32, 32), dtype=cand_feats.dtype, device=cand_feats.device)
        if cand_prof1d is None:
            cand_prof1d = torch.zeros((b, k, 4, 32), dtype=cand_feats.dtype, device=cand_feats.device)

        z_c2d = self.chrom2d_branch(cand_chrom2d.reshape(b * k, 3, 32, 32)).reshape(b, k, -1)
        z_p1d = self.prof1d_branch(cand_prof1d.reshape(b * k, 4, 32)).reshape(b, k, -1)
        z_phys = self.cand_phys_mlp(cand_feats)
        e_cand = self.cand_fuse(torch.cat([z_c2d, z_p1d, z_phys], dim=-1))  # (B, 14, 160)

        indep_logits = self.indep_logit_head(e_cand).squeeze(-1)           # (B, 14)

        e_mean = e_cand.mean(dim=1, keepdim=True).expand_as(e_cand)
        e_max = e_cand.amax(dim=1, keepdim=True).expand_as(e_cand)
        joint_curve_logits = self.rel_mlp(
            torch.cat([e_cand, e_cand - e_mean, e_cand - e_max], dim=-1)
        ).squeeze(-1)  # (B, 14)

        # Isolated Not-Log gate
        z_hist = self.hist_branch(hist3d_log)
        z_flat = self.flat_set_branch(flat_tokens)
        z_edge = self.edge_set_branch(edge_tokens)
        z_glob = self.glob_mlp(global_feats)
        h_nl = torch.cat([z_hist, z_flat, z_edge, z_glob, e_cand.mean(dim=1), e_cand.amax(dim=1)], dim=-1)
        nl_logit = self.not_log_head(h_nl)                                 # (B, 1)
        class15_logits = torch.cat([joint_curve_logits, nl_logit], dim=-1) # (B, 15)
        return class15_logits, indep_logits


EquivariantInversePICRNet = ZeroSemanticPICRNet


class CachedClipDataset(Dataset):
    def __init__(self, npz_path: Path, shuffle_tokens: bool = True) -> None:
        data = np.load(npz_path)
        self.labels = torch.from_numpy(data["labels"].astype(np.int64))
        self.global_feats = torch.from_numpy(data["global_features"].astype(np.float32))
        self.cand_feats = torch.from_numpy(data["candidate_features"].astype(np.float32))
        self.hist3d = torch.from_numpy(data["hist3d_log"].astype(np.float32))
        self.flat_tokens = torch.from_numpy(data["flat_patch_tokens"].astype(np.float32))
        self.edge_tokens = torch.from_numpy(data["edge_triplet_tokens"].astype(np.float32))
        n = int(self.labels.shape[0])
        if "cand_chrom2d" in data:
            self.cand_chrom2d = torch.from_numpy(data["cand_chrom2d"].astype(np.float32))
        else:
            self.cand_chrom2d = torch.zeros((n, N_CURVES, 3, 32, 32), dtype=torch.float32)
        if "cand_prof1d" in data:
            self.cand_prof1d = torch.from_numpy(data["cand_prof1d"].astype(np.float32))
        else:
            self.cand_prof1d = torch.zeros((n, N_CURVES, 4, 32), dtype=torch.float32)
        self.shuffle_tokens = shuffle_tokens

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        ft = self.flat_tokens[idx]
        et = self.edge_tokens[idx]
        if self.shuffle_tokens:
            ft = ft[torch.randperm(ft.shape[0])]
            et = et[torch.randperm(et.shape[0])]
        return (
            self.hist3d[idx],
            ft,
            et,
            self.global_feats[idx],
            self.cand_feats[idx],
            self.cand_chrom2d[idx],
            self.cand_prof1d[idx],
            self.labels[idx],
        )


@dataclass
class NeuralSolverBundle:
    model: ZeroSemanticPICRNet
    device: torch.device
    not_log_threshold: float = 0.50
    abstain_score_threshold: float = 0.30
    temperature: float = 1.0

    @torch.no_grad()
    def predict_logits_batch(
        self,
        hist3d: np.ndarray,
        flat_tokens: np.ndarray,
        edge_tokens: np.ndarray,
        global_feats: np.ndarray,
        cand_feats: np.ndarray,
        cand_chrom2d: Optional[np.ndarray] = None,
        cand_prof1d: Optional[np.ndarray] = None,
        batch_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        n = global_feats.shape[0]
        c_list, i_list = [], []
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            h_t = torch.from_numpy(hist3d[s:e].astype(np.float32)).to(self.device)
            f_t = torch.from_numpy(flat_tokens[s:e].astype(np.float32)).to(self.device)
            ed_t = torch.from_numpy(edge_tokens[s:e].astype(np.float32)).to(self.device)
            g_t = torch.from_numpy(global_feats[s:e].astype(np.float32)).to(self.device)
            c_t = torch.from_numpy(cand_feats[s:e].astype(np.float32)).to(self.device)
            c2d_t = torch.from_numpy(cand_chrom2d[s:e].astype(np.float32)).to(self.device) if cand_chrom2d is not None else None
            p1d_t = torch.from_numpy(cand_prof1d[s:e].astype(np.float32)).to(self.device) if cand_prof1d is not None else None
            cls15, indep_l = self.model(h_t, f_t, ed_t, g_t, c_t, c2d_t, p1d_t)
            c_list.append(cls15.cpu())
            i_list.append(indep_l.cpu())
        return torch.cat(c_list, dim=0), torch.cat(i_list, dim=0)

    @torch.no_grad()
    def predict_batch(
        self,
        hist3d: np.ndarray,
        flat_tokens: np.ndarray,
        edge_tokens: np.ndarray,
        global_feats: np.ndarray,
        cand_feats: np.ndarray,
        cand_chrom2d: Optional[np.ndarray] = None,
        cand_prof1d: Optional[np.ndarray] = None,
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns `(not_log_prob [N], cand_indep_probs [N, 14], cand_joint_probs [N, 14])`."""
        cls15, indep_l = self.predict_logits_batch(
            hist3d, flat_tokens, edge_tokens, global_feats, cand_feats, cand_chrom2d, cand_prof1d, batch_size=batch_size
        )
        temp = max(float(self.temperature), 0.15)
        cls15_s = cls15 / temp
        indep_s = indep_l / temp
        probs15 = F.softmax(cls15_s, dim=-1)
        nl_p = probs15[:, NOT_LOG_IDX].numpy().astype(np.float32)
        curve_j = F.softmax(cls15_s[:, :N_CURVES], dim=-1).numpy().astype(np.float32)
        indep_p = torch.sigmoid(indep_s).numpy().astype(np.float32)
        return nl_p, indep_p, curve_j

    def combined_curve_scores(self, indep_probs: np.ndarray, joint_probs: np.ndarray) -> np.ndarray:
        joint_scaled = np.clip(joint_probs * 2.2, 0.0, 1.0)
        return (0.45 * indep_probs + 0.55 * np.sqrt(indep_probs * joint_scaled + 1e-8)).astype(np.float32)

    def save(self, path: Path, extra_metrics: Optional[dict] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "d_glob": self.model.d_glob,
            "d_cand": self.model.d_cand,
            "state_dict": self.model.cpu().state_dict(),
            "not_log_threshold": self.not_log_threshold,
            "abstain_score_threshold": self.abstain_score_threshold,
            "temperature": self.temperature,
            "metrics": extra_metrics or {},
        }
        torch.save(payload, path)
        self.model.to(self.device)

    @classmethod
    def load(cls, path: Path, device: Optional[str] = None) -> "NeuralSolverBundle":
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        net = ZeroSemanticPICRNet(d_glob=int(ckpt["d_glob"]), d_cand=int(ckpt["d_cand"]))
        net.load_state_dict(ckpt["state_dict"])
        net.to(dev)
        net.eval()
        return cls(
            model=net,
            device=dev,
            not_log_threshold=float(ckpt.get("not_log_threshold", 0.50)),
            abstain_score_threshold=float(ckpt.get("abstain_score_threshold", 0.30)),
            temperature=float(ckpt.get("temperature", 1.0)),
        )


def compute_picr_loss(
    cls15_logits: torch.Tensor,
    indep_logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    # 1. Class-balanced cross-entropy with mild label smoothing
    loss_ce = F.cross_entropy(cls15_logits, targets, weight=class_weights, label_smoothing=0.04)

    # 2. Independent candidate consistency BCE (pos_weight = 13 so single valid curve balances 13 invalid ones)
    b = targets.shape[0]
    y_indep = torch.zeros((b, N_CURVES), dtype=torch.float32, device=targets.device)
    is_log = (targets >= 0) & (targets < N_CURVES)
    if torch.any(is_log):
        y_indep[is_log, targets[is_log]] = 1.0
    pos_w = torch.full((N_CURVES,), float(N_CURVES - 1), device=targets.device)
    loss_bce = F.binary_cross_entropy_with_logits(indep_logits, y_indep, pos_weight=pos_w)

    # 3. Pairwise margin ranking loss on Log items (pushes true curve logit > hardest wrong curve by margin 1.0)
    loss_margin = torch.tensor(0.0, device=targets.device)
    if torch.any(is_log):
        sub_logits = cls15_logits[is_log, :N_CURVES]
        sub_y = targets[is_log]
        true_l = sub_logits.gather(1, sub_y.unsqueeze(1)).squeeze(1)
        masked = sub_logits.clone()
        masked.scatter_(1, sub_y.unsqueeze(1), -1e4)
        hardest_wrong_l = masked.amax(dim=1)
        loss_margin = F.relu(1.0 - (true_l - hardest_wrong_l)).mean()

    return loss_ce + 0.75 * loss_bce + 0.40 * loss_margin


def train_neural_solver(
    train_npz: Path,
    val_npz: Optional[Path],
    out_ckpt: Path,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    device_str: Optional[str] = None,
) -> dict[str, float]:
    dev = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_ds = CachedClipDataset(train_npz, shuffle_tokens=True)
    va_ds = CachedClipDataset(val_npz, shuffle_tokens=False) if (val_npz and val_npz.is_file()) else None

    counts = torch.bincount(tr_ds.labels, minlength=N_TOTAL_CLASSES).float().clamp(min=1.0)
    class_weights = (counts.sum() / (N_TOTAL_CLASSES * counts)).clamp(max=5.0).to(dev)

    net = ZeroSemanticPICRNet(
        d_glob=int(tr_ds.global_feats.shape[1]),
        d_cand=int(tr_ds.cand_feats.shape[2]),
    ).to(dev)

    loader = DataLoader(
        tr_ds,
        batch_size=min(batch_size, max(1, len(tr_ds))),
        shuffle=True,
        num_workers=0,  # Already in RAM tensor dataset -> zero multiprocessing overhead
        pin_memory=(dev.type == "cuda"),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        net.train()
        total_loss = 0.0
        for h_t, f_t, ed_t, g_t, c_t, c2d_t, p1d_t, y_t in loader:
            h_t = h_t.to(dev, non_blocking=True)
            f_t = f_t.to(dev, non_blocking=True)
            ed_t = ed_t.to(dev, non_blocking=True)
            g_t = g_t.to(dev, non_blocking=True)
            c_t = c_t.to(dev, non_blocking=True)
            c2d_t = c2d_t.to(dev, non_blocking=True)
            p1d_t = p1d_t.to(dev, non_blocking=True)
            y_t = y_t.to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                cls15, indep_l = net(h_t, f_t, ed_t, g_t, c_t, c2d_t, p1d_t)
                loss = compute_picr_loss(cls15, indep_l, y_t, class_weights)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item()) * len(y_t)
        sched.step()

        if va_ds is not None and (ep % 5 == 0 or ep == epochs):
            bundle_tmp = NeuralSolverBundle(model=net, device=dev)
            nl_p, ind_p, jnt_p = bundle_tmp.predict_batch(
                va_ds.hist3d.numpy(),
                va_ds.flat_tokens.numpy(),
                va_ds.edge_tokens.numpy(),
                va_ds.global_feats.numpy(),
                va_ds.cand_feats.numpy(),
                va_ds.cand_chrom2d.numpy(),
                va_ds.cand_prof1d.numpy(),
            )
            scores = bundle_tmp.combined_curve_scores(ind_p, jnt_p)
            y_va = va_ds.labels.numpy()
            log_m = (y_va >= 0) & (y_va < N_CURVES)
            acc = float(np.mean(np.argmax(scores[log_m], axis=1) == y_va[log_m])) if np.any(log_m) else 0.0
            if acc >= best_val_score:
                best_val_score = acc
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(f"[neural] epoch {ep}/{epochs} loss={total_loss / len(tr_ds):.4f} val_curve_acc={acc:.4f}", flush=True)

    if best_state is not None:
        net.load_state_dict(best_state)

    bundle = NeuralSolverBundle(model=net, device=dev)
    metrics: dict[str, float] = {"best_val_curve_top1_raw": round(max(best_val_score, 0.0), 4)}
    if va_ds is not None and len(va_ds) >= 5:
        # 1. Fit NLL-optimal logit temperature on held-out synthetic validation split
        cls15_v, _ = bundle.predict_logits_batch(
            va_ds.hist3d.numpy(),
            va_ds.flat_tokens.numpy(),
            va_ds.edge_tokens.numpy(),
            va_ds.global_feats.numpy(),
            va_ds.cand_feats.numpy(),
            va_ds.cand_chrom2d.numpy(),
            va_ds.cand_prof1d.numpy(),
        )
        best_temp, best_nll = 1.0, 1e9
        for temp_try in np.linspace(0.70, 3.50, 29):
            nll = float(F.cross_entropy(cls15_v / float(temp_try), va_ds.labels).item())
            if nll < best_nll:
                best_nll, best_temp = nll, float(temp_try)
        bundle.temperature = best_temp
        metrics["temperature"] = round(best_temp, 3)

        nl_p, ind_p, jnt_p = bundle.predict_batch(
            va_ds.hist3d.numpy(),
            va_ds.flat_tokens.numpy(),
            va_ds.edge_tokens.numpy(),
            va_ds.global_feats.numpy(),
            va_ds.cand_feats.numpy(),
            va_ds.cand_chrom2d.numpy(),
            va_ds.cand_prof1d.numpy(),
        )
        y_va = va_ds.labels.numpy()
        is_nl = y_va == NOT_LOG_IDX
        if np.any(is_nl) and np.any(~is_nl):
            best_t, best_f1 = 0.50, -1.0
            for t in np.linspace(0.30, 0.75, 19):
                pr = nl_p >= t
                tp = float(np.sum(pr & is_nl))
                f1 = (2.0 * tp) / max(2.0 * tp + float(np.sum(pr & (~is_nl))) + float(np.sum((~pr) & is_nl)), 1e-6)
                if f1 > best_f1:
                    best_f1, best_t = f1, float(t)
            bundle.not_log_threshold = best_t

        scores = bundle.combined_curve_scores(ind_p, jnt_p)
        log_m = (y_va >= 0) & (y_va < N_CURVES)
        if np.any(log_m):
            s_l = scores[log_m]
            y_l = y_va[log_m]
            max_p = np.max(s_l, axis=1)
            arg_p = np.argmax(s_l, axis=1)
            s_mask = s_l.copy()
            s_mask[np.arange(len(y_l)), y_l] = -1.0
            max_abs = np.max(s_mask, axis=1)
            best_tau, best_obj = 0.30, -1.0
            for tau in np.linspace(0.10, 0.65, 56):
                reg_ok = (max_p >= tau) & (arg_p == y_l)
                abs_ok = max_abs < tau
                false_abstain = float(np.mean(max_p < tau))
                obj = 0.72 * float(np.mean(reg_ok)) + 0.35 * float(np.mean(reg_ok & abs_ok)) - 0.12 * false_abstain
                if obj > best_obj:
                    best_obj, best_tau = obj, float(tau)
                    metrics["val_curve_acc"] = round(float(np.mean(reg_ok)), 4)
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
    ap.add_argument("--cache-dir", type=Path, default=DATA_ROOT_DEFAULT / "features_cache")
    ap.add_argument("--out-ckpt", type=Path, default=DATA_ROOT_DEFAULT / "runs" / "checkpoints" / "neural_picr.pt")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)

    out_ckpt = args.out_ckpt.resolve()
    gpu_ids = parse_monitor_gpu_ids()
    workers = max(1, min(args.workers, 16))

    with managed_job(out_ckpt.parent, "train_neural_picr", num_workers=workers, monitor_gpu_ids=gpu_ids):
        metrics = train_neural_solver(
            train_npz=args.cache_dir / "train_cache.npz",
            val_npz=args.cache_dir / "val_cache.npz",
            out_ckpt=out_ckpt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device_str=args.device,
        )
        out_ckpt.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"[neural] Saved checkpoint -> {out_ckpt} | metrics: {metrics}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
