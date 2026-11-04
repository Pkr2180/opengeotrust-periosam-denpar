"""v3 losses. Reuses the v2 Tversky-Focal bone loss and Dice+BCE tooth loss unchanged (so the recipe is comparable), and
adds the landmark-head candidates. The v2 geometry loss is imported ONLY for the K0 baseline, to reproduce v2 faithfully.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "opengeotrust-repo"))
from src.losses.segmentation_losses import BoneLineLoss, KeypointHeatmapLoss, ToothSegLoss  # noqa: E402
from src.losses.geometry_losses import GeometryLoss  # noqa: E402


def centernet_focal(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0,
                    pos_thr: float = 0.95) -> torch.Tensor:
    """Penalty-reduced focal loss for Gaussian heatmaps (Law & Deng 2018, Zhou et al. 2019). float32 throughout."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    y = target.float()
    pos = (y >= pos_thr).float()
    neg = 1.0 - pos
    pos_loss = -((1 - p) ** alpha) * torch.log(p) * pos
    neg_loss = -((1 - y) ** beta) * (p ** alpha) * torch.log(1 - p) * neg
    n_pos = pos.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / n_pos


class V3Loss(nn.Module):
    """kp_mode: 'v2' (linear head + v2 MSE-type loss) or 'focal' (sigmoid head + CenterNet focal)."""

    def __init__(self, bone_w=2.0, tooth_w=1.0, kp_w=0.5, geo_w=0.0, kp_mode="v2"):
        super().__init__()
        self.bone_w, self.tooth_w, self.kp_w, self.geo_w, self.kp_mode = bone_w, tooth_w, kp_w, geo_w, kp_mode
        self.tooth_crit, self.bone_crit = ToothSegLoss(), BoneLineLoss()
        self.kp_crit = KeypointHeatmapLoss()
        self.geo_crit = GeometryLoss() if geo_w > 0 else None

    def forward(self, out: dict, batch: dict, device) -> dict:
        tooth_t = batch["tooth"].squeeze(1).to(device)
        bone_t = batch["bone"].squeeze(1).to(device)
        kp_t = batch["kp"].to(device)
        l_bone = self.bone_crit(out["bone_logits"], bone_t)
        total = self.bone_w * l_bone                      # single-task models: the same weighted bone-line loss
        parts = {"bone": float(l_bone.detach())}
        if "tooth_logits" in out:
            l_tooth = self.tooth_crit(out["tooth_logits"], tooth_t)
            total = total + self.tooth_w * l_tooth
            parts["tooth"] = float(l_tooth.detach())
        if "kp_heatmaps" in out:
            l_kp = self.kp_crit(out["kp_heatmaps"].float(), kp_t.float()) if self.kp_mode == "v2" \
                else centernet_focal(out["kp_logits"], kp_t)
            total = total + self.kp_w * l_kp
            parts["kp"] = float(l_kp.detach())
            if self.geo_crit is not None:           # K0 only: reproduces the v2 geometry loss, defects included
                tooth_probs = torch.sigmoid(out["tooth_logits"][:, 1:2])
                g = self.geo_crit(bone_logits=out["bone_logits"], cej_hm=out["kp_heatmaps"][:, 0:1],
                                  apex_hm=out["kp_heatmaps"][:, 1:2], tooth_probs=tooth_probs,
                                  gt_tooth_mask=batch["tooth"].to(device).float())
                total = total + self.geo_w * g["total"]
                parts["geo"] = float(g["total"].detach())
        parts["total"] = float(total.detach())
        return {"total": total, "parts": parts}

