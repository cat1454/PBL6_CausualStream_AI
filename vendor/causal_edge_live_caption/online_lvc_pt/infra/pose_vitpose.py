"""Frozen Apache-2.0 2D human pose estimator (ViTPose+ Small COCO-17) in `online_lvc_pt/infra/` (AGENTS.md §3b.1).

Applied independently to each person crop per frame, hence strictly causal by construction.
Pre-processing matches `VitPoseImageProcessor` of `usyd-community/vitpose-plus-small`
(256x192 bilinear resize of 1.25x 4:3 aspect-preserving person crop, rescale 1/255,
ImageNet mean/std normalization) in pure torch so Kaggle extraction and local live
inference share identical preprocessing with zero CPU PIL overhead.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from online_lvc_pt.infra.provenance import ModelProvenance

VITPOSE_PLUS_SMALL = ModelProvenance(
    name="usyd-community/vitpose-plus-small",
    source="https://huggingface.co/usyd-community/vitpose-plus-small",
    revision="0c30b6534bb621af0162b481176742577264e36e",
    license="Apache-2.0 (https://github.com/ViTAE-Transformer/ViTPose/blob/main/LICENSE)",
    weights_sha256="f7bad8ed09eeeb2a7de6b38faaa8a88d07838e23e9c06a2a782099bca7467cb9",
    pretrain_data="COCO / AIC / MPII / CrowdPose 2D human keypoints (dataset_index=0 COCO-17; no MEVA/AVA/ActivityNet)",
)

POSE_H = 256
POSE_W = 192
NUM_KEYPOINTS = 17
POSE_RAW_DIM = NUM_KEYPOINTS * 3  # 17 * (x_rel, y_rel, conf) = 51
POSE_KIN_DIM = POSE_RAW_DIM + NUM_KEYPOINTS * 2 + 8  # 51 + 34 causal vel + 8 ergonomic ratios = 93
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pose_aspect_box(
    box: Sequence[float], img_w: int, img_h: int, expand: float = 1.25
) -> tuple[int, int, int, int]:
    """Expand `box` by `expand` with 4:3 height:width aspect (matching 256x192) clamped to image."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    x1, x2 = max(0.0, min(x1, img_w - 1.0)), max(1.0, min(x2, float(img_w)))
    y1, y2 = max(0.0, min(y1, img_h - 1.0)), max(1.0, min(y2, float(img_h)))
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    aspect = POSE_W / float(POSE_H)  # 0.75
    if bw > aspect * bh:
        bh = bw / aspect
    else:
        bw = bh * aspect
    bw = min(float(img_w), bw * expand)
    bh = min(float(img_h), bh * expand)
    ix1 = max(0, min(round(cx - 0.5 * bw), img_w - max(1, round(bw))))
    iy1 = max(0, min(round(cy - 0.5 * bh), img_h - max(1, round(bh))))
    ix2 = min(img_w, max(ix1 + 1, ix1 + round(bw)))
    iy2 = min(img_h, max(iy1 + 1, iy1 + round(bh)))
    return ix1, iy1, ix2, iy2


def preprocess_pose_crop_gpu(
    frame_chw_01: torch.Tensor,
    box: Sequence[float],
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Slice 4:3 expanded person crop from `[1, 3, H, W]` float32 in [0,1] -> `[1, 3, 256, 192]`."""
    img_h, img_w = int(frame_chw_01.shape[-2]), int(frame_chw_01.shape[-1])
    x1, y1, x2, y2 = pose_aspect_box(box, img_w, img_h)
    crop = frame_chw_01[:, :, y1:y2, x1:x2]
    if crop.device != mean.device:
        crop = crop.to(mean.device)
    resized = F.interpolate(crop, size=(POSE_H, POSE_W), mode="bilinear", align_corners=False)
    return (resized - mean) / std


def decode_heatmaps_normalized(heatmaps: torch.Tensor) -> torch.Tensor:
    """Decode `[B, 17, Hh, Ww]` ViTPose heatmaps -> `[B, 17, 3]` `(x_rel, y_rel, conf)` in `[0, 1]`."""
    bsz, k_joints, hh, ww = heatmaps.shape
    hm = heatmaps.float().view(bsz, k_joints, -1)
    max_vals, max_idx = hm.max(dim=-1)
    y_idx = (max_idx // ww).float()
    x_idx = (max_idx % ww).float()
    # Simple sub-pixel quadratic/quarter-step refinement matching ViTPose / MMPose dark-lite offset.
    hm_2d = heatmaps.float()
    b_ar = torch.arange(bsz, device=heatmaps.device).unsqueeze(1).expand(bsz, k_joints)
    k_ar = torch.arange(k_joints, device=heatmaps.device).unsqueeze(0).expand(bsz, k_joints)
    xi = x_idx.long()
    yi = y_idx.long()
    x_plus = hm_2d[b_ar, k_ar, yi, (xi + 1).clamp(max=ww - 1)]
    x_minus = hm_2d[b_ar, k_ar, yi, (xi - 1).clamp(min=0)]
    y_plus = hm_2d[b_ar, k_ar, (yi + 1).clamp(max=hh - 1), xi]
    y_minus = hm_2d[b_ar, k_ar, (yi - 1).clamp(min=0), xi]
    dx = torch.sign(x_plus - x_minus) * 0.25
    dy = torch.sign(y_plus - y_minus) * 0.25
    x_norm = ((x_idx + dx + 0.5) / float(ww)).clamp(0.0, 1.0)
    y_norm = ((y_idx + dy + 0.5) / float(hh)).clamp(0.0, 1.0)
    conf = max_vals.clamp(0.0, 1.0)
    return torch.stack([x_norm, y_norm, conf], dim=-1)


def camera_invariant_pose_features(pose_seq: torch.Tensor) -> torch.Tensor:
    """Convert raw `[B, T, 51]` crop-relative keypoints `(x, y, conf)` -> `[B, T, 93]` strictly causal kinematics.

    All outputs at step `t` depend ONLY on steps `<= t`:
      - 51 ch: hip-centered/torso-scaled `(x, y)` (when visible) + confidence per COCO-17 keypoint
      - 34 ch: strictly causal frame-to-frame joint velocities `(dx, dy)` (`0` at `t=0`)
      -  8 ch: ergonomic posture & hand-action cues (torso vertical ratio, torso lean dx/dy,
               left/right wrist-to-nose distance, left/right wrist-to-hip height, mean joint conf)
    """
    bsz, t_len, dim = pose_seq.shape
    if dim != POSE_RAW_DIM:
        raise ValueError(f"Expected pose_seq dim={POSE_RAW_DIM}, got {dim}")
    kp = pose_seq.view(bsz, t_len, NUM_KEYPOINTS, 3)
    xy = kp[..., :2]  # [B, T, 17, 2] in [0, 1]
    conf = kp[..., 2].clamp(0.0, 1.0)  # [B, T, 17]
    has_pose = (conf.mean(dim=-1) > 0.05).to(pose_seq.dtype)  # [B, T]

    # COCO-17 indices: 0=Nose, 5/6=L/R Shoulder, 7/8=L/R Elbow, 9/10=L/R Wrist, 11/12=L/R Hip, 13/14=L/R Knee, 15/16=L/R Ankle
    mid_shoulder = 0.5 * (xy[:, :, 5] + xy[:, :, 6])
    mid_hip = 0.5 * (xy[:, :, 11] + xy[:, :, 12])
    torso_vec = mid_shoulder - mid_hip  # [B, T, 2]
    torso_len = torch.sqrt((torso_vec * torso_vec).sum(dim=-1).clamp(min=1e-4))  # [B, T]
    scale = torso_len.clamp(min=0.12).unsqueeze(-1).unsqueeze(-1)  # [B, T, 1, 1]

    rel_xy = ((xy - mid_hip.unsqueeze(2)) / scale).clamp(-4.0, 4.0) * has_pose[:, :, None, None]
    norm_kp = torch.cat([rel_xy, conf.unsqueeze(-1)], dim=-1).view(bsz, t_len, POSE_RAW_DIM)

    # Strictly causal velocity (t - (t-1)), masked when either frame has no pose
    vel = torch.zeros((bsz, t_len, NUM_KEYPOINTS, 2), device=pose_seq.device, dtype=pose_seq.dtype)
    if t_len > 1:
        both_valid = (has_pose[:, 1:] * has_pose[:, :-1])[:, :, None, None]
        vel[:, 1:] = (rel_xy[:, 1:] - rel_xy[:, :-1]).clamp(-3.0, 3.0) * both_valid
    vel_flat = vel.view(bsz, t_len, NUM_KEYPOINTS * 2)

    # 8 ergonomic posture / hand cues (strictly per-frame -> strictly causal)
    mid_knee = 0.5 * (xy[:, :, 13] + xy[:, :, 14])
    mid_ankle = 0.5 * (xy[:, :, 15] + xy[:, :, 16])
    leg_dy = (mid_ankle[..., 1] - mid_hip[..., 1]) / torso_len.clamp(min=0.12)
    knee_bend = (mid_knee[..., 1] - mid_hip[..., 1]) / torso_len.clamp(min=0.12)
    torso_lean_x = torso_vec[..., 0] / torso_len.clamp(min=0.12)
    torso_lean_y = torso_vec[..., 1] / torso_len.clamp(min=0.12)
    nose = xy[:, :, 0]
    lw, rw = xy[:, :, 9], xy[:, :, 10]
    lw_nose = torch.sqrt(((lw - nose) ** 2).sum(dim=-1).clamp(min=1e-6)) / torso_len.clamp(min=0.12)
    rw_nose = torch.sqrt(((rw - nose) ** 2).sum(dim=-1).clamp(min=1e-6)) / torso_len.clamp(min=0.12)
    wrists_y = (0.5 * (lw[..., 1] + rw[..., 1]) - mid_hip[..., 1]) / torso_len.clamp(min=0.12)
    mean_conf = conf.mean(dim=-1)

    cues = torch.stack(
        [leg_dy, knee_bend, torso_lean_x, torso_lean_y, lw_nose, rw_nose, wrists_y, mean_conf],
        dim=-1,
    ).clamp(-4.0, 4.0) * has_pose.unsqueeze(-1)
    return torch.cat([norm_kp, vel_flat, cues], dim=-1)


class FrozenViTPoseEstimator(nn.Module):
    """Frozen Apache-2.0 ViTPose+ Small returning `[B, 51]` crop-relative COCO-17 keypoints."""

    def __init__(self, model: nn.Module, provenance: ModelProvenance = VITPOSE_PLUS_SMALL) -> None:
        super().__init__()
        self.model = model
        self.provenance = provenance
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> FrozenViTPoseEstimator:
        return super().train(False)

    @torch.no_grad()
    def encode_crops(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """`[B, 3, 256, 192]` ImageNet-normalized person crops -> `[B, 51]` float32 `(x, y, conf)`."""
        if pixel_values.shape[0] == 0:
            return torch.zeros((0, POSE_RAW_DIM), device=pixel_values.device, dtype=torch.float32)
        p = next(self.parameters())
        pix = pixel_values.to(device=p.device, dtype=p.dtype)
        d_idx = torch.zeros((pix.shape[0],), device=p.device, dtype=torch.long)
        out = self.model(pixel_values=pix, dataset_index=d_idx)
        kpts = decode_heatmaps_normalized(out.heatmaps)  # [B, 17, 3]
        return kpts.view(pix.shape[0], POSE_RAW_DIM)

    @classmethod
    def from_pretrained(
        cls,
        provenance: ModelProvenance = VITPOSE_PLUS_SMALL,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        cache_dir: str | Path | None = None,
        verify: bool = True,
    ) -> FrozenViTPoseEstimator:
        """Download pinned ViTPose+ Small safetensors, verify SHA-256, freeze, and move to `device`."""
        from huggingface_hub import hf_hub_download
        from transformers import VitPoseForPoseEstimation

        if verify:
            weights = Path(
                hf_hub_download(
                    repo_id=provenance.name,
                    filename="model.safetensors",
                    revision=provenance.revision,
                    cache_dir=cache_dir,
                )
            )
            provenance.verify(weights)
        kwargs: dict[str, Any] = {"revision": provenance.revision}
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir
        model = VitPoseForPoseEstimation.from_pretrained(provenance.name, **kwargs)
        if dtype is not None:
            model = model.to(dtype=dtype)
        return cls(model.to(device), provenance=provenance)
