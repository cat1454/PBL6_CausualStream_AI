"""Unified Causal 2+1D Video Backbone + Causal FrameDiffStem + Dual-Path Spatial Router.

Replaces the 12-pass 2D ResNet-18 + TSM hack from v4 with a single-pass, strictly causal
3D factorized (2+1D) residual backbone built 100% from pure PyTorch primitives.
Supports explicit `input_mode` routing:
  - `0` (`full_frame`): Motion-Weighted 4x4 grid + 2D-NMS Top-2 Feature-Space ROI (`F.grid_sample`).
  - `1` (`person_crop`): Dense 4x4 spatial grid + Local Causal Motion-Delta tokens (no ROI distortion).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .layers import (
    CausalResidual2Plus1DBlock,
    PerFrameGroupNorm,
    sinusoidal_encoding_2d,
)


class CausalFrameDiffStem(nn.Module):
    """Strictly causal inter-frame signed+absolute difference stem projected to stage-1 channels."""

    def __init__(self, out_ch: int = 48):
        super().__init__()
        self.conv1 = nn.Conv3d(
            6, out_ch // 2, kernel_size=(1, 5, 5), stride=(1, 2, 2), padding=(0, 2, 2), bias=False
        )
        self.norm1 = PerFrameGroupNorm(out_ch // 2)
        self.conv2 = nn.Conv3d(
            out_ch // 2, out_ch, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), bias=False
        )
        self.norm2 = PerFrameGroupNorm(out_ch)

    def forward(self, x_bcthw: torch.Tensor) -> torch.Tensor:
        # x_bcthw: (B, 3, T, H, W) — causal lag-1 with lag-2 fallback ONLY on duplicated frames!
        t_len = x_bcthw.shape[2]
        diff = torch.zeros_like(x_bcthw)
        if t_len > 1:
            diff[:, :, 1:] = x_bcthw[:, :, 1:] - x_bcthw[:, :, :-1]
        if t_len > 2:
            # Fill repeated/duplicated frame steps (where |x[t]-x[t-1]| ~ 0) using strictly causal x[t]-x[t-2]
            is_dup = (diff[:, :, 2:].abs().mean(dim=(1, 3, 4), keepdim=True) < 1e-3).to(dtype=x_bcthw.dtype)
            diff2 = x_bcthw[:, :, 2:] - x_bcthw[:, :, :-2]
            diff[:, :, 2:] = diff[:, :, 2:] + is_dup * diff2
        inp = torch.cat([diff, diff.abs()], dim=1)  # (B, 6, T, H, W)
        h = F.silu(self.norm1(self.conv1(inp)))
        return F.silu(self.norm2(self.conv2(h)))


class Causal2Plus1DVideoBackbone(nn.Module):
    """4-Stage Strictly Causal 2+1D Residual Video Backbone (`~10.8M` params at `base=48, dim=384`)."""

    def __init__(self, base_ch: int = 48, out_dim: int = 384):
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4
        c4 = out_dim
        self.c3 = c3
        self.c4 = c4

        # Spatial stem: 224 -> 56 (zero temporal mixing)
        self.rgb_stem = nn.Sequential(
            nn.Conv3d(3, c1, kernel_size=(1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            PerFrameGroupNorm(c1),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        self.diff_stem = CausalFrameDiffStem(out_ch=c1)
        self.stem_gate = nn.Parameter(torch.tensor(0.35))

        # 8 Causal Residual 2+1D blocks across 4 stages (56 -> 28 -> 14 -> 7), receptive field T=17 > 8
        self.stage1 = nn.Sequential(
            CausalResidual2Plus1DBlock(c1, c1, stride_s=1, k_t=3, use_se=False),
            CausalResidual2Plus1DBlock(c1, c1, stride_s=1, k_t=3, use_se=True),
        )
        self.stage2 = nn.Sequential(
            CausalResidual2Plus1DBlock(c1, c2, stride_s=2, k_t=3, use_se=True),
            CausalResidual2Plus1DBlock(c2, c2, stride_s=1, k_t=3, use_se=True),
        )
        self.stage3 = nn.Sequential(
            CausalResidual2Plus1DBlock(c2, c3, stride_s=2, k_t=3, use_se=True),
            CausalResidual2Plus1DBlock(c3, c3, stride_s=1, k_t=3, use_se=True),
        )
        self.stage4 = nn.Sequential(
            CausalResidual2Plus1DBlock(c3, c4, stride_s=2, k_t=3, use_se=True),
            CausalResidual2Plus1DBlock(c4, c4, stride_s=1, k_t=3, use_se=True),
        )

    def forward(self, frames_btchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, T, 3, H, W)` -> `(f14: (B, T, C3, 14, 14), f7: (B, T, C4, 7, 7))`."""
        x = frames_btchw.permute(0, 2, 1, 3, 4).contiguous()  # (B, 3, T, H, W)
        h = self.rgb_stem(x) + self.stem_gate * self.diff_stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        f14 = self.stage3(h)
        f7 = self.stage4(f14)
        return (
            f14.permute(0, 2, 1, 3, 4).contiguous(),
            f7.permute(0, 2, 1, 3, 4).contiguous(),
        )


def detect_blank_sensor_frames(frames_btchw: torch.Tensor) -> torch.Tensor:
    """Detect physically blank/black/dead-sensor inputs `(B,)` while preserving static standing people.

    Returns `True` ONLY when a clip is near-black (`>98%` pixels `<= -0.94`) OR spatially uniform
    (`spatial_std < 0.008` AND `temporal_diff < 0.002`). Real standing people in a scene have rich
    spatial texture (`spatial_std > 0.10`) and return `False`.
    """
    f = frames_btchw.float()
    valid_frac = (f.mean(dim=2) > -0.94).float().mean(dim=(1, 2, 3))  # (B,)
    spatial_std = f.std(dim=(2, 3, 4)).mean(dim=1)  # (B,)
    if f.shape[1] > 1:
        temp_diff = (f[:, 1:] - f[:, :-1]).abs().mean(dim=(1, 2, 3, 4))
    else:
        temp_diff = torch.zeros_like(spatial_std)
    return (valid_frac < 0.02) | ((spatial_std < 0.008) & (temp_diff < 0.002))


_CAUSAL_EMA_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_CORR_DISP_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_corr_disp_grid(max_disp: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (max_disp, device)
    cached = _CORR_DISP_CACHE.get(key)
    if cached is None:
        vals = torch.linspace(-1.0, 1.0, 2 * max_disp + 1, device="cpu", dtype=torch.float32)
        dy, dx = torch.meshgrid(vals, vals, indexing="ij")
        cached = (
            dx.reshape(1, -1, 1, 1).to(device=device),
            dy.reshape(1, -1, 1, 1).to(device=device),
        )
        _CORR_DISP_CACHE[key] = cached
    return cached


class CausalLocalCorrelation2d(nn.Module):
    """Strictly causal 2D local correlation & signed velocity field (`14x14`, `max_disp=2`).

    Combines a per-frame 2D spatial stem (`0` temporal mixing -> mirror-symmetric under T-flip)
    with `f14` features, plus Causal Lag-2 duplicate-frame fallback (`FM-05` guard).
    For `t = 0`, outputs exact zeros (`frame_diff == 0.00e+00`).
    """

    def __init__(self, in_ch: int = 192, corr_dim: int = 48, max_disp: int = 2):
        super().__init__()
        self.max_disp = int(max_disp)
        self.k_size = 2 * self.max_disp + 1
        self.num_disp = self.k_size * self.k_size
        self.out_channels = self.num_disp + 3
        half_c = corr_dim // 2
        # Pure per-frame 2D spatial stem (224 -> 56 -> 14): zero temporal mixing across T
        self.spatial_2d = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=4, padding=2, bias=False),
            nn.GroupNorm(6, 24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, half_c, kernel_size=3, stride=4, padding=1, bias=False),
            nn.GroupNorm(4, half_c),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Conv2d(in_ch, corr_dim - half_c, kernel_size=1, bias=False)

    def forward(self, frames_btchw: torch.Tensor, f14_btchw: torch.Tensor) -> torch.Tensor:
        """Compute `(B, T, 28, 14, 14)` strictly causal correlation + signed velocity volume."""
        b, t, c, h, w = f14_btchw.shape
        if t <= 1:
            return f14_btchw.new_zeros((b, t, self.out_channels, h, w))

        s2d = self.spatial_2d(frames_btchw.reshape(b * t, 3, frames_btchw.shape[-2], frames_btchw.shape[-1]))
        if s2d.shape[-2] != h or s2d.shape[-1] != w:
            s2d = F.adaptive_avg_pool2d(s2d, (h, w))
        z3d = self.proj(f14_btchw.reshape(b * t, c, h, w))
        z = F.normalize(torch.cat([s2d, z3d], dim=1).float(), dim=1, eps=1e-6).view(b, t, -1, h, w)
        d_c = z.shape[2]

        # Causal Lag-2 fallback when consecutive frames are duplicated (|x[t] - x[t-1]| ~ 0, FM-05)
        z_prev_seq = z[:, :-1]
        if t >= 3:
            frame_dup = (
                (frames_btchw[:, 2:] - frames_btchw[:, 1:-1]).abs().float().mean(dim=(2, 3, 4), keepdim=True) < 1e-3
            )
            z_prev_alt = torch.where(frame_dup, z[:, :-2], z[:, 1:-1])
            z_prev_seq = torch.cat([z[:, 0:1], z_prev_alt], dim=1)

        z_curr = z[:, 1:].reshape(b * (t - 1), d_c, h, w)
        z_prev = z_prev_seq.reshape(b * (t - 1), d_c, h, w)
        patches = F.unfold(z_prev, kernel_size=self.k_size, padding=self.max_disp).view(
            b * (t - 1), d_c, self.num_disp, h, w
        )
        corr = (z_curr.unsqueeze(2) * patches).sum(dim=1)  # (B*(T-1), 25, H, W)

        probs = torch.softmax(12.0 * corr, dim=1)
        dx_grid, dy_grid = _get_corr_disp_grid(self.max_disp, f14_btchw.device)
        vx = -(probs * dx_grid).sum(dim=1, keepdim=True)
        vy = -(probs * dy_grid).sum(dim=1, keepdim=True)
        mag = (vx * vx + vy * vy + 1e-6).sqrt() - 1e-3

        step_out = torch.cat([corr, vx, vy, mag], dim=1).view(b, t - 1, self.out_channels, h, w)
        zero_t0 = step_out.new_zeros((b, 1, self.out_channels, h, w))
        return torch.cat([zero_t0, step_out], dim=1).to(dtype=f14_btchw.dtype)


def _get_causal_ema_matrix(t: int, device: torch.device) -> torch.Tensor:
    key = (t, device)
    mat = _CAUSAL_EMA_CACHE.get(key)
    if mat is None:
        alpha = 0.72
        m_cpu = torch.zeros((t, t), dtype=torch.float32)
        m_cpu[0, 0] = 1.0
        for ti in range(1, t):
            if ti == 1:
                m_cpu[ti, 0] = 1.0
            else:
                m_cpu[ti] = alpha * m_cpu[ti - 1]
                m_cpu[ti, ti - 1] += 1.0 - alpha
        mat = m_cpu.to(device=device)
        _CAUSAL_EMA_CACHE[key] = mat
    return mat


def compute_causal_bg_residual_frames(
    frames_btchw: torch.Tensor,
) -> torch.Tensor:
    """Compute strictly past-only causal EMA background subtraction `x_t - B_t` `(B, T, 3, H, W)`.

    Strictly frame-causal: `B_0 = x_0` (so residual at `t=0` is `0`), and for `t >= 1`, `B_t` is a
    causal exponential moving average of `x_{0 .. t-1}` ONLY (`frame_diff == 0.00e+00`)!
    Vectorized across `T` using a cached lower-triangular causal EMA matrix (CUDA Graph safe).
    """
    b, t, c, h, w = frames_btchw.shape
    if t <= 1:
        return torch.zeros_like(frames_btchw)
    w_mat = _get_causal_ema_matrix(t, frames_btchw.device)
    flat = frames_btchw.detach().reshape(b, t, c * h * w).float()
    bg = torch.matmul(w_mat.unsqueeze(0), flat).view(b, t, c, h, w).to(dtype=frames_btchw.dtype)
    return frames_btchw - bg


def extract_causal_motion_zoom(
    frames_btchw: torch.Tensor,
    roi_boxes_b4: torch.Tensor,
    roi_confs_b: torch.Tensor,
    input_mode: torch.Tensor | int = 0,
    out_size: int = 112,
) -> torch.Tensor:
    """Input-space 6-channel Causal Motion-Tube Zoom `(B, T, 6, out_size, out_size)` via `F.grid_sample`.

    Channels `[0:3]` = zoomed RGB appearance; Channels `[3:6]` = zoomed causal background-subtracted
    foreground residual (`x_t - B_t`), physically cancelling static parking-lot/wall backgrounds!
    """
    b, t, _, h, w = frames_btchw.shape
    device = frames_btchw.device
    if isinstance(input_mode, int):
        is_crop = torch.full((b, 1), input_mode == 1, device=device, dtype=torch.bool)
    else:
        is_crop = (input_mode.to(device=device, dtype=torch.long).view(b, 1) == 1)

    fg_res = compute_causal_bg_residual_frames(frames_btchw)  # (B, T, 3, H, W)
    six_ch = torch.cat([frames_btchw, fg_res], dim=2)  # (B, T, 6, H, W)

    # Tighten full-frame motion box to [0.22, 0.58] side length so distant MEVA actors get ~3.5x-4.5x magnification
    bx = roi_boxes_b4.float()
    cx = 0.5 * (bx[:, 0] + bx[:, 2])
    cy = 0.5 * (bx[:, 1] + bx[:, 3])
    bw = (bx[:, 2] - bx[:, 0]).clamp(0.22, 0.58)
    bh = (bx[:, 3] - bx[:, 1]).clamp(0.22, 0.58)
    conf = roi_confs_b.float().clamp(0.0, 1.0)
    cx_eff = conf * cx + (1.0 - conf) * 0.5
    cy_eff = conf * cy + (1.0 - conf) * 0.5
    bw_eff = conf * bw + (1.0 - conf) * 0.68
    bh_eff = conf * bh + (1.0 - conf) * 0.68

    half_w = 0.5 * bw_eff
    half_h = 0.5 * bh_eff
    cx_eff = cx_eff.clamp(half_w, 1.0 - half_w)
    cy_eff = cy_eff.clamp(half_h, 1.0 - half_h)
    full_zoom = torch.stack([cx_eff - half_w, cy_eff - half_h, cx_eff + half_w, cy_eff + half_h], dim=-1)

    crop_def = torch.cat(
        [
            torch.full((b, 1), 0.12, device=device, dtype=torch.float32),
            torch.full((b, 1), 0.10, device=device, dtype=torch.float32),
            torch.full((b, 1), 0.88, device=device, dtype=torch.float32),
            torch.full((b, 1), 0.88, device=device, dtype=torch.float32),
        ],
        dim=-1,
    )
    c_bw = (bx[:, 2] - bx[:, 0]).clamp(0.48, 0.76)
    c_bh = (bx[:, 3] - bx[:, 1]).clamp(0.48, 0.76)
    c_cx = cx.clamp(0.5 * c_bw, 1.0 - 0.5 * c_bw)
    c_cy = cy.clamp(0.5 * c_bh, 1.0 - 0.5 * c_bh)
    crop_peak = torch.stack([c_cx - 0.5 * c_bw, c_cy - 0.5 * c_bh, c_cx + 0.5 * c_bw, c_cy + 0.5 * c_bh], dim=-1)
    w_c = (0.45 * conf).unsqueeze(-1)
    crop_zoom = (1.0 - w_c) * crop_def + w_c * crop_peak

    z_box = torch.where(is_crop, crop_zoom, full_zoom)  # (B, 4) in [0, 1]
    gx0 = z_box[:, 0] * 2.0 - 1.0
    gy0 = z_box[:, 1] * 2.0 - 1.0
    gx1 = z_box[:, 2] * 2.0 - 1.0
    gy1 = z_box[:, 3] * 2.0 - 1.0

    steps = torch.linspace(0.0, 1.0, out_size, device=device, dtype=torch.float32)
    xs = gx0.unsqueeze(1) + (gx1 - gx0).unsqueeze(1) * steps.unsqueeze(0)
    ys = gy0.unsqueeze(1) + (gy1 - gy0).unsqueeze(1) * steps.unsqueeze(0)
    grid_x = xs.unsqueeze(1).expand(b, out_size, out_size)
    grid_y = ys.unsqueeze(2).expand(b, out_size, out_size)
    grid = torch.stack([grid_x, grid_y], dim=-1)
    grid_bt = grid.unsqueeze(1).expand(b, t, out_size, out_size, 2).reshape(b * t, out_size, out_size, 2)

    flat_in = six_ch.reshape(b * t, 6, h, w)
    zoomed = F.grid_sample(flat_in, grid_bt.to(dtype=flat_in.dtype), mode="bilinear", align_corners=False)
    return zoomed.view(b, t, 6, out_size, out_size)


class CausalMotionZoomEncoder(nn.Module):
    """Lightweight Strictly Causal 6-Channel Motion-Tube Zoom Encoder (`112 -> 28 -> 14 -> 7`).

    Ingests `[zoomed_RGB, zoomed_causal_BG_residual]` at `112x112` so small distant actors (MEVA) and
    hand-object interactions (Cafe/IKEA) are encoded with static backgrounds cancelled out.
    """

    def __init__(self, base_ch: int = 48, out_dim: int = 384):
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4
        self.stem = nn.Sequential(
            nn.Conv3d(6, c1, kernel_size=(1, 5, 5), stride=(1, 2, 2), padding=(0, 2, 2), bias=False),
            PerFrameGroupNorm(c1),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )  # 112 -> 28
        self.block1 = CausalResidual2Plus1DBlock(c1, c2, stride_s=2, k_t=3, use_se=True)  # 28 -> 14
        self.block2 = CausalResidual2Plus1DBlock(c2, c3, stride_s=2, k_t=3, use_se=True)  # 14 -> 7
        self.proj_out = nn.Conv3d(c3, out_dim, kernel_size=1, bias=False)
        self.norm_out = PerFrameGroupNorm(out_dim)

    def forward(self, zoom_bt6hw: torch.Tensor) -> torch.Tensor:
        """Encode `(B, T, 6, 112, 112)` -> `(B, T, out_dim, 7, 7)`."""
        x = zoom_bt6hw.permute(0, 2, 1, 3, 4).contiguous()  # (B, 6, T, 112, 112)
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = F.silu(self.norm_out(self.proj_out(h)))
        return h.permute(0, 2, 1, 3, 4).contiguous()


def compute_causal_motion_maps(
    frames_btchw: torch.Tensor,
    grid_n: int = 14,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly causal per-frame 14x14 motion map `(B, T, 14, 14)` and segment motion stats `(B, 4)`."""
    b, t, _, h, w = frames_btchw.shape
    device = frames_btchw.device

    per_frame_diff = torch.zeros((b, t, h, w), device=device, dtype=torch.float32)
    if t > 1:
        per_frame_diff[:, 1:] = (frames_btchw[:, 1:] - frames_btchw[:, :-1]).abs().float().mean(dim=2)

    # Mask letterbox black bars strictly per frame (zero temporal leakage!)
    non_black = (frames_btchw.float().mean(dim=2) > -0.92).float()  # (B, T, H, W)
    per_frame_diff = per_frame_diff * non_black

    m14 = F.adaptive_avg_pool2d(
        per_frame_diff.reshape(b * t, 1, h, w), (grid_n, grid_n)
    ).view(b, t, grid_n, grid_n)

    # Segment-level summary stats: [mean_diff, peak_gap, active_area_ratio, temporal_peak]
    seg_m = m14[:, 1:].mean(dim=1) if t > 1 else m14[:, 0]  # (B, 14, 14)
    flat_seg = seg_m.reshape(b, -1)
    mean_e = flat_seg.mean(dim=-1)
    max_e = flat_seg.amax(dim=-1)
    med_e = flat_seg.median(dim=-1).values
    peak_gap = (max_e - med_e).clamp_min(0.0)
    active_area = (flat_seg > (med_e.unsqueeze(-1) + 0.045)).float().mean(dim=-1)
    frame_peaks = m14.reshape(b, t, -1).amax(dim=-1).amax(dim=-1)
    motion_stats = torch.stack([mean_e, peak_gap, active_area, frame_peaks], dim=-1)  # (B, 4)
    return m14, motion_stats


def locate_multipeak_roi_boxes(
    seg_m14: torch.Tensor,
    max_peaks: int = 2,
    noise_thresh: float = 0.052,
    min_half: float = 0.18,
    max_half: float = 0.58,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2D-NMS Multi-Peak Foreground ROI box locator `(B, max_peaks, 4)` in `[0, 1]` `[x0, y0, x1, y1]`."""
    b, grid_n, _ = seg_m14.shape
    device = seg_m14.device
    flat_all = seg_m14.reshape(b, -1)
    med_e = flat_all.median(dim=-1).values

    coords = torch.linspace(-1.0, 1.0, grid_n, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx_flat = gx.reshape(1, -1)
    gy_flat = gy.reshape(1, -1)

    remaining = seg_m14.clone()
    boxes_out: list[torch.Tensor] = []
    confs_out: list[torch.Tensor] = []

    prev_cx = torch.zeros((b,), device=device, dtype=torch.float32)
    prev_cy = torch.zeros((b,), device=device, dtype=torch.float32)
    prev_half = torch.full((b,), 0.55, device=device, dtype=torch.float32)

    for p_idx in range(max_peaks):
        rem_flat = remaining.reshape(b, -1)
        p_max, p_argmax = rem_flat.max(dim=-1)
        p_gap = (p_max - med_e).clamp_min(0.0)
        z_conf = torch.sigmoid(18.0 * (p_gap - noise_thresh))
        confs_out.append(z_conf)

        py_cell = (p_argmax // grid_n).float()
        px_cell = (p_argmax % grid_n).float()
        px_norm = -1.0 + 2.0 * px_cell / float(grid_n - 1)
        py_norm = -1.0 + 2.0 * py_cell / float(grid_n - 1)

        dist2 = (gx_flat - px_norm.unsqueeze(-1)) ** 2 + (gy_flat - py_norm.unsqueeze(-1)) ** 2
        local_win = torch.exp(-dist2 / (2.0 * 0.42 * 0.42))
        local_scores = (rem_flat - med_e.unsqueeze(-1)).clamp_min(0.0) * local_win
        local_probs = torch.softmax(18.0 * local_scores, dim=-1)

        cx_loc = (local_probs * gx_flat).sum(dim=-1)
        cy_loc = (local_probs * gy_flat).sum(dim=-1)
        sx = ((local_probs * (gx_flat - cx_loc.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
        sy = ((local_probs * (gy_flat - cy_loc.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
        half_loc = torch.maximum(2.1 * sx, 2.1 * sy).clamp(min_half, max_half)

        if p_idx == 0:
            cx = cx_loc * z_conf
            cy = cy_loc * z_conf
            half = half_loc * z_conf + (1.0 - z_conf) * 1.0
            prev_cx, prev_cy, prev_half = cx, cy, half
        else:
            tight_half = (prev_half * 0.72).clamp(0.28, 0.56)
            use_p2 = (z_conf > 0.35).float()
            cx = use_p2 * cx_loc + (1.0 - use_p2) * prev_cx
            cy = use_p2 * cy_loc + (1.0 - use_p2) * prev_cy
            half = use_p2 * half_loc + (1.0 - use_p2) * tight_half

        cx = cx.clamp(-1.0 + half, 1.0 - half)
        cy = cy.clamp(-1.0 + half, 1.0 - half)

        # Suppress current peak neighborhood on the 14x14 grid for next peak
        sup_d2 = (gx_flat - cx.unsqueeze(-1)) ** 2 + (gy_flat - cy.unsqueeze(-1)) ** 2
        sup_mask = (sup_d2 > (half.unsqueeze(-1) * 0.85) ** 2).float().view(b, grid_n, grid_n)
        remaining = remaining * sup_mask

        x0 = ((cx - half) * 0.5 + 0.5).clamp(0.0, 1.0)
        y0 = ((cy - half) * 0.5 + 0.5).clamp(0.0, 1.0)
        x1 = ((cx + half) * 0.5 + 0.5).clamp(0.0, 1.0)
        y1 = ((cy + half) * 0.5 + 0.5).clamp(0.0, 1.0)
        boxes_out.append(torch.stack([x0, y0, x1, y1], dim=-1))

    return torch.stack(boxes_out, dim=1), torch.stack(confs_out, dim=1)


def sample_feature_roi_grid(
    feat_bchw: torch.Tensor,
    boxes_b4: torch.Tensor,
    out_grid: int = 2,
) -> torch.Tensor:
    """Pure-PyTorch RoIAlign equivalent via `F.grid_sample`: `(B, C, H, W)` + `(B, 4)` -> `(B, out_grid^2, C)`."""
    b, _, _, _ = feat_bchw.shape
    device = feat_bchw.device
    # boxes_b4 in [0, 1] -> convert to [-1, 1] grid coordinates
    x0 = boxes_b4[:, 0] * 2.0 - 1.0
    y0 = boxes_b4[:, 1] * 2.0 - 1.0
    x1 = boxes_b4[:, 2] * 2.0 - 1.0
    y1 = boxes_b4[:, 3] * 2.0 - 1.0

    steps = torch.linspace(0.25, 0.75, out_grid, device=device, dtype=torch.float32)  # (G,)
    xs = x0.unsqueeze(1) + (x1 - x0).unsqueeze(1) * steps.unsqueeze(0)  # (B, G)
    ys = y0.unsqueeze(1) + (y1 - y0).unsqueeze(1) * steps.unsqueeze(0)  # (B, G)

    grid_x = xs.unsqueeze(1).expand(b, out_grid, out_grid)
    grid_y = ys.unsqueeze(2).expand(b, out_grid, out_grid)
    grid = torch.stack([grid_x, grid_y], dim=-1).to(dtype=feat_bchw.dtype)  # (B, G, G, 2)

    sampled = F.grid_sample(feat_bchw, grid, mode="bilinear", align_corners=True)  # (B, C, G, G)
    return sampled.flatten(2).transpose(1, 2).contiguous()  # (B, G*G, C)


class DualPathSpatialRouter(nn.Module):
    """Unified Single-Space Geometry-Aware Spatial Router (`v2-exp-005`, FM-14 fix).

    Produces ONE shared 32-token visual space (`8` causal frame tokens + `24` spatial/ROI/delta tokens)
    using identical projection weights for BOTH `input_mode=0` (`full_frame`) and `input_mode=1`
    (`person_crop`), eliminating dataset-based vocabulary partitioning while preserving crisp crop geometry:
      - `16` Dense 4x4 spatial grid tokens (motion-weighted + mean for full-frame; mean + final for crop).
      - `4` Shared Feature-Space ROI tokens (`F.grid_sample` on `f14_peak` via shared `roi_proj`:
            Top-1 2D-NMS motion peak for full-frame; center torso/hands `[0.15, 0.15, 0.85, 0.85]` for crop).
      - `4` Shared Causal Local Motion-Delta tokens (`abs` + signed `f7[-1] - f7[0]` via shared `delta_proj`),
            providing direct temporal-order directional signal for reversed-frame grounding.
    """

    def __init__(self, c3: int = 192, dim: int = 384):
        super().__init__()
        self.dim = dim
        self.roi_proj = nn.Sequential(
            nn.Linear(c3, dim, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim, bias=False),
        )
        self.delta_proj = nn.Sequential(
            nn.Linear(dim * 2, dim, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim, bias=False),
        )
        self.frame_motion_gate = nn.Linear(dim + 1, 1)
        # Residual adapters for 112x112 Input-Space Causal Motion-Tube Zoom (zero-init output for warm-start!)
        self.zoom_spatial_proj = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim, bias=False),
        )
        self.zoom_delta_proj = nn.Sequential(
            nn.Linear(dim * 2, dim, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim, bias=False),
        )
        # Zero-init residual adapters for CausalLocalCorrelation2d (28-ch @ 14x14)
        self.corr_frame_proj = nn.Sequential(
            nn.Linear(28, dim // 2, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(dim // 2, dim, bias=False),
        )
        self.corr_delta_proj = nn.Sequential(
            nn.Linear(28 * 4, dim, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim, bias=False),
        )
        self.reset_zoom_zero_init()

    def reset_zoom_zero_init(self) -> None:
        with torch.no_grad():
            nn.init.zeros_(self.zoom_spatial_proj[-1].weight)
            nn.init.zeros_(self.zoom_delta_proj[-1].weight)
            nn.init.zeros_(self.corr_frame_proj[-1].weight)
            nn.init.zeros_(self.corr_delta_proj[-1].weight)

    def encode_strictly_causal_frame_tokens(
        self,
        f7: torch.Tensor,
        m14: torch.Tensor,
        corr_f14: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Strictly causal per-frame spatial-motion pooled tokens `(B, T, D)`.

        Frame `t` uses ONLY `f7[:, t]`, `m14[:, t]`, and `corr_f14[:, t]` (zero future information).
        """
        b, t, _, h, w = f7.shape
        m7 = F.adaptive_avg_pool2d(m14.reshape(b * t, 1, 14, 14), (h, w)).view(b, t, 1, h, w)
        f7_flat = f7.flatten(3).transpose(2, 3)  # (B, T, H*W, D)
        m7_flat = m7.flatten(3).transpose(2, 3).to(dtype=f7.dtype)  # (B, T, H*W, 1)
        attn_logits = self.frame_motion_gate(torch.cat([f7_flat, m7_flat], dim=-1)).squeeze(-1)  # (B, T, H*W)
        attn_w = torch.softmax(attn_logits.float(), dim=-1).to(dtype=f7.dtype).unsqueeze(-1)
        tok = (f7_flat * attn_w).sum(dim=2)  # (B, T, D)
        if corr_f14 is not None:
            ch, cw = corr_f14.shape[-2], corr_f14.shape[-1]
            if m14.shape[-2] == ch and m14.shape[-1] == cw:
                m_corr = m14
            else:
                m_corr = F.adaptive_avg_pool2d(
                    m14.reshape(b * t, 1, m14.shape[-2], m14.shape[-1]), (ch, cw)
                ).view(b, t, ch, cw)
            m14_w = torch.softmax((m_corr.flatten(2) * 10.0).float(), dim=-1).to(dtype=f7.dtype).unsqueeze(2)
            c_pool = (corr_f14.flatten(3) * m14_w).sum(dim=-1)  # (B, T, 28)
            tok = tok + self.corr_frame_proj(c_pool)
        return tok

    def forward(
        self,
        f14: torch.Tensor,
        f7: torch.Tensor,
        m14: torch.Tensor,
        input_mode: torch.Tensor | int = 0,
        valid_mask: torch.Tensor | None = None,
        zoom_f7: torch.Tensor | None = None,
        corr_f14: torch.Tensor | None = None,
        precomputed_rois: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build unified `frame_tokens (B, T, D)` + `spatial_tokens (B, 24, D)` with shared projections."""
        b, t, d, _, _ = f7.shape
        device = f7.device
        dtype = f7.dtype

        if isinstance(input_mode, int):
            mode_t = torch.full((b,), input_mode, device=device, dtype=torch.long)
        else:
            mode_t = input_mode.to(device=device, dtype=torch.long).view(b)

        frame_tokens = self.encode_strictly_causal_frame_tokens(f7, m14, corr_f14=corr_f14)  # (B, T, D)

        seg_m14 = m14[:, 1:].mean(dim=1) if t > 1 else m14[:, 0]  # (B, 14, 14)
        if precomputed_rois is not None:
            roi_boxes_all, roi_confs = precomputed_rois
        else:
            roi_boxes_all, roi_confs = locate_multipeak_roi_boxes(seg_m14, max_peaks=2)  # (B, 2, 4), (B, 2)

        pe_4x4 = sinusoidal_encoding_2d(4, 4, d, device=device, dtype=dtype).unsqueeze(0)  # (1, 16, D)
        pe_2x2 = sinusoidal_encoding_2d(2, 2, d, device=device, dtype=dtype).unsqueeze(0)  # (1, 4, D)

        is_crop = (mode_t == 1).view(b, 1, 1)
        is_crop_4d = (mode_t == 1).view(b, 1, 1, 1)

        # Mask letterbox black bars when pooling spatial features so 16:9 bars never dilute f7
        if valid_mask is not None:
            vm_f = valid_mask.float()
            fh, fw = f7.shape[-2], f7.shape[-1]
            v7 = F.adaptive_avg_pool2d(vm_f.reshape(b * t, 1, vm_f.shape[-2], vm_f.shape[-1]), (fh, fw)).view(
                b, t, 1, fh, fw
            )
            f7_masked = f7 * (v7 > 0.20).to(dtype=dtype)
            # Estimate vertical active content bounds [y0, y1] per sample to avoid black letterbox strips
            row_valid = vm_f.mean(dim=(1, 3)) > 0.15  # (B, H)
            h_px = row_valid.shape[1]
            y_idx = torch.linspace(0.0, 1.0, h_px, device=device, dtype=roi_boxes_all.dtype).unsqueeze(0)
            y_min = torch.where(row_valid, y_idx, torch.ones_like(y_idx)).amin(dim=1)
            y_max = torch.where(row_valid, y_idx, torch.zeros_like(y_idx)).amax(dim=1)
            has_valid = row_valid.any(dim=1)
            y_min = torch.where(has_valid, y_min, torch.zeros_like(y_min))
            y_max = torch.where(has_valid, (y_max).clamp_min(y_min + 0.25), torch.ones_like(y_max))
        else:
            f7_masked = f7
            y_min = torch.zeros((b,), device=device, dtype=roi_boxes_all.dtype)
            y_max = torch.ones((b,), device=device, dtype=roi_boxes_all.dtype)

        # 1. Unified 4x4 Spatial Grid (16 tokens) — geometry-adapted aggregation in the SAME f7 space
        frame_e = m14.reshape(b, t, -1).mean(dim=-1)  # (B, T)
        t_weights = torch.softmax((frame_e * 8.0).float(), dim=-1).to(dtype=dtype)  # (B, T)
        f7_mean = f7_masked.mean(dim=1)
        f7_full = 0.55 * (f7_masked * t_weights.view(b, t, 1, 1, 1)).sum(dim=1) + 0.45 * f7_mean
        f7_crop = 0.65 * f7_mean + 0.35 * f7_masked[:, -1]
        f7_agg = torch.where(is_crop_4d, f7_crop, f7_full)
        grid_16 = F.adaptive_avg_pool2d(f7_agg, (4, 4)).flatten(2).transpose(1, 2) + pe_4x4  # (B, 16, D)

        # 2. Shared Feature-Space ROI (4 tokens) via `self.roi_proj` for BOTH modes
        peak_fi = frame_e[:, 1:].argmax(dim=-1) + 1 if t > 1 else torch.zeros((b,), device=device, dtype=torch.long)
        gather_idx = peak_fi.view(b, 1, 1, 1, 1).expand(b, 1, f14.shape[2], f14.shape[3], f14.shape[4])
        f14_peak = torch.gather(f14, dim=1, index=gather_idx).squeeze(1)  # (B, C3, 14, 14)

        cy0 = (y_min + 0.12 * (y_max - y_min)).clamp(0.0, 0.85)
        cy1 = (y_max - 0.12 * (y_max - y_min)).clamp(0.15, 1.0)
        crop_center_box = torch.stack(
            [torch.full_like(cy0, 0.14), cy0, torch.full_like(cy1, 0.86), torch.maximum(cy1, cy0 + 0.25)],
            dim=-1,
        )
        # Blend subtle motion focus into crop box when clear hand/head motion peak is present
        m_conf = roi_confs[:, 0:1].to(dtype=roi_boxes_all.dtype)
        crop_guided_box = 0.70 * crop_center_box + 0.30 * (m_conf * roi_boxes_all[:, 0] + (1.0 - m_conf) * crop_center_box)
        sample_box = torch.where((mode_t == 1).view(b, 1), crop_guided_box, roi_boxes_all[:, 0])
        roi_4 = self.roi_proj(sample_feature_roi_grid(f14_peak, sample_box, out_grid=2)) + pe_2x2  # (B, 4, D)

        # 3. Multi-Scale Causal Directional Motion-Delta (4 tokens) via `self.delta_proj`
        if t > 1:
            step_diff = f7_masked[:, 1:] - f7_masked[:, :-1]
            abs_delta = step_diff.abs().mean(dim=1)  # (B, D, 7, 7)
            mid = max(1, t // 2)
            half_shift = f7_masked[:, mid:].mean(dim=1) - f7_masked[:, :mid].mean(dim=1)
            end_shift = f7_masked[:, -1] - f7_masked[:, 0]
            # Strictly antisymmetric under temporal reversal even when boundary frames repeat
            signed_delta = 0.65 * half_shift + 0.35 * end_shift  # (B, D, 7, 7)
        else:
            abs_delta = torch.zeros_like(f7_masked[:, 0])
            signed_delta = torch.zeros_like(f7_masked[:, 0])
        abs_2x2 = F.adaptive_avg_pool2d(abs_delta, (2, 2)).flatten(2).transpose(1, 2)  # (B, 4, D)
        sig_2x2 = F.adaptive_avg_pool2d(signed_delta, (2, 2)).flatten(2).transpose(1, 2)  # (B, 4, D)
        delta_4 = self.delta_proj(torch.cat([abs_2x2, sig_2x2], dim=-1)) + pe_2x2  # (B, 4, D)

        # Fuse high-definition 112x112 Causal Motion-Tube Zoom features when supplied
        if zoom_f7 is not None:
            zf_agg = 0.60 * (zoom_f7 * t_weights.view(b, t, 1, 1, 1)).sum(dim=1) + 0.40 * zoom_f7.mean(dim=1)
            z_grid_16 = F.adaptive_avg_pool2d(zf_agg, (4, 4)).flatten(2).transpose(1, 2)  # (B, 16, D)
            grid_16 = grid_16 + self.zoom_spatial_proj(z_grid_16)
            if t > 1:
                z_abs = (zoom_f7[:, 1:] - zoom_f7[:, :-1]).abs().mean(dim=1)
                mid_z = max(1, t // 2)
                z_sig = 0.65 * (zoom_f7[:, mid_z:].mean(dim=1) - zoom_f7[:, :mid_z].mean(dim=1)) + 0.35 * (
                    zoom_f7[:, -1] - zoom_f7[:, 0]
                )
            else:
                z_abs = torch.zeros_like(zoom_f7[:, 0])
                z_sig = torch.zeros_like(zoom_f7[:, 0])
            z_abs_2x2 = F.adaptive_avg_pool2d(z_abs, (2, 2)).flatten(2).transpose(1, 2)
            z_sig_2x2 = F.adaptive_avg_pool2d(z_sig, (2, 2)).flatten(2).transpose(1, 2)
            delta_4 = delta_4 + self.zoom_delta_proj(torch.cat([z_abs_2x2, z_sig_2x2], dim=-1))

        # Fuse signed 14x14 Causal Local Correlation velocity split into First-Half vs Second-Half
        if corr_f14 is not None:
            if t > 1:
                c_valid = corr_f14[:, 1:]
                mid_c = max(1, c_valid.shape[1] // 2)
                c_first = c_valid[:, :mid_c].mean(dim=1)  # (B, 28, 14, 14)
                c_second = c_valid[:, mid_c:].mean(dim=1)  # (B, 28, 14, 14)
            else:
                c_first = corr_f14[:, 0]
                c_second = corr_f14[:, 0]
            c_56 = torch.cat([c_first, c_second], dim=1)  # (B, 56, 14, 14)
            c_roi_2x2 = sample_feature_roi_grid(c_56, sample_box, out_grid=2)  # (B, 4, 56)
            c_glb_2x2 = F.adaptive_avg_pool2d(c_56, (2, 2)).flatten(2).transpose(1, 2)  # (B, 4, 56)
            delta_4 = delta_4 + self.corr_delta_proj(torch.cat([c_roi_2x2, c_glb_2x2], dim=-1))

        # Extract detached static camera-background signature (inverse-motion weighted) for orthogonalization
        w_static = torch.softmax((-10.0 * frame_e).float(), dim=-1).to(dtype=dtype)  # (B, T)
        bg_map = (f7_masked * w_static.view(b, t, 1, 1, 1)).sum(dim=1)  # (B, D, 7, 7)
        bg_vec = bg_map.mean(dim=(-2, -1)).detach()  # (B, D)

        spatial_tokens = torch.cat([grid_16, roi_4, delta_4], dim=1)  # (B, 24, D)

        # Past-only frame-0 static counterfactual spatial tokens (0 extra CNN cost for Static-BG Contrastive Decoding!)
        grid_16_stat = F.adaptive_avg_pool2d(f7_masked[:, 0], (4, 4)).flatten(2).transpose(1, 2) + pe_4x4
        roi_4_stat = self.roi_proj(sample_feature_roi_grid(f14[:, 0], crop_center_box, out_grid=2)) + pe_2x2
        delta_4_stat = pe_2x2.expand(b, 4, d)
        static_spatial_tokens = torch.cat([grid_16_stat, roi_4_stat, delta_4_stat], dim=1)  # (B, 24, D)

        # For person_crop, effective reported ROI box is the full crop [0, 0, 1, 1] (CUDA Graph safe, 0 H2D copy)
        full_box = torch.cat(
            [
                torch.zeros((1, 1, 2), device=device, dtype=roi_boxes_all.dtype),
                torch.ones((1, 1, 2), device=device, dtype=roi_boxes_all.dtype),
            ],
            dim=-1,
        )
        roi_boxes_eff = torch.where(is_crop, full_box.expand(b, 2, 4), roi_boxes_all)

        return {
            "frame_tokens": frame_tokens,  # (B, T, D)
            "spatial_tokens": spatial_tokens,  # (B, 24, D)
            "static_spatial_tokens": static_spatial_tokens,  # (B, 24, D)
            "roi_boxes_all": roi_boxes_eff,  # (B, 2, 4)
            "roi_boxes": roi_boxes_eff[:, 0],  # (B, 4)
            "bg_vec": bg_vec,  # (B, D) detached static camera-background vector
        }
