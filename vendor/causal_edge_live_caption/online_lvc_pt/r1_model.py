"""Stage 2 R1: Strictly causal per-person action recognition head (CLIP crop + trajectory + optional pose).

One-way dependency: imports pure primitives (`CausalEncoderBlock`, `RMSNorm`, `grad_reverse`) from
`online_lvc_v2.layers` (AGENTS.md §3b.6). No pretrained weights are loaded here.

Strict causality (AGENTS.md §3b.3):
  - `causal_forward_fill_det` carries forward ONLY from `s <= t` (never from future `s > t`).
  - `causal_ema_smooth_traj` smooths raw boxes strictly left-to-right (`0..t`).
  - `camera_invariant_trajectory` uses only frames `0` (or first valid step `<= t`) and `t-1..t`.
  - `causal_frame_diff` uses only `x[t] - x[t-1]` (zero at `t=0`).
  - Temporal stacks use `CausalEncoderBlock(..., is_causal=True)`.
  - Per-step logits `[B, T, C]` at step `t` have zero dependence on frames `t+1..T-1`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm, grad_reverse

TRAJ_FEAT_DIM = 12


def causal_forward_fill_det(
    det_cls: np.ndarray,
    full_cls: np.ndarray,
    det_traj: np.ndarray,
    det_matched_frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct strictly causal `[N, T, D]` appearance and `[N, T, 8]` trajectory from `det_matched_frames`.

    For each event and step `t`:
      - If `det_matched_frames[t]` is True: keep live detection crop `det_cls[t]` and box `det_traj[t, :4]`.
      - Else if any `s < t` was matched: forward-fill crop and box from the most recent matched `s < t`.
      - Else (no detection observed yet at `<= t`): fall back to `full_cls[t]` and zero box `[0, 0, 0, 0]`.
    Causal velocities `dcx, dcy, dw, dh` are recomputed strictly from `t` and `t-1`.
    """
    n_ev, t_len, _ = det_cls.shape
    out_cls = np.empty_like(det_cls)
    out_traj = np.zeros_like(det_traj)
    for i in range(n_ev):
        last_s = -1
        for t in range(t_len):
            if bool(det_matched_frames[i, t]):
                last_s = t
                out_cls[i, t] = det_cls[i, t]
                out_traj[i, t, :4] = det_traj[i, t, :4]
            elif last_s >= 0:
                out_cls[i, t] = det_cls[i, last_s]
                out_traj[i, t, :4] = det_traj[i, last_s, :4]
            else:
                out_cls[i, t] = full_cls[i, t]
            if t > 0 and last_s >= 0 and (out_traj[i, t - 1, 2] > 1e-4 and out_traj[i, t - 1, 3] > 1e-4):
                out_traj[i, t, 4:8] = out_traj[i, t, :4] - out_traj[i, t - 1, :4]
    return out_cls, out_traj


def causal_ema_smooth_traj(
    raw_traj: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    alpha: float = 0.65,
) -> torch.Tensor:
    """Strictly causal EMA smoothing of raw `[B, T, 8]` box `(cx, cy, w, h)` + recomputed causal deltas.

    `alpha=1.0` returns `raw_traj` unchanged. Only updates EMA on valid frames (or all non-zero boxes
    when `valid_mask` is None), damping single-frame detector jitter without any future lookahead.
    """
    if alpha >= 0.999 or raw_traj.shape[1] <= 1:
        return raw_traj
    boxes = raw_traj[..., :4]
    has_box = (boxes[..., 2] > 1e-4) & (boxes[..., 3] > 1e-4)
    if valid_mask is not None:
        is_live = (valid_mask > 0.5) & has_box
    else:
        is_live = has_box

    bsz, t_len, _ = boxes.shape
    sm = torch.zeros_like(boxes)
    vel = torch.zeros_like(boxes)
    state = torch.zeros((bsz, 4), device=raw_traj.device, dtype=raw_traj.dtype)
    seen = torch.zeros((bsz,), device=raw_traj.device, dtype=torch.bool)
    for t in range(t_len):
        cur = boxes[:, t]
        live_t = is_live[:, t]
        first_t = live_t & (~seen)
        upd_t = live_t & seen
        next_state = torch.where(first_t.unsqueeze(-1), cur, state)
        next_state = torch.where(upd_t.unsqueeze(-1), alpha * cur + (1.0 - alpha) * state, next_state)
        seen_next = seen | live_t
        out_t = torch.where(seen_next.unsqueeze(-1), next_state, torch.zeros_like(next_state))
        sm[:, t] = out_t
        if t > 0:
            vel[:, t] = torch.where((seen_next & seen).unsqueeze(-1), out_t - sm[:, t - 1], torch.zeros_like(out_t))
        state = next_state
        seen = seen_next
    return torch.cat([sm, vel], dim=-1)


def camera_invariant_trajectory(
    raw_traj: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert raw causal `[B, T, 8]` box kinematics `[cx, cy, w, h, dcx, dcy, dw, dh]` -> `[B, T, 12]`.

    Removes absolute camera pixel coordinates `(cx, cy)` so features generalize across unseen cameras
    while remaining strictly causal (step `t` depends only on the first valid step `<= t` and `t-1..t`).
    """
    cx, cy, w, h = raw_traj[..., 0], raw_traj[..., 1], raw_traj[..., 2], raw_traj[..., 3]
    dcx, dcy, dw, dh = raw_traj[..., 4], raw_traj[..., 5], raw_traj[..., 6], raw_traj[..., 7]
    has_box = (w > 1e-4) & (h > 1e-4)
    valid = has_box.to(raw_traj.dtype)

    # Strictly causal first-valid anchor at each step t (only inspects 0..t, never > t).
    t_len = raw_traj.shape[1]
    if t_len == 1 or bool(has_box[:, 0].all()):
        cx0, cy0, w0, h0 = cx[..., :1], cy[..., :1], w[..., :1].clamp(min=1e-3), h[..., :1].clamp(min=1e-3)
    else:
        seen = torch.zeros_like(has_box[:, 0])
        a_cx = torch.zeros_like(cx[:, 0])
        a_cy = torch.zeros_like(cy[:, 0])
        a_w = torch.ones_like(w[:, 0]) * 1e-3
        a_h = torch.ones_like(h[:, 0]) * 1e-3
        cx0_l, cy0_l, w0_l, h0_l = [], [], [], []
        for t in range(t_len):
            first = has_box[:, t] & (~seen)
            a_cx = torch.where(first, cx[:, t], a_cx)
            a_cy = torch.where(first, cy[:, t], a_cy)
            a_w = torch.where(first, w[:, t].clamp(min=1e-3), a_w)
            a_h = torch.where(first, h[:, t].clamp(min=1e-3), a_h)
            seen = seen | has_box[:, t]
            cx0_l.append(a_cx)
            cy0_l.append(a_cy)
            w0_l.append(a_w)
            h0_l.append(a_h)
        cx0 = torch.stack(cx0_l, dim=1)
        cy0 = torch.stack(cy0_l, dim=1)
        w0 = torch.stack(w0_l, dim=1)
        h0 = torch.stack(h0_l, dim=1)

    rel_dx = (cx - cx0) * valid
    rel_dy = (cy - cy0) * valid
    rel_log_w = torch.log(w.clamp(min=1e-3) / w0) * valid
    rel_log_h = torch.log(h.clamp(min=1e-3) / h0) * valid

    speed = torch.sqrt((dcx * dcx + dcy * dcy).clamp(min=1e-12)) * valid
    aspect = torch.log(h.clamp(min=1e-3) / w.clamp(min=1e-3)) * valid
    d_aspect = torch.zeros_like(aspect)
    if aspect.shape[-1] > 1:
        d_aspect[..., 1:] = (aspect[..., 1:] - aspect[..., :-1]) * valid[..., 1:] * valid[..., :-1]

    # Distance to nearest image border (useful for enters/exits_scene without memorizing specific (x,y)).
    border = torch.minimum(torch.minimum(cx, 1.0 - cx), torch.minimum(cy, 1.0 - cy)).clamp(0.0, 0.5) * valid

    feats = torch.stack(
        [rel_dx, rel_dy, rel_log_w, rel_log_h, dcx, dcy, dw, dh, speed, aspect, d_aspect, border],
        dim=-1,
    )
    out = feats * valid.unsqueeze(-1)
    if valid_mask is not None:
        vm = valid_mask.to(raw_traj.dtype).clamp(0.0, 1.0)
        denom = torch.arange(1, t_len + 1, device=raw_traj.device, dtype=raw_traj.dtype).view(1, t_len)
        causal_rate = torch.cumsum(vm, dim=1) / denom
        out = torch.cat([out, vm.unsqueeze(-1), causal_rate.unsqueeze(-1)], dim=-1)
    return out


def causal_frame_diff(x: torch.Tensor) -> torch.Tensor:
    """Strictly causal backward difference `[B, T, D]`: `x[:, t] - x[:, t-1]` (`0` at `t=0`)."""
    diff = torch.zeros_like(x)
    if x.shape[1] > 1:
        diff[:, 1:] = x[:, 1:] - x[:, :-1]
    return diff


@dataclass(frozen=True)
class R1Config:
    num_classes: int = 22
    clip_dim: int = 1024
    traj_dim: int = TRAJ_FEAT_DIM
    pose_dim: int = 0
    scene_dim: int = 0
    d_model: int = 256
    traj_d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.3
    use_appearance: bool = True
    use_trajectory: bool = True
    use_temporal: bool = True
    use_clip_diff: bool = True
    fusion_mode: str = "early_sum"  # "early_sum" | "late_gated"
    use_valid_mask: bool = False
    ema_alpha: float = 1.0  # < 1.0 enables causal EMA box smoothing
    num_cameras_adv: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class R1PersonActionHead(nn.Module):
    """Causal temporal + multimodal fusion head for per-person action recognition."""

    def __init__(self, cfg: R1Config) -> None:
        super().__init__()
        if not cfg.use_appearance and not cfg.use_trajectory and cfg.pose_dim <= 0:
            raise ValueError("R1Config requires at least one enabled modality")
        if cfg.fusion_mode not in ("early_sum", "late_gated"):
            raise ValueError(f"Unsupported fusion_mode: {cfg.fusion_mode!r}")
        if cfg.fusion_mode == "late_gated" and not (cfg.use_appearance and cfg.use_trajectory):
            raise ValueError("late_gated fusion requires both use_appearance=True and use_trajectory=True")
        self.cfg = cfg
        d = cfg.d_model
        tr_in_dim = cfg.traj_dim + (2 if cfg.use_valid_mask else 0)

        if cfg.fusion_mode == "late_gated":
            dt = cfg.traj_d_model
            in_app = cfg.clip_dim * (2 if (cfg.use_temporal and cfg.use_clip_diff) else 1)
            self.app_norm = nn.LayerNorm(in_app)
            self.app_proj = nn.Sequential(
                nn.Dropout(cfg.dropout),
                nn.Linear(in_app, d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )
            self.app_blocks = nn.ModuleList(
                CausalEncoderBlock(dim=d, num_heads=cfg.num_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=64)
                for _ in range(cfg.num_layers)
            )
            self.app_out_norm = RMSNorm(d)
            self.app_head = nn.Linear(d, cfg.num_classes)

            self.traj_norm = nn.LayerNorm(tr_in_dim)
            self.traj_proj = nn.Sequential(
                nn.Linear(tr_in_dim, dt),
                nn.GELU(),
                nn.Dropout(cfg.dropout * 0.5),
            )
            self.traj_blocks = nn.ModuleList(
                CausalEncoderBlock(dim=dt, num_heads=max(2, cfg.num_heads // 2), dropout=cfg.dropout, use_rope=True, max_seq_len=64)
                for _ in range(cfg.num_layers)
            )
            self.traj_out_norm = RMSNorm(dt)
            self.traj_head = nn.Linear(dt, cfg.num_classes)

            # Reliability-aware per-class residual gate: starts conservatively closed (bias=-1.2)
            # so appearance is preserved when detector boxes are sparse or noisy.
            gate_in = d + dt + 2
            self.gate_mlp = nn.Sequential(
                nn.Linear(gate_in, dt),
                nn.GELU(),
                nn.Dropout(cfg.dropout * 0.5),
                nn.Linear(dt, cfg.num_classes),
            )
            nn.init.constant_(self.gate_mlp[-1].bias, -1.2)
            self.cam_head = nn.Linear(d, cfg.num_cameras_adv) if cfg.num_cameras_adv > 0 else None
            return

        if cfg.use_appearance:
            in_app = cfg.clip_dim * (2 if (cfg.use_temporal and cfg.use_clip_diff) else 1)
            self.app_norm = nn.LayerNorm(in_app)
            self.app_proj = nn.Sequential(
                nn.Dropout(cfg.dropout),
                nn.Linear(in_app, d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )
            self.app_gate = nn.Linear(d, d)

        if cfg.use_trajectory:
            self.traj_norm = nn.LayerNorm(tr_in_dim)
            self.traj_proj = nn.Sequential(
                nn.Linear(tr_in_dim, d // 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout * 0.5),
                nn.Linear(d // 2, d),
                nn.GELU(),
            )
            self.traj_gate = nn.Linear(d, d)

        if cfg.pose_dim > 0:
            self.pose_norm = nn.LayerNorm(cfg.pose_dim)
            self.pose_proj = nn.Sequential(
                nn.Linear(cfg.pose_dim, d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )
            self.pose_gate = nn.Linear(d, d)

        if cfg.scene_dim > 0:
            self.scene_norm = nn.LayerNorm(cfg.scene_dim)
            self.scene_proj = nn.Sequential(
                nn.Linear(cfg.scene_dim, d // 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout * 0.5),
                nn.Linear(d // 2, d),
                nn.GELU(),
            )
            self.scene_gate = nn.Linear(d, d)
            nn.init.constant_(self.scene_gate.bias, -1.5)

        self.fuse_norm = RMSNorm(d)
        if cfg.use_temporal:
            self.blocks = nn.ModuleList(
                CausalEncoderBlock(dim=d, num_heads=cfg.num_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=64)
                for _ in range(cfg.num_layers)
            )
        else:
            self.static_mlp = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )

        self.out_norm = RMSNorm(d)
        self.head = nn.Linear(d, cfg.num_classes)
        self.cam_head = nn.Linear(d, cfg.num_cameras_adv) if cfg.num_cameras_adv > 0 else None

    def _prepare_traj(self, traj_seq: torch.Tensor, valid_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(traj_features, reliability_2ch)` where `reliability_2ch` is `[valid_t, causal_valid_rate_t]`."""
        sm = causal_ema_smooth_traj(traj_seq, valid_mask=valid_mask, alpha=self.cfg.ema_alpha)
        vm = valid_mask
        if vm is None:
            vm = ((sm[..., 2] > 1e-4) & (sm[..., 3] > 1e-4)).to(sm.dtype)
        else:
            vm = vm.to(sm.dtype).clamp(0.0, 1.0)
        t_len = sm.shape[1]
        denom = torch.arange(1, t_len + 1, device=sm.device, dtype=sm.dtype).view(1, t_len)
        causal_rate = torch.cumsum(vm, dim=1) / denom
        rel_2ch = torch.stack([vm, causal_rate], dim=-1)
        tr_inv = camera_invariant_trajectory(sm, valid_mask=vm if self.cfg.use_valid_mask else None)
        return tr_inv, rel_2ch

    def _encode_modalities(
        self,
        clip_seq: torch.Tensor | None,
        traj_seq: torch.Tensor | None,
        pose_seq: torch.Tensor | None,
        valid_mask: torch.Tensor | None = None,
        scene_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        streams: list[torch.Tensor] = []
        if self.cfg.use_appearance:
            if clip_seq is None:
                raise ValueError("clip_seq required when use_appearance=True")
            if self.cfg.use_temporal and self.cfg.use_clip_diff:
                app_in = torch.cat([clip_seq, causal_frame_diff(clip_seq)], dim=-1)
            else:
                app_in = clip_seq
            h_app = self.app_proj(self.app_norm(app_in))
            streams.append(h_app * torch.sigmoid(self.app_gate(h_app)))

        if self.cfg.use_trajectory:
            if traj_seq is None:
                raise ValueError("traj_seq required when use_trajectory=True")
            tr_inv, _ = self._prepare_traj(traj_seq, valid_mask)
            h_tr = self.traj_proj(self.traj_norm(tr_inv))
            streams.append(h_tr * torch.sigmoid(self.traj_gate(h_tr)))

        if self.cfg.pose_dim > 0:
            if pose_seq is None:
                raise ValueError("pose_seq required when pose_dim > 0")
            h_p = self.pose_proj(self.pose_norm(pose_seq))
            streams.append(h_p * torch.sigmoid(self.pose_gate(h_p)))

        if self.cfg.scene_dim > 0 and scene_seq is not None:
            # Confidence-gated residual: last channel of scene_seq is calibration conf in [0, 1],
            # so cold-start (scene_seq == 0) contributes identically 0.0 without perturbing core streams.
            sc_conf = scene_seq[..., -1:].clamp(0.0, 1.0)
            h_sc = self.scene_proj(self.scene_norm(scene_seq))
            streams.append(h_sc * torch.sigmoid(self.scene_gate(h_sc)) * sc_conf)

        fused = streams[0]
        for s in streams[1:]:
            fused = fused + s
        return self.fuse_norm(fused)

    def forward_sequence(
        self,
        clip_seq: torch.Tensor | None = None,
        traj_seq: torch.Tensor | None = None,
        pose_seq: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        grl_lambda: float = 0.0,
        scene_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return strictly causal per-step `logits` `[B, T, C]` and `hidden` `[B, T, D]`."""
        if self.cfg.fusion_mode == "late_gated":
            if clip_seq is None or traj_seq is None:
                raise ValueError("late_gated requires both clip_seq and traj_seq")
            app_in = torch.cat([clip_seq, causal_frame_diff(clip_seq)], dim=-1) if self.cfg.use_clip_diff else clip_seq
            h_app = self.app_proj(self.app_norm(app_in))
            for blk in self.app_blocks:
                h_app = blk(h_app, is_causal=True)
            h_app = self.app_out_norm(h_app)
            logits_app = self.app_head(h_app)

            tr_inv, rel_2ch = self._prepare_traj(traj_seq, valid_mask)
            h_tr = self.traj_proj(self.traj_norm(tr_inv))
            for blk in self.traj_blocks:
                h_tr = blk(h_tr, is_causal=True)
            h_tr = self.traj_out_norm(h_tr)
            logits_tr = self.traj_head(h_tr)

            # Detach h_app into gate so noisy trajectory gradients cannot corrupt appearance representations;
            # multiply gate by causal_valid_rate so events with zero detections fall back cleanly to appearance.
            gate_in = torch.cat([h_app.detach(), h_tr, rel_2ch], dim=-1)
            gate = torch.sigmoid(self.gate_mlp(gate_in)) * rel_2ch[..., 1:2]
            logits = logits_app + gate * logits_tr
            out: dict[str, torch.Tensor] = {
                "logits": logits,
                "logits_app": logits_app,
                "logits_tr": logits_tr,
                "gate": gate,
                "hidden": h_app,
            }
            if self.cam_head is not None and grl_lambda > 0.0:
                out["cam_logits"] = self.cam_head(grad_reverse(h_app, grl_lambda))
            return out

        h = self._encode_modalities(clip_seq, traj_seq, pose_seq, valid_mask=valid_mask, scene_seq=scene_seq)
        if self.cfg.use_temporal:
            for blk in self.blocks:
                h = blk(h, is_causal=True)
        else:
            # Causal running prefix mean so even the static-appearance baseline obeys strict causality at every t.
            t_len = h.shape[1]
            csum = torch.cumsum(h, dim=1)
            denom = torch.arange(1, t_len + 1, device=h.device, dtype=h.dtype).view(1, t_len, 1)
            h = self.static_mlp(csum / denom)

        h_out = self.out_norm(h)
        out = {"logits": self.head(h_out), "hidden": h_out}
        if self.cam_head is not None and grl_lambda > 0.0:
            out["cam_logits"] = self.cam_head(grad_reverse(h_out, grl_lambda))
        return out

    def forward(
        self,
        clip_seq: torch.Tensor | None = None,
        traj_seq: torch.Tensor | None = None,
        pose_seq: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        grl_lambda: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Event-level causal prediction (reads the final causal step `T-1`, strictly using `0..T-1`)."""
        seq = self.forward_sequence(clip_seq, traj_seq, pose_seq, valid_mask=valid_mask, grl_lambda=grl_lambda)
        out = {"logits": seq["logits"][:, -1], "seq_logits": seq["logits"], "hidden": seq["hidden"][:, -1]}
        for k in ("logits_app", "logits_tr", "gate", "cam_logits"):
            if k in seq:
                out[k] = seq[k][:, -1]
                if k in ("logits_app", "logits_tr"):
                    out[f"seq_{k}"] = seq[k]
        return out


# ── Confidence calibration & `unknown` abstention (RULES §3 / R4 readiness) ──


def fit_temperature_oof(oof_logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature `T > 0` minimizing NLL strictly on internal out-of-fold logits."""
    logits_t = torch.from_numpy(oof_logits.astype(np.float32))
    y_t = torch.from_numpy(y_true.astype(np.int64))
    best_t, best_nll = 1.0, float("inf")
    for temp in np.geomspace(0.4, 4.0, 73):
        nll = float(F.cross_entropy(logits_t / float(temp), y_t).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(temp)
    return round(best_t, 4)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling `softmax(logits / T)` in float64 for numerical stability."""
    scaled = logits.astype(np.float64) / max(1e-4, float(temperature))
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    ex = np.exp(scaled)
    return (ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """15-bin Expected Calibration Error (lower is better)."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return round(float(ece), 4)


def risk_coverage_summary(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70),
) -> dict[str, Any]:
    """Compute AURC and selective accuracy/coverage when emitting `'unknown'` below `tau`."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(np.float64)
    order = np.argsort(-conf)
    sorted_corr = correct[order]
    n = len(y_true)
    cum_acc = np.cumsum(sorted_corr) / np.arange(1, n + 1)
    aurc = float(np.mean(1.0 - cum_acc)) if n > 0 else 1.0

    by_thresh: dict[str, dict[str, float]] = {}
    for tau in thresholds:
        keep = conf >= tau
        cov = float(keep.mean()) if n > 0 else 0.0
        sel_acc = float(correct[keep].mean()) if keep.any() else 0.0
        by_thresh[f"{tau:.2f}"] = {
            "coverage": round(cov, 4),
            "unknown_rate": round(1.0 - cov, 4),
            "selective_acc": round(sel_acc, 4),
            "n_emitted": int(keep.sum()),
        }
    return {"aurc": round(aurc, 4), "ece": compute_ece(y_true, probs), "by_threshold": by_thresh}


def select_abstention_threshold_oof(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    target_selective_acc: float = 0.60,
    min_coverage: float = 0.25,
) -> dict[str, float]:
    """Pick the lowest confidence threshold `tau` on internal OOF achieving `target_selective_acc`."""
    conf = oof_probs.max(axis=1)
    correct = (oof_probs.argmax(axis=1) == y_true).astype(np.float64)
    best_fallback = (-1.0, 0.50, 0.0, 0.0)
    for tau in np.linspace(0.15, 0.85, 71):
        keep = conf >= tau
        cov = float(keep.mean())
        if cov < min_coverage or not keep.any():
            continue
        acc = float(correct[keep].mean())
        if acc > best_fallback[0]:
            best_fallback = (acc, float(tau), cov, acc)
        if acc >= target_selective_acc:
            return {
                "threshold": round(float(tau), 3),
                "oof_coverage": round(cov, 4),
                "oof_selective_acc": round(acc, 4),
            }
    return {
        "threshold": round(best_fallback[1], 3),
        "oof_coverage": round(best_fallback[2], 4),
        "oof_selective_acc": round(best_fallback[3], 4),
    }
