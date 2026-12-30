"""Test-Time Unsupervised Scene-Zone Memory (Approach #4 Pilot).

Strictly causal, zero-label, session-RAM-only scene adaptation for fixed CCTV cameras:
  - CameraMotionGuard: detects camera pan/tilt/zoom via downsampled frame MAD and resets memory.
  - 4A StaticObjectMap: causal EMA over static COCO objects -> persistent anchors & semantic zones.
  - 4B StaticFPSuppressor (conservative): suppresses chronic low-confidence false person boxes
       overlapping persistent static objects with near-zero pixel motion, while preserving seated/standing
       real people (`score >= 0.40` or non-trivial motion).
  - 4C PerspectiveScaleField: online causal ridge regression `h(y) = a * y + b` over confirmed person
       tracks -> (1) Adaptive SAHI tile selection (skip near-field / empty tiles where `h(y) >= threshold`),
       and (2) depth-normalized kinematics (`log(h/h_exp)`, `dcx/h_exp`, `dcy/h_exp`, `speed/h_exp`).
  - 4D CausalSceneZoneHeatmap: online 8x8 birth/death/dwell density map built strictly from past events.

No pretrained weights are loaded here. All state stays strictly in session memory.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from online_lvc_pt.infra.tracker_causal import zone_from_box
from online_lvc_pt.meva_crops import box_iou

STATIC_OBJECT_LABELS: frozenset[str] = frozenset(
    {
        "chair",
        "couch",
        "dining table",
        "bench",
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle",
        "tv",
        "laptop",
        "potted plant",
        "refrigerator",
        "oven",
        "sink",
    }
)

PERSP_FEAT_DIM = 8
ZONE_HEATMAP_DIM = 4
SCENE_FEAT_DIM = PERSP_FEAT_DIM + ZONE_HEATMAP_DIM  # 12 (legacy 4C+4D)
SMOOTH_4D_DIM = 8  # [birth_odds, death_odds, dwell_odds, portal_odds, d_birth, d_death, d_dwell, conf]


@dataclass
class StaticObjectAnchor:
    label: str
    box_xyxy: np.ndarray
    score: float
    hits: int = 1
    last_seen_step: int = 0


@dataclass
class SceneMemoryConfig:
    img_w: int = 1920
    img_h: int = 1080
    # Camera motion guard
    motion_grid_w: int = 32
    motion_grid_h: int = 18
    camera_shift_mad_thresh: float = 0.22
    camera_shift_confirm_frames: int = 3
    # 4A Static object EMA
    static_obj_iou: float = 0.45
    static_obj_alpha: float = 0.25
    static_obj_min_hits: int = 4
    static_obj_max_stale: int = 240
    # 4B Conservative static-FP suppressor
    fp_max_score: float = 0.35
    fp_static_obj_iou: float = 0.45
    fp_patch_mad_thresh: float = 0.025
    fp_confirm_hits: int = 12
    fp_grid_size: int = 16
    # 4C Perspective scale field h(y) = a * y + b (normalized by img_h)
    persp_min_samples: int = 12
    persp_min_y_span: float = 0.12
    persp_ridge: float = 1e-2
    sahi_small_px_thresh: float = 76.0
    sahi_overlap: float = 0.18
    sahi_full_refresh_every: int = 20  # periodic full 5-view safety sweep
    # 4D Birth/Death/Dwell heatmap
    heatmap_grid: int = 8
    heatmap_decay: float = 0.998


class CameraMotionGuard:
    """Detect non-stationary camera motion (pan/tilt/zoom/cut) from downsampled grayscale frames."""

    def __init__(self, grid_w: int = 32, grid_h: int = 18, mad_thresh: float = 0.22, confirm_frames: int = 3) -> None:
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.mad_thresh = mad_thresh
        self.confirm_frames = confirm_frames
        self._ema_bg: np.ndarray | None = None
        self._high_diff_streak: int = 0
        self.resets: int = 0

    def _downsample(self, frame_rgb: np.ndarray) -> np.ndarray:
        h, w = frame_rgb.shape[:2]
        ys = np.linspace(0, h - 1, self.grid_h).astype(np.int32)
        xs = np.linspace(0, w - 1, self.grid_w).astype(np.int32)
        patch = frame_rgb[np.ix_(ys, xs)].astype(np.float32) / 255.0
        if patch.ndim == 3:
            gray = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
        else:
            gray = patch
        return gray

    def update(self, frame_rgb: np.ndarray) -> bool:
        """Return True if a persistent camera shift/cut was detected (caller should reset scene memory)."""
        gray = self._downsample(frame_rgb)
        if self._ema_bg is None:
            self._ema_bg = gray.copy()
            return False
        mad = float(np.mean(np.abs(gray - self._ema_bg)))
        if mad >= self.mad_thresh:
            self._high_diff_streak += 1
            if self._high_diff_streak >= self.confirm_frames:
                self._ema_bg = gray.copy()
                self._high_diff_streak = 0
                self.resets += 1
                return True
        else:
            self._high_diff_streak = 0
            self._ema_bg = 0.95 * self._ema_bg + 0.05 * gray
        return False


class StaticObjectMap:
    """4A: Causal persistent static COCO object anchors for stable context & semantic zones."""

    def __init__(self, cfg: SceneMemoryConfig) -> None:
        self.cfg = cfg
        self.anchors: list[StaticObjectAnchor] = []
        self.step: int = 0

    def reset(self) -> None:
        self.anchors.clear()
        self.step = 0

    def update(
        self,
        object_boxes: Sequence[Sequence[float]],
        object_labels: Sequence[str],
        object_scores: Sequence[float],
    ) -> None:
        self.step += 1
        for box, lbl, sc in zip(object_boxes, object_labels, object_scores):
            if str(lbl) not in STATIC_OBJECT_LABELS:
                continue
            b = np.asarray(box, dtype=np.float32)
            best_idx, best_iou = -1, 0.0
            for idx, anc in enumerate(self.anchors):
                if anc.label != lbl:
                    continue
                ov = box_iou(anc.box_xyxy, b)
                if ov > best_iou:
                    best_iou, best_idx = ov, idx
            if best_idx >= 0 and best_iou >= self.cfg.static_obj_iou:
                anc = self.anchors[best_idx]
                a = self.cfg.static_obj_alpha
                anc.box_xyxy = (1.0 - a) * anc.box_xyxy + a * b
                anc.score = (1.0 - a) * anc.score + a * float(sc)
                anc.hits += 1
                anc.last_seen_step = self.step
            else:
                self.anchors.append(
                    StaticObjectAnchor(
                        label=str(lbl),
                        box_xyxy=b.copy(),
                        score=float(sc),
                        hits=1,
                        last_seen_step=self.step,
                    )
                )
        # Drop ancient transient objects that never solidified
        kept: list[StaticObjectAnchor] = []
        for anc in self.anchors:
            stale = self.step - anc.last_seen_step
            if anc.hits >= self.cfg.static_obj_min_hits or stale <= self.cfg.static_obj_max_stale:
                kept.append(anc)
        self.anchors = kept

    def confirmed_anchors(self) -> list[StaticObjectAnchor]:
        return [a for a in self.anchors if a.hits >= self.cfg.static_obj_min_hits]

    def semantic_zone(self, person_box: Sequence[float], img_w: int, img_h: int) -> tuple[str, list[str]]:
        """Return `(zone_label, persistent_nearby_objects)` using confirmed static anchors, falling back to `zone_from_box`."""
        px1, py1, px2, py2 = [float(v) for v in person_box]
        pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
        ph = max(20.0, py2 - py1, px2 - px1)

        nearby: list[tuple[float, str]] = []
        for anc in self.confirmed_anchors():
            ax1, ay1, ax2, ay2 = anc.box_xyxy.tolist()
            acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
            dist = float(np.hypot(acx - pcx, acy - pcy)) / ph
            ov = box_iou(person_box, anc.box_xyxy)
            if dist <= 1.6 or ov > 0.02:
                nearby.append((dist - 0.5 * ov, anc.label))

        if not nearby:
            return zone_from_box(person_box, img_w, img_h), []
        nearby.sort(key=lambda x: x[0])
        labels = [lbl for _, lbl in nearby]
        primary = labels[0]
        if primary in ("car", "truck", "bus"):
            return f"near_parked_{primary}", labels
        return f"near_{primary.replace(' ', '_')}", labels


class StaticFPSuppressor:
    """4B: Conservative chronic static false-positive filter that NEVER deletes confirmed moving or high-conf people."""

    def __init__(self, cfg: SceneMemoryConfig) -> None:
        self.cfg = cfg
        self._prev_gray_small: np.ndarray | None = None
        self._cell_hits: dict[tuple[int, int], int] = {}
        self._protected_cells: set[tuple[int, int]] = set()
        self.suppressed_total: int = 0

    def reset(self) -> None:
        self._prev_gray_small = None
        self._cell_hits.clear()
        self._protected_cells.clear()

    def _cell(self, box: Sequence[float], img_w: int, img_h: int) -> tuple[int, int]:
        cx = 0.5 * (float(box[0]) + float(box[2])) / max(1.0, float(img_w))
        cy = 0.5 * (float(box[1]) + float(box[3])) / max(1.0, float(img_h))
        g = self.cfg.fp_grid_size
        return (min(g - 1, max(0, int(cx * g))), min(g - 1, max(0, int(cy * g))))

    def _downsample_gray(self, frame_rgb: np.ndarray) -> np.ndarray:
        small = frame_rgb[::4, ::4].astype(np.float32) / 255.0
        return 0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2] if small.ndim == 3 else small

    def _patch_mad(self, cur_gray: np.ndarray, box: Sequence[float]) -> float:
        if self._prev_gray_small is None or self._prev_gray_small.shape != cur_gray.shape:
            return 1.0  # unknown motion -> treat as moving (never suppress)
        x1 = max(0, min(cur_gray.shape[1] - 1, int(float(box[0]) / 4)))
        y1 = max(0, min(cur_gray.shape[0] - 1, int(float(box[1]) / 4)))
        x2 = max(x1 + 1, min(cur_gray.shape[1], int(float(box[2]) / 4)))
        y2 = max(y1 + 1, min(cur_gray.shape[0], int(float(box[3]) / 4)))
        return float(np.mean(np.abs(cur_gray[y1:y2, x1:x2] - self._prev_gray_small[y1:y2, x1:x2])))

    def filter_detections(
        self,
        frame_rgb: np.ndarray,
        person_boxes: np.ndarray,
        person_scores: np.ndarray,
        static_anchors: Sequence[StaticObjectAnchor],
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Conservatively filter chronic low-score static-object false positives. Returns `(boxes, scores, n_suppressed)`."""
        h, w = frame_rgb.shape[:2]
        cur_gray = self._downsample_gray(frame_rgb)
        keep_idx: list[int] = []
        n_sup = 0

        for i in range(len(person_boxes)):
            box = person_boxes[i]
            sc = float(person_scores[i])
            cell = self._cell(box, w, h)
            mad = self._patch_mad(cur_gray, box)

            # High-confidence person OR real pixel motion -> protect cell permanently for this session!
            if sc >= 0.40 or mad >= self.cfg.fp_patch_mad_thresh * 2.0:
                self._protected_cells.add(cell)
                self._cell_hits[cell] = 0
                keep_idx.append(i)
                continue

            overlaps_static = any(box_iou(box, anc.box_xyxy) >= self.cfg.fp_static_obj_iou for anc in static_anchors)
            if (
                sc < self.cfg.fp_max_score
                and mad < self.cfg.fp_patch_mad_thresh
                and overlaps_static
                and cell not in self._protected_cells
            ):
                self._cell_hits[cell] = self._cell_hits.get(cell, 0) + 1
                if self._cell_hits[cell] >= self.cfg.fp_confirm_hits:
                    n_sup += 1
                    self.suppressed_total += 1
                    continue
            keep_idx.append(i)

        # Update previous grayscale snapshot strictly AFTER filtering current frame
        self._prev_gray_small = cur_gray

        if not keep_idx:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), n_sup
        return person_boxes[keep_idx], person_scores[keep_idx], n_sup


class PerspectiveScaleField:
    """4C: Online causal ridge linear fit `h_norm(y_bottom) = a * y_bottom + b` for fixed cameras."""

    def __init__(self, cfg: SceneMemoryConfig) -> None:
        self.cfg = cfg
        self.n: int = 0
        self._sum_y: float = 0.0
        self._sum_yy: float = 0.0
        self._sum_h: float = 0.0
        self._sum_yh: float = 0.0
        self._y_min: float = 1.0
        self._y_max: float = 0.0
        self._a: float = 0.0
        self._b: float = 0.15
        self._tile_recent_small: list[int] = [0, 0, 0, 0]  # last step a small person was seen in tile 0..3
        self.step: int = 0

    def reset(self) -> None:
        self.n = 0
        self._sum_y = self._sum_yy = self._sum_h = self._sum_yh = 0.0
        self._y_min, self._y_max = 1.0, 0.0
        self._a, self._b = 0.0, 0.15
        self._tile_recent_small = [0, 0, 0, 0]
        self.step = 0

    @property
    def is_calibrated(self) -> bool:
        return self.n >= self.cfg.persp_min_samples and (self._y_max - self._y_min) >= self.cfg.persp_min_y_span

    @property
    def calibration_confidence(self) -> float:
        n_term = min(1.0, self.n / max(1.0, float(self.cfg.persp_min_samples)))
        span_term = min(1.0, max(0.0, self._y_max - self._y_min) / max(1e-4, self.cfg.persp_min_y_span))
        return float(n_term * span_term)

    def _refit(self) -> None:
        if self.n < 2:
            return
        n_f = float(self.n)
        my = self._sum_y / n_f
        mh = self._sum_h / n_f
        var_y = max(0.0, self._sum_yy / n_f - my * my)
        cov_yh = self._sum_yh / n_f - my * mh
        # Physical upright-camera constraint: slope a >= 0 (lower in frame = closer = taller)
        a = cov_yh / (var_y + self.cfg.persp_ridge)
        a = float(np.clip(a, 0.0, 1.5))
        b = float(np.clip(mh - a * my, 0.015, 0.85))
        self._a, self._b = a, b

    def update_from_boxes(
        self,
        boxes_xyxy: Sequence[Sequence[float]],
        scores: Sequence[float] | None,
        img_w: int,
        img_h: int,
        min_score: float = 0.40,
    ) -> None:
        self.step += 1
        h_f = max(1.0, float(img_h))
        max(1.0, float(img_w))
        ov = self.cfg.sahi_overlap
        tw = round(img_w * (0.5 + 0.5 * ov))
        th = round(img_h * (0.5 + 0.5 * ov))
        tile_rects = [
            (0, 0, tw, th),
            (max(0, img_w - tw), 0, img_w, th),
            (0, max(0, img_h - th), tw, img_h),
            (max(0, img_w - tw), max(0, img_h - th), img_w, img_h),
        ]

        for idx, box in enumerate(boxes_xyxy):
            if scores is not None and float(scores[idx]) < min_score:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            bw, bh = x2 - x1, y2 - y1
            if bw <= 2.0 or bh <= 2.0:
                continue
            # Filter extreme aspect ratios (lying/severe crop) from scale regression
            aspect = bh / max(1.0, bw)
            if aspect < 0.7 or aspect > 4.5:
                continue
            y_bot = float(np.clip(y2 / h_f, 0.0, 1.0))
            h_norm = float(np.clip(bh / h_f, 0.01, 0.95))
            self.n += 1
            self._sum_y += y_bot
            self._sum_yy += y_bot * y_bot
            self._sum_h += h_norm
            self._sum_yh += y_bot * h_norm
            self._y_min = min(self._y_min, y_bot)
            self._y_max = max(self._y_max, y_bot)

            if bh < self.cfg.sahi_small_px_thresh * 1.15:
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                for ti, (tx1, ty1, tx2, ty2) in enumerate(tile_rects):
                    if tx1 <= cx <= tx2 and ty1 <= cy <= ty2:
                        self._tile_recent_small[ti] = self.step

        self._refit()

    def predict_height_norm(self, y_bottom_norm: float) -> float:
        if self.n < 2:
            return 0.15
        return float(np.clip(self._a * float(y_bottom_norm) + self._b, 0.015, 0.95))

    def predict_height_px(self, y_bottom_norm: float, img_h: int) -> float:
        return self.predict_height_norm(y_bottom_norm) * float(img_h)

    def select_sahi_tiles(self, img_w: int, img_h: int, step_idx: int) -> list[int]:
        """Return subset of SAHI quadrant indices `[0..3]` (`TL, TR, BL, BR`) to run at `step_idx`.

        Cold-start & periodic safety sweep return all 4 tiles `[0, 1, 2, 3]`.
        Once calibrated, skips tiles whose entire vertical band has predicted person height
        safely above `sahi_small_px_thresh` AND no recent small person detected there.
        """
        if not self.is_calibrated:
            return [0, 1, 2, 3]
        if self.cfg.sahi_full_refresh_every > 0 and (step_idx % self.cfg.sahi_full_refresh_every == 0):
            return [0, 1, 2, 3]

        ov = self.cfg.sahi_overlap
        th = round(img_h * (0.5 + 0.5 * ov))
        # Tile vertical ranges (normalized y): top tiles [0, th/H], bottom tiles [(H-th)/H, 1.0]
        # Minimum person height in a tile occurs at the TOP edge of its plausible standing band.
        top_y_min = 0.15
        bot_y_min = max(0.0, (img_h - th) / max(1.0, float(img_h)))
        tile_min_y = [top_y_min, top_y_min, bot_y_min, bot_y_min]

        selected: list[int] = []
        for ti in range(4):
            pred_min_h_px = self.predict_height_px(tile_min_y[ti], img_h)
            recently_small = (self.step - self._tile_recent_small[ti]) <= 24 and self._tile_recent_small[ti] > 0
            if pred_min_h_px < self.cfg.sahi_small_px_thresh or recently_small:
                selected.append(ti)
        return selected

    def describe(self, img_h: int) -> dict[str, Any]:
        return {
            "n_samples": self.n,
            "calibrated": self.is_calibrated,
            "confidence": round(self.calibration_confidence, 3),
            "slope_a": round(self._a, 4),
            "intercept_b": round(self._b, 4),
            "y_span": round(max(0.0, self._y_max - self._y_min), 3),
            "pred_h_top25_px": round(self.predict_height_px(0.25, img_h), 1),
            "pred_h_mid50_px": round(self.predict_height_px(0.50, img_h), 1),
            "pred_h_bot85_px": round(self.predict_height_px(0.85, img_h), 1),
        }


class CausalSceneZoneHeatmap:
    """4D: Online causal 8x8 birth/death/dwell density map per camera stream.

    Supports both legacy discrete `query()` (4D) and smooth OOD-proof Gaussian-splatted +
    bilinear Bayesian-odds `query_smooth_odds()` (used by `build_causal_smooth_4d_features`).
    """

    def __init__(self, grid_size: int = 8, decay: float = 0.998, splat_sigma: float = 0.75) -> None:
        self.g = grid_size
        self.decay = decay
        self.splat_sigma = splat_sigma
        self.birth = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.death = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.dwell = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.total_events: int = 0
        # Precompute grid center coordinates in [0, 1] for smooth Gaussian splatting
        coords = (np.arange(grid_size, dtype=np.float32) + 0.5) / float(grid_size)
        self._gy_grid, self._gx_grid = np.meshgrid(coords, coords, indexing="ij")

    def reset(self) -> None:
        self.birth.fill(0.0)
        self.death.fill(0.0)
        self.dwell.fill(0.0)
        self.total_events = 0

    def _cell(self, cx: float, cy: float) -> tuple[int, int]:
        gx = min(self.g - 1, max(0, int(float(cx) * self.g)))
        gy = min(self.g - 1, max(0, int(float(cy) * self.g)))
        return gy, gx

    def _splat_kernel(self, cx: float, cy: float) -> np.ndarray:
        """Normalized 2D Gaussian splat kernel over the GxG grid centered at `(cx, cy)`."""
        sig_norm = max(1e-3, self.splat_sigma / float(self.g))
        d2 = (self._gx_grid - float(cx)) ** 2 + (self._gy_grid - float(cy)) ** 2
        k = np.exp(-0.5 * d2 / (sig_norm * sig_norm)).astype(np.float32)
        s = float(k.sum())
        return k / s if s > 1e-8 else k

    def _bilinear_sample(self, grid: np.ndarray, cx: float, cy: float) -> float:
        """Smooth bilinear interpolation on `grid[gy, gx]` for `(cx, cy) in [0, 1]`."""
        u = float(np.clip(cx, 0.0, 1.0)) * self.g - 0.5
        v = float(np.clip(cy, 0.0, 1.0)) * self.g - 0.5
        x0 = max(0, min(self.g - 1, int(np.floor(u))))
        y0 = max(0, min(self.g - 1, int(np.floor(v))))
        x1 = min(self.g - 1, x0 + 1)
        y1 = min(self.g - 1, y0 + 1)
        wx = float(np.clip(u - x0, 0.0, 1.0))
        wy = float(np.clip(v - y0, 0.0, 1.0))
        top = (1.0 - wx) * float(grid[y0, x0]) + wx * float(grid[y0, x1])
        bot = (1.0 - wx) * float(grid[y1, x0]) + wx * float(grid[y1, x1])
        return (1.0 - wy) * top + wy * bot

    def query(self, cx: float, cy: float) -> np.ndarray:
        """Legacy discrete read-only query BEFORE updating with current step."""
        gy, gx = self._cell(cx, cy)
        b_tot = float(self.birth.sum()) + 1e-6
        d_tot = float(self.death.sum()) + 1e-6
        w_tot = float(self.dwell.sum()) + 1e-6
        conf = min(1.0, self.total_events / 8.0)
        return np.array(
            [
                float(self.birth[gy, gx]) / b_tot * self.g,
                float(self.death[gy, gx]) / d_tot * self.g,
                float(self.dwell[gy, gx]) / w_tot * self.g,
                conf,
            ],
            dtype=np.float32,
        )

    def query_smooth_odds(self, cx: float, cy: float) -> tuple[float, float, float, float, float]:
        """Bounded OOD-proof Bayesian-odds query in `[0, 1]` via bilinear sampling.

        Returns `(birth_odds, death_odds, dwell_odds, portal_odds, conf)` where `0.5` corresponds
        to uniform scene density and values approach `1.0` at strong hotspots without ever exploding
        on single-doorway cameras.
        """
        conf = float(min(1.0, self.total_events / 8.0))
        if self.total_events <= 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        uniform = 1.0 / float(self.g * self.g)
        b_tot = float(self.birth.sum()) + 1e-6
        d_tot = float(self.death.sum()) + 1e-6
        w_tot = float(self.dwell.sum()) + 1e-6
        pb = self._bilinear_sample(self.birth, cx, cy) / b_tot
        pd = self._bilinear_sample(self.death, cx, cy) / d_tot
        pw = self._bilinear_sample(self.dwell, cx, cy) / w_tot
        pp = 0.5 * (pb + pd)
        # Centered odds in [-0.5, +0.5] scaled by conf -> strictly 0.0 under cold-start!
        bo = (pb / (pb + uniform) - 0.5) * 2.0 * conf
        do = (pd / (pd + uniform) - 0.5) * 2.0 * conf
        wo = (pw / (pw + uniform) - 0.5) * 2.0 * conf
        po = (pp / (pp + uniform) - 0.5) * 2.0 * conf
        return float(bo), float(do), float(wo), float(po), conf

    def update_point_birth(self, cx: float, cy: float, smooth: bool = True) -> None:
        self.birth *= self.decay
        if smooth:
            self.birth += self._splat_kernel(cx, cy)
        else:
            gy, gx = self._cell(cx, cy)
            self.birth[gy, gx] += 1.0

    def update_point_death(self, cx: float, cy: float, smooth: bool = True) -> None:
        self.death *= self.decay
        if smooth:
            self.death += self._splat_kernel(cx, cy)
        else:
            gy, gx = self._cell(cx, cy)
            self.death[gy, gx] += 1.0
        self.total_events += 1

    def update_point_dwell(self, cx: float, cy: float, weight: float = 1.0, smooth: bool = True) -> None:
        self.dwell *= self.decay
        if smooth:
            self.dwell += self._splat_kernel(cx, cy) * float(weight)
        else:
            gy, gx = self._cell(cx, cy)
            self.dwell[gy, gx] += float(weight)

    def update_event(self, traj_seq: np.ndarray, valid_mask: np.ndarray, smooth: bool = False) -> None:
        """Update heatmap strictly AFTER an event/step has occurred."""
        idx = np.where(valid_mask)[0]
        if len(idx) == 0:
            return
        self.birth *= self.decay
        self.death *= self.decay
        self.dwell *= self.decay

        i0, i1 = int(idx[0]), int(idx[-1])
        if smooth:
            self.birth += self._splat_kernel(float(traj_seq[i0, 0]), float(traj_seq[i0, 1]))
            self.death += self._splat_kernel(float(traj_seq[i1, 0]), float(traj_seq[i1, 1]))
            for t in idx:
                cx, cy = float(traj_seq[int(t), 0]), float(traj_seq[int(t), 1])
                spd = float(np.hypot(traj_seq[int(t), 4], traj_seq[int(t), 5]))
                self.dwell += self._splat_kernel(cx, cy) * (1.0 if spd < 0.015 else 0.25)
        else:
            gy0, gx0 = self._cell(traj_seq[i0, 0], traj_seq[i0, 1])
            gy1, gx1 = self._cell(traj_seq[i1, 0], traj_seq[i1, 1])
            self.birth[gy0, gx0] += 1.0
            self.death[gy1, gx1] += 1.0
            for t in idx:
                cx, cy = float(traj_seq[int(t), 0]), float(traj_seq[int(t), 1])
                spd = float(np.hypot(traj_seq[int(t), 4], traj_seq[int(t), 5]))
                gy, gx = self._cell(cx, cy)
                self.dwell[gy, gx] += 1.0 if spd < 0.015 else 0.25
        self.total_events += 1


class OnlineSceneZoneMemory:
    """Unified session-RAM-only Scene-Zone Memory combining CameraMotionGuard + 4A + 4B + 4C."""

    def __init__(self, cfg: SceneMemoryConfig | None = None) -> None:
        self.cfg = cfg or SceneMemoryConfig()
        self.motion_guard = CameraMotionGuard(
            grid_w=self.cfg.motion_grid_w,
            grid_h=self.cfg.motion_grid_h,
            mad_thresh=self.cfg.camera_shift_mad_thresh,
            confirm_frames=self.cfg.camera_shift_confirm_frames,
        )
        self.static_objects = StaticObjectMap(self.cfg)
        self.fp_suppressor = StaticFPSuppressor(self.cfg)
        self.perspective = PerspectiveScaleField(self.cfg)
        self.step: int = 0

    def reset(self) -> None:
        self.static_objects.reset()
        self.fp_suppressor.reset()
        self.perspective.reset()

    def pre_detect(self, frame_rgb: np.ndarray) -> list[int]:
        """Strictly causal pre-detection hook: check camera motion and select SAHI tiles `[0..3]`."""
        self.step += 1
        h, w = frame_rgb.shape[:2]
        if self.motion_guard.update(frame_rgb):
            self.reset()
        return self.perspective.select_sahi_tiles(w, h, self.step)

    def post_detect(self, frame_rgb: np.ndarray, det_out: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Strictly causal post-detection hook: update 4A, filter 4B, update 4C. Returns `(filtered_det, n_suppressed)`."""
        h, w = frame_rgb.shape[:2]
        self.static_objects.update(
            det_out.get("object_boxes", []),
            det_out.get("object_labels", []),
            det_out.get("object_scores", []),
        )
        anchors = self.static_objects.confirmed_anchors()
        p_boxes, p_scores, n_sup = self.fp_suppressor.filter_detections(
            frame_rgb,
            det_out["person_boxes"],
            det_out["person_scores"],
            anchors,
        )
        self.perspective.update_from_boxes(p_boxes, p_scores, w, h)
        out = dict(det_out)
        out["person_boxes"] = p_boxes
        out["person_scores"] = p_scores
        return out, n_sup


def build_causal_meva_scene_features(
    video_ids: Sequence[str],
    cameras: Sequence[str],
    event_start_frames: Sequence[int],
    traj_raw: np.ndarray,
    matched_mask: np.ndarray,
    scores: np.ndarray,
    img_heights: Sequence[int],
    img_widths: Sequence[int],
    stream_by_camera: bool = False,
) -> np.ndarray:
    """Build strictly causal `[N, T, 12]` Approach-#4 scene features (`8` perspective + `4` heatmap) per event.

    Events are processed strictly in chronological order (`event_start_frames`) within each video
    (or camera stream when `stream_by_camera=True`). For event `i`, features at step `t` ONLY read
    from observations strictly prior to `(event_i, t)` — zero future leakage.
    """
    n_ev, t_len, _ = traj_raw.shape
    out = np.zeros((n_ev, t_len, SCENE_FEAT_DIM), dtype=np.float32)

    groups: dict[str, list[int]] = {}
    for i in range(n_ev):
        key = str(cameras[i]) if stream_by_camera else str(video_ids[i])
        groups.setdefault(key, []).append(i)

    for indices in groups.values():
        # Chronological ordering strictly by start frame (tie-break by original index)
        indices.sort(key=lambda idx: (int(event_start_frames[idx]), idx))
        cfg = SceneMemoryConfig(persp_min_samples=8, persp_min_y_span=0.08)
        persp = PerspectiveScaleField(cfg)
        hmap = CausalSceneZoneHeatmap(grid_size=8, decay=0.998)

        for idx in indices:
            tr = traj_raw[idx]  # [T, 8]: cx, cy, w, h, dcx, dcy, dw, dh (normalized)
            mk = matched_mask[idx]  # [T] bool
            sc = scores[idx]  # [T]
            ih = int(img_heights[idx])
            iw = int(img_widths[idx])

            # First valid anchor strictly causal within event
            cx0, cy0 = 0.0, 0.0
            seen = False
            for t in range(t_len):
                cx, cy, bw, bh = float(tr[t, 0]), float(tr[t, 1]), float(tr[t, 2]), float(tr[t, 3])
                dcx, dcy, _dw, dh = float(tr[t, 4]), float(tr[t, 5]), float(tr[t, 6]), float(tr[t, 7])
                has_box = bw > 1e-4 and bh > 1e-4
                if has_box:
                    if not seen:
                        cx0, cy0 = cx, cy
                        seen = True
                    y_bot = float(np.clip(cy + 0.5 * bh, 0.0, 1.0))
                    # Read BEFORE updating (strictly causal)
                    h_exp = persp.predict_height_norm(y_bot)
                    conf = persp.calibration_confidence
                    inv_h = 1.0 / max(0.02, h_exp)
                    log_h_res = float(np.clip(np.log(max(1e-3, bh) / max(0.02, h_exp)), -2.0, 2.0)) * conf
                    p_dcx = float(np.clip(dcx * inv_h, -4.0, 4.0)) * conf
                    p_dcy = float(np.clip(dcy * inv_h, -4.0, 4.0)) * conf
                    p_spd = float(np.clip(np.hypot(dcx, dcy) * inv_h, 0.0, 5.0)) * conf
                    p_dh = float(np.clip(dh * inv_h, -3.0, 3.0)) * conf
                    p_rdx = float(np.clip((cx - cx0) * inv_h, -8.0, 8.0)) * conf
                    p_rdy = float(np.clip((cy - cy0) * inv_h, -8.0, 8.0)) * conf
                    out[idx, t, 0:8] = [log_h_res, p_dcx, p_dcy, p_spd, p_dh, p_rdx, p_rdy, conf]
                    out[idx, t, 8:12] = hmap.query(cx, cy)

                    # Now update perspective field with current step if matched & confident
                    if bool(mk[t]) and float(sc[t]) >= 0.35:
                        x1 = (cx - 0.5 * bw) * iw
                        y1 = (cy - 0.5 * bh) * ih
                        x2 = (cx + 0.5 * bw) * iw
                        y2 = (cy + 0.5 * bh) * ih
                        persp.update_from_boxes([[x1, y1, x2, y2]], [float(sc[t])], iw, ih, min_score=0.35)

            # Update heatmap AFTER event ends (strictly causal for subsequent events)
            hmap.update_event(tr, mk)

    return out


def build_causal_smooth_4d_features(
    video_ids: Sequence[str],
    cameras: Sequence[str],
    event_start_frames: Sequence[int],
    traj_raw: np.ndarray,
    matched_mask: np.ndarray,
    stream_by_camera: bool = False,
    grid_size: int = 8,
    splat_sigma: float = 0.75,
) -> np.ndarray:
    """Build strictly causal `[N, T, 8]` smooth bounded 4D Scene-Zone features (NO perspective 4C).

    Each step `t` receives 8 OOD-proof bounded features strictly read from past events (`< event_i`):
      `[birth_odds, death_odds, dwell_odds, portal_odds, d_birth, d_death, d_dwell, conf]`
    where `d_* = odds(t) - odds(t_first_valid)` captures causal portal flow (moving into vs away from
    a doorway/dwell zone) without leaking any future step or future event.
    """
    n_ev, t_len, _ = traj_raw.shape
    out = np.zeros((n_ev, t_len, SMOOTH_4D_DIM), dtype=np.float32)

    groups: dict[str, list[int]] = {}
    for i in range(n_ev):
        key = str(cameras[i]) if stream_by_camera else str(video_ids[i])
        groups.setdefault(key, []).append(i)

    for indices in groups.values():
        # Chronological ordering: when streaming across camera, sort by (video_id, start_frame)
        # so multi-video streams follow real wall-clock timestamps in MEVA filenames.
        if stream_by_camera:
            indices.sort(key=lambda idx: (str(video_ids[idx]), int(event_start_frames[idx]), idx))
        else:
            indices.sort(key=lambda idx: (int(event_start_frames[idx]), idx))

        hmap = CausalSceneZoneHeatmap(grid_size=grid_size, decay=0.998, splat_sigma=splat_sigma)

        for idx in indices:
            tr = traj_raw[idx]
            mk = matched_mask[idx]
            seen = False
            b0 = d0 = w0 = 0.0
            for t in range(t_len):
                cx, cy, bw, bh = float(tr[t, 0]), float(tr[t, 1]), float(tr[t, 2]), float(tr[t, 3])
                if bw > 1e-4 and bh > 1e-4:
                    bo, do, wo, po, conf = hmap.query_smooth_odds(cx, cy)
                    if not seen:
                        b0, d0, w0 = bo, do, wo
                        seen = True
                    out[idx, t] = [bo, do, wo, po, bo - b0, do - d0, wo - w0, conf]
            # Update heatmap strictly AFTER event completes (0 leakage into current or earlier events)
            hmap.update_event(tr, mk, smooth=True)

    return out
