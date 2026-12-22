"""100% Pure-NumPy Causal Multi-Region Detector, Self-Coded Hungarian Tracker & Grouping.

Zero `scipy`, zero pretrained weights, zero external detectors:
  1. `pure_hungarian_assign`: O(N^3) Kuhn-Munkres bipartite assignment in pure NumPy.
  2. `CausalMotionBlobDetector`: Strictly causal EMA background subtraction + inter-frame diff.
  3. `OnlineHungarianTracker`: Constant-velocity prediction + `pure_hungarian_assign`.
  4. `cluster_interacting_tracks`: Merges nearby/overlapping active regions into union clusters.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


def pure_hungarian_assign(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum-cost linear sum assignment via Kuhn-Munkres (pure NumPy, 0 scipy).

    Handles arbitrary rectangular finite float matrices `(R, C)` and returns
    `(row_ind, col_ind)` of length `min(R, C)` sorted by `row_ind`.
    """
    mat = np.asarray(cost_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"cost_matrix must be 2D, got shape {mat.shape}")
    n_rows, n_cols = mat.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    if not np.all(np.isfinite(mat)):
        raise ValueError("cost_matrix must contain finite values")

    transposed = False
    if n_rows > n_cols:
        mat = mat.T
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    # Shift to non-negative values for numerical stability
    min_val = float(mat.min())
    if min_val < 0.0:
        mat = mat - min_val

    # 1-indexed Kuhn-Munkres potentials (u: rows 0..n_rows, v: cols 0..n_cols)
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_cost = mat[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # Extract row -> col matching
    row_to_col = np.full(n_rows, -1, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1

    rows = np.arange(n_rows, dtype=np.int64)
    cols = row_to_col
    if transposed:
        order = np.argsort(cols)
        return cols[order], rows[order]
    return rows, cols


def compute_box_iou(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return float(inter / max(1e-6, area_a + area_b - inter))


def _box_center(box: list[float] | np.ndarray) -> tuple[float, float, float, float]:
    w = max(1e-4, float(box[2]) - float(box[0]))
    h = max(1e-4, float(box[3]) - float(box[1]))
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    return cx, cy, w, h


def expand_box_with_margin(box: list[float], margin: float = 0.16, min_side: float = 0.24) -> list[float]:
    cx, cy, w, h = _box_center(box)
    nw = max(min_side, w * (1.0 + 2.0 * margin))
    nh = max(min_side, h * (1.0 + 2.0 * margin))
    side = min(1.0, max(nw, nh))
    nw = min(1.0, 0.5 * nw + 0.5 * side)
    nh = min(1.0, 0.5 * nh + 0.5 * side)
    x0 = max(0.0, min(1.0 - nw, cx - 0.5 * nw))
    y0 = max(0.0, min(1.0 - nh, cy - 0.5 * nh))
    return [round(x0, 4), round(y0, 4), round(min(1.0, x0 + nw), 4), round(min(1.0, y0 + nh), 4)]


@dataclass
class TrackState:
    track_id: int
    box: list[float]
    score: float
    vel: tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    misses: int = 0
    history: list[list[float]] = field(default_factory=list)

    def predict_box(self) -> list[float]:
        vx, vy = self.vel
        w = self.box[2] - self.box[0]
        h = self.box[3] - self.box[1]
        x0 = max(0.0, min(1.0 - w, self.box[0] + vx))
        y0 = max(0.0, min(1.0 - h, self.box[1] + vy))
        return [x0, y0, min(1.0, x0 + w), min(1.0, y0 + h)]


class OnlineHungarianTracker:
    """Strictly causal IoU + velocity bipartite multi-region tracker (100% pure NumPy)."""

    def __init__(self, iou_thresh: float = 0.15, max_center_dist: float = 0.25, max_age: int = 2):
        self.iou_thresh = iou_thresh
        self.max_center_dist = max_center_dist
        self.max_age = max_age
        self.next_id = 1
        self.tracks: dict[int, TrackState] = {}

    def reset(self) -> None:
        self.next_id = 1
        self.tracks.clear()

    def update(self, detections: list[tuple[list[float], float]]) -> list[TrackState]:
        active_ids = list(self.tracks.keys())
        pred_boxes = [self.tracks[tid].predict_box() for tid in active_ids]
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        if active_ids and detections:
            cost = np.full((len(active_ids), len(detections)), 1e3, dtype=np.float64)
            for ti, pbox in enumerate(pred_boxes):
                pcx, pcy, _, _ = _box_center(pbox)
                for di, (dbox, _sc) in enumerate(detections):
                    iou = compute_box_iou(pbox, dbox)
                    dcx, dcy, _, _ = _box_center(dbox)
                    dist = float(np.hypot(pcx - dcx, pcy - dcy))
                    if iou >= self.iou_thresh or dist <= self.max_center_dist:
                        cost[ti, di] = (1.0 - iou) + 0.65 * dist

            row_idx, col_idx = pure_hungarian_assign(cost)
            for ri, ci in zip(row_idx.tolist(), col_idx.tolist()):
                if cost[ri, ci] >= 900.0:
                    continue
                tid = active_ids[ri]
                dbox, dscore = detections[ci]
                tr = self.tracks[tid]
                ocx, ocy, _, _ = _box_center(tr.box)
                ncx, ncy, _, _ = _box_center(dbox)
                vx = 0.6 * (ncx - ocx) + 0.4 * tr.vel[0]
                vy = 0.6 * (ncy - ocy) + 0.4 * tr.vel[1]
                tr.box = [float(v) for v in dbox]
                tr.score = float(max(tr.score * 0.7 + dscore * 0.3, dscore))
                tr.vel = (float(vx), float(vy))
                tr.hits += 1
                tr.misses = 0
                tr.history.append(list(tr.box))
                matched_t.add(tid)
                matched_d.add(ci)

        for tid in active_ids:
            if tid not in matched_t:
                self.tracks[tid].misses += 1
                if self.tracks[tid].misses > self.max_age:
                    del self.tracks[tid]

        for di, (dbox, dscore) in enumerate(detections):
            if di in matched_d:
                continue
            tid = self.next_id
            self.next_id += 1
            b_clean = [float(v) for v in dbox]
            self.tracks[tid] = TrackState(
                track_id=tid, box=b_clean, score=float(dscore), history=[list(b_clean)]
            )

        return sorted(self.tracks.values(), key=lambda t: t.track_id)


def compute_track_motion_energy(frames_rgb_u8: np.ndarray, box_norm: list[float]) -> float:
    if frames_rgb_u8.shape[0] < 2:
        return 0.0
    h, w = frames_rgb_u8.shape[1], frames_rgb_u8.shape[2]
    x0 = max(0, min(w - 2, round(box_norm[0] * w)))
    y0 = max(0, min(h - 2, round(box_norm[1] * h)))
    x1 = max(x0 + 2, min(w, round(box_norm[2] * w)))
    y1 = max(y0 + 2, min(h, round(box_norm[3] * h)))
    crop = frames_rgb_u8[:, y0:y1, x0:x1, :].astype(np.float32) / 127.5 - 1.0
    diff = np.abs(crop[1:] - crop[:-1]).mean(axis=(0, 3))
    non_black = (crop.mean(axis=(0, 3)) > -0.92).astype(np.float32)
    if float(non_black.sum()) < 4.0:
        return 0.0
    return float(np.percentile(diff[non_black > 0.5], 85))


def cluster_interacting_tracks(
    tracks: list[dict[str, Any]],
    iou_merge_thresh: float = 0.05,
    prox_ratio: float = 0.72,
    motion_thresh: float = 0.032,
    max_clusters: int = 3,
) -> list[dict[str, Any]]:
    n = len(tracks)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        bi = tracks[i]["box"]
        cxi, cyi, wi, hi = _box_center(bi)
        for j in range(i + 1, n):
            bj = tracks[j]["box"]
            cxj, cyj, wj, hj = _box_center(bj)
            iou = compute_box_iou(bi, bj)
            y_inter = max(0.0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
            y_ov_ratio = y_inter / max(1e-4, min(hi, hj))
            dx = abs(cxi - cxj)
            dy = abs(cyi - cyj)
            close_interaction = (
                y_ov_ratio >= 0.30
                and dx <= (wi + wj) * prox_ratio
                and dy <= 0.55 * max(hi, hj)
            )
            if iou >= iou_merge_thresh or close_interaction:
                _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    clusters: list[dict[str, Any]] = []
    for members in groups.values():
        m_tracks = [tracks[i] for i in members]
        x0 = min(t["box"][0] for t in m_tracks)
        y0 = min(t["box"][1] for t in m_tracks)
        x1 = max(t["box"][2] for t in m_tracks)
        y1 = max(t["box"][3] for t in m_tracks)
        union_raw = [x0, y0, x1, y1]
        crop_box = expand_box_with_margin(union_raw, margin=0.16, min_side=0.28)
        mot = max(float(t["motion_energy"]) for t in m_tracks)
        n_mem = len(m_tracks)
        is_act = mot >= (motion_thresh * (0.75 if n_mem >= 2 else 1.0))
        area = max(1e-4, (x1 - x0) * (y1 - y0))
        priority = (1.0 if is_act else 0.25) * (mot + 0.02) * (1.0 + 0.35 * (n_mem - 1)) * (area ** 0.2)
        clusters.append(
            {
                "member_ids": sorted(int(t["track_id"]) for t in m_tracks),
                "raw_box": [round(float(v), 4) for v in union_raw],
                "crop_box": crop_box,
                "motion_energy": round(mot, 4),
                "is_active": bool(is_act),
                "is_interaction": n_mem >= 2,
                "priority": round(float(priority), 5),
                "score": round(max(float(t["score"]) for t in m_tracks), 3),
            }
        )

    clusters.sort(key=lambda c: c["priority"], reverse=True)
    selected = [c for c in clusters if c["is_active"]][:max_clusters]
    if not selected and clusters:
        selected = clusters[:1]
    for cid, c in enumerate(selected, start=1):
        c["cluster_id"] = cid
    return selected


def crop_cluster_clip(frames_rgb_u8: np.ndarray, box_norm: list[float], out_size: int = 224) -> np.ndarray:
    t, h, w, _ = frames_rgb_u8.shape
    x0 = max(0, min(w - 4, round(box_norm[0] * w)))
    y0 = max(0, min(h - 4, round(box_norm[1] * h)))
    x1 = max(x0 + 4, min(w, round(box_norm[2] * w)))
    y1 = max(y0 + 4, min(h, round(box_norm[3] * h)))
    out = np.empty((t, out_size, out_size, 3), dtype=np.uint8)
    for fi in range(t):
        out[fi] = cv2.resize(frames_rgb_u8[fi, y0:y1, x0:x1], (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return out


class CausalMotionBlobDetector:
    """100% Zero-Pretrain strictly causal foreground motion-blob detector (0 learned weights)."""

    def __init__(
        self,
        ema_alpha: float = 0.08,
        diff_thresh: float = 18.0,
        min_area_ratio: float = 0.008,
        max_area_ratio: float = 0.72,
        max_detections: int = 12,
        proc_width: int = 224,
    ):
        self.ema_alpha = float(ema_alpha)
        self.diff_thresh = float(diff_thresh)
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.max_detections = int(max_detections)
        self.proc_width = int(proc_width)
        self._bg_gray: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._bg_gray = None
        self._prev_gray = None

    def _to_small_gray(self, frame_rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame_rgb_u8.shape[:2]
        if w > self.proc_width:
            scale = self.proc_width / float(w)
            small = cv2.resize(
                frame_rgb_u8, (self.proc_width, max(32, round(h * scale))), interpolation=cv2.INTER_AREA
            )
        else:
            small = frame_rgb_u8
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        valid_mask = (small.max(axis=2) > 6).astype(np.uint8)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
        return gray_blur, valid_mask

    def update_frame(self, frame_rgb_u8: np.ndarray) -> list[tuple[list[float], float]]:
        gray, valid_mask = self._to_small_gray(frame_rgb_u8)
        h, w = gray.shape

        if self._bg_gray is None or self._bg_gray.shape != gray.shape:
            self._bg_gray = gray.copy()
            self._prev_gray = gray.copy()
            return []

        diff_bg = np.abs(gray - self._bg_gray)
        diff_prev = np.abs(gray - self._prev_gray) if self._prev_gray is not None else diff_bg
        combined = np.maximum(diff_bg, 0.9 * diff_prev) * valid_mask

        active_px = combined > self.diff_thresh
        alpha_map = np.where(active_px, self.ema_alpha * 0.25, self.ema_alpha).astype(np.float32)
        self._bg_gray = (1.0 - alpha_map) * self._bg_gray + alpha_map * gray
        self._prev_gray = gray

        valid_vals = combined[valid_mask > 0]
        if valid_vals.size < 16:
            return []
        adaptive_thr = max(self.diff_thresh, float(valid_vals.mean() + 2.0 * valid_vals.std()))
        mask = (combined >= adaptive_thr).astype(np.uint8) * 255

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 13))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        mask = cv2.dilate(mask, k_open, iterations=1)

        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total_area = float(max(1, h * w))
        dets: list[tuple[list[float], float]] = []
        for lbl_idx in range(1, n_lbl):
            x, y, bw, bh, area = [int(v) for v in stats[lbl_idx]]
            box_area_ratio = float(bw * bh) / total_area
            if box_area_ratio < self.min_area_ratio or box_area_ratio > self.max_area_ratio:
                continue
            if area < max(18, int(0.0025 * total_area)):
                continue
            roi_energy = float(combined[y : y + bh, x : x + bw].mean())
            score = float(np.clip(0.35 + (roi_energy / 90.0), 0.35, 0.99))
            box_norm = [
                float(np.clip(x / float(w), 0.0, 1.0)),
                float(np.clip(y / float(h), 0.0, 1.0)),
                float(np.clip((x + bw) / float(w), 0.0, 1.0)),
                float(np.clip((y + bh) / float(h), 0.0, 1.0)),
            ]
            dets.append((box_norm, round(score, 3)))

        dets.sort(key=lambda item: item[1], reverse=True)
        return dets[: self.max_detections]

    def detect_frames(self, frames_rgb_u8: np.ndarray) -> list[list[tuple[list[float], float]]]:
        return [self.update_frame(frames_rgb_u8[i]) for i in range(frames_rgb_u8.shape[0])]


class ZeroPretrainMultiRegionPipeline:
    """Zero-Pretrain Detect -> Pure-NumPy Hungarian Track -> Interaction Grouping Pipeline."""

    def __init__(self, max_clusters: int = 3, diff_thresh: float = 18.0):
        self.max_clusters = max_clusters
        self.detector = CausalMotionBlobDetector(diff_thresh=diff_thresh)
        self.tracker = OnlineHungarianTracker(iou_thresh=0.15, max_center_dist=0.25, max_age=2)

    def reset(self) -> None:
        self.detector.reset()
        self.tracker.reset()

    def analyze_clip(
        self,
        frames_rgb_u8: np.ndarray,
        reset_tracker: bool = True,
        sample_indices: tuple[int, ...] = (2, 5, 7),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if reset_tracker:
            self.reset()

        t_len = frames_rgb_u8.shape[0]
        idxs = {min(t_len - 1, max(0, i)) for i in sample_indices}
        for fi in range(t_len):
            dets = self.detector.update_frame(frames_rgb_u8[fi])
            if fi in idxs:
                self.tracker.update(dets)

        track_dicts: list[dict[str, Any]] = []
        for tr in sorted(self.tracker.tracks.values(), key=lambda x: x.track_id):
            hist = tr.history if tr.history else [tr.box]
            ux0 = min(b[0] for b in hist)
            uy0 = min(b[1] for b in hist)
            ux1 = max(b[2] for b in hist)
            uy1 = max(b[3] for b in hist)
            mot = compute_track_motion_energy(frames_rgb_u8, [ux0, uy0, ux1, uy1])
            track_dicts.append(
                {
                    "track_id": int(tr.track_id),
                    "box": [round(float(v), 4) for v in tr.box],
                    "traj_box": [round(float(v), 4) for v in (ux0, uy0, ux1, uy1)],
                    "score": round(float(tr.score), 3),
                    "hits": int(tr.hits),
                    "observed": tr.misses == 0,
                    "motion_energy": round(mot, 4),
                }
            )

        clusters = cluster_interacting_tracks(
            track_dicts,
            iou_merge_thresh=0.05,
            prox_ratio=0.72,
            motion_thresh=0.028,
            max_clusters=self.max_clusters,
        )
        return {
            "tracks": track_dicts,
            "clusters": clusters,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
