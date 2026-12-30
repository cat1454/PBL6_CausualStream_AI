"""Stable per-person identity layer above `CausalByteTracker` (pure NumPy/SciPy, zero torch, in-memory only).

`CausalByteTracker` deletes tracks after 12 missed updates and has no appearance model, so a person hidden
for a few seconds returns with a new raw track ID. This registry maintains non-reused session person IDs
using place/time gating as the primary decision and L2-normalised CLIP appearance as a veto and tie-breaker.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

STATUS_VISIBLE = "visible"
STATUS_OCCLUDED = "occluded"
STATUS_LEFT = "left"
_STATUS_RANK: dict[str, int] = {STATUS_VISIBLE: 0, STATUS_OCCLUDED: 1, STATUS_LEFT: 2}
_UNIT_NORM_EPS = 1e-8


@dataclass(frozen=True)
class IdentityConfig:
    """Configuration for stable person identity re-acquisition and exit detection."""

    reach_base: float = 0.6  # Base spatial reach in units of mean box height
    reach_per_sec: float = 0.8  # Extra spatial reach per second of occlusion gap
    reach_max: float = 3.0  # Upper cap on spatial reach in box heights
    long_gap_sec: float = 10.0  # Gap beyond which spatial reach shrinks to `reach_long`
    reach_long: float = 1.0  # Fixed spatial reach (box heights) for gaps > `long_gap_sec`
    motion_horizon_sec: float = 1.5  # Max seconds to extrapolate last velocity for matching
    resume_verify_sec: float = 0.6  # Min missing gap before verifying a resumed raw track's look
    resume_min_cos: float = 0.80  # Min cosine similarity to trust a resumed raw track binding
    min_height_ratio: float = 0.5  # Minimum allowed new/old box height ratio
    max_height_ratio: float = 2.0  # Maximum allowed new/old box height ratio
    max_gap_sec: float = 120.0  # Missing duration after which an identity becomes "left"
    max_no_emb_gap_sec: float = 5.0  # Maximum gap allowed when either embedding is missing
    cos_gap_short_sec: float = 3.0  # Upper gap bound for the short-gap cosine veto
    cos_gap_mid_sec: float = 30.0  # Upper gap bound for the medium-gap cosine veto
    cos_thresh_short: float = 0.75  # Minimum cosine similarity for gap <= 3 s
    cos_thresh_mid: float = 0.83  # Minimum cosine similarity for gap <= 30 s
    cos_thresh_long: float = 0.88  # Minimum cosine similarity for gap > 30 s
    missing_emb_cost: float = 0.20  # Appearance cost penalty when an embedding is missing
    ambiguity_margin: float = 0.10  # Margin over best alternative identity or new track
    edge_margin_frac: float = 0.02  # Frame border margin (2% of width/height) for exit checks
    exit_vel_thresh: float = 0.15  # Outward velocity threshold (box heights/s) to mark "left"
    exit_missing_sec: float = 1.0  # Minimum missing duration (s) before an edge exit is "left"
    side_edge_left_sec: float = 15.0  # Missing duration (s) after which a left/right-edge identity becomes "left"
    occluded_after_sec: float = 1.0  # Missing duration (s) before display status flips to "occluded"
    roster_min_presence_sec: float = 3.0  # Min presence duration (s) to keep non-visible identities in roster()
    vel_ema_alpha: float = 0.4  # Smoothing factor for per-identity velocity EMA
    emb_ema_alpha: float = 0.2  # Smoothing factor for L2-normalised appearance embedding EMA
    max_roster: int = 50  # Maximum roster size and maximum retained "left" identities
    min_dt_sec: float = 1e-3  # Guard against division by zero on near-identical timestamps
    min_box_height: float = 1.0  # Guard against degenerate zero-height boxes
    infeasible_cost: float = 1e6  # Sentinel cost for gated-out pairs in Hungarian assignment


@dataclass
class _PersonIdentity:
    person_id: int
    first_seen_sec: float
    last_seen_sec: float
    status: str
    bound_raw_id: int | None
    last_box: np.ndarray | None
    img_w: int
    img_h: int
    vel_h: tuple[float, float] = (0.0, 0.0)
    vel_initialized: bool = False
    embedding: np.ndarray | None = None


def _box_height(box: np.ndarray, min_h: float) -> float:
    return max(min_h, float(box[3]) - float(box[1]))


def _bottom_center(box: np.ndarray) -> tuple[float, float]:
    # Bottom-centre (ground-plane contact) stays stable when the upper body is cut or posture shifts.
    return 0.5 * (float(box[0]) + float(box[2])), float(box[3])


def _box_center(box: np.ndarray) -> tuple[float, float]:
    return 0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3]))


def _normalize_vec(vec: np.ndarray | None) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= _UNIT_NORM_EPS:
        return None
    return (arr / norm).astype(np.float32)


def _cos_veto_thresh(gap: float, cfg: IdentityConfig) -> float:
    if gap <= cfg.cos_gap_short_sec:
        return cfg.cos_thresh_short
    if gap <= cfg.cos_gap_mid_sec:
        return cfg.cos_thresh_mid
    return cfg.cos_thresh_long


def _is_exiting_edge(ident: _PersonIdentity, cfg: IdentityConfig) -> bool:
    if ident.last_box is None or ident.img_w <= 0 or ident.img_h <= 0:
        return False
    x1, y1, x2, y2 = [float(v) for v in ident.last_box]
    vx, vy = ident.vel_h
    w, h = float(ident.img_w), float(ident.img_h)
    mx, my = cfg.edge_margin_frac * w, cfg.edge_margin_frac * h
    if x1 <= mx and vx <= -cfg.exit_vel_thresh:
        return True
    if x2 >= (w - mx) and vx >= cfg.exit_vel_thresh:
        return True
    if y1 <= my and vy <= -cfg.exit_vel_thresh:
        return True
    return bool(y2 >= (h - my) and vy >= cfg.exit_vel_thresh)


def _touches_side_edge(ident: _PersonIdentity, cfg: IdentityConfig) -> bool:
    if ident.last_box is None or ident.img_w <= 0 or ident.img_h <= 0:
        return False
    w = float(ident.img_w)
    mx = cfg.edge_margin_frac * w
    x1 = float(ident.last_box[0])
    x2 = float(ident.last_box[2])
    return x1 <= mx or x2 >= (w - mx)


def _should_mark_left(ident: _PersonIdentity, gap: float, cfg: IdentityConfig) -> bool:
    if gap > cfg.max_gap_sec:
        return True
    if gap >= cfg.exit_missing_sec and _is_exiting_edge(ident, cfg):
        return True
    return gap >= cfg.side_edge_left_sec and _touches_side_edge(ident, cfg)


def _passes_place_time_gate(
    cand: _PersonIdentity,
    new_box: np.ndarray,
    ts_sec: float,
    cfg: IdentityConfig,
) -> tuple[bool, float, float, float]:
    if cand.last_box is None:
        return False, 0.0, 0.0, 0.0
    gap = float(ts_sec) - cand.last_seen_sec
    if gap < 0.0 or gap > cfg.max_gap_sec:
        return False, gap, 0.0, 0.0
    h_old = _box_height(cand.last_box, cfg.min_box_height)
    h_new = _box_height(new_box, cfg.min_box_height)
    h_ratio = h_new / h_old
    if not (cfg.min_height_ratio <= h_ratio <= cfg.max_height_ratio):
        return False, gap, 0.0, 0.0
    allowed_reach = (
        cfg.reach_long
        if gap > cfg.long_gap_sec
        else min(cfg.reach_base + cfg.reach_per_sec * gap, cfg.reach_max)
    )
    ox, oy = _bottom_center(cand.last_box)
    nx, ny = _bottom_center(new_box)
    dt_pred = min(gap, cfg.motion_horizon_sec)
    px = ox + cand.vel_h[0] * h_old * dt_pred
    py = oy + cand.vel_h[1] * h_old * dt_pred
    dist_px = min(float(np.hypot(nx - ox, ny - oy)), float(np.hypot(nx - px, ny - py)))
    dist_h = dist_px / (0.5 * (h_old + h_new))
    return dist_h <= allowed_reach, gap, dist_h, allowed_reach


def _display_status(ident: _PersonIdentity, ts_sec: float, cfg: IdentityConfig) -> str:
    if ident.status == STATUS_LEFT:
        return STATUS_LEFT
    if (ts_sec - ident.last_seen_sec) >= cfg.occluded_after_sec:
        return STATUS_OCCLUDED
    return STATUS_VISIBLE


def _pair_cost(
    gap: float,
    dist_h: float,
    allowed_reach: float,
    new_emb: np.ndarray | None,
    cand_emb: np.ndarray | None,
    cfg: IdentityConfig,
) -> float | None:
    if new_emb is not None and cand_emb is not None:
        cos = float(np.clip(np.dot(new_emb, cand_emb), -1.0, 1.0))
        if cos < _cos_veto_thresh(gap, cfg):
            return None
        app_cost = 1.0 - cos
    else:
        if gap > cfg.max_no_emb_gap_sec:
            return None
        app_cost = cfg.missing_emb_cost
    return (dist_h / max(cfg.min_dt_sec, allowed_reach)) + app_cost


def _solve_hungarian_with_margin(
    cost: np.ndarray,
    valid: np.ndarray,
    margin: float,
) -> dict[int, int]:
    if cost.size == 0 or not bool(valid.any()):
        return {}
    row_ind, col_ind = linear_sum_assignment(cost)
    matches: dict[int, int] = {}
    for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if not valid[r, c]:
            continue
        pair_cost = float(cost[r, c])
        alt_cands = [float(cost[r, c2]) for c2 in range(cost.shape[1]) if c2 != c and valid[r, c2]]
        alt_tracks = [float(cost[r2, c]) for r2 in range(cost.shape[0]) if r2 != r and valid[r2, c]]
        best_alt = min(alt_cands + alt_tracks, default=float("inf"))
        if best_alt <= pair_cost + margin:
            continue
        matches[r] = c
    return matches


def _build_output_entry(
    entry: dict[str, Any],
    person_id: int,
    raw_id: int,
    first_seen_sec: float,
    reacquired: bool,
) -> dict[str, Any]:
    out = dict(entry)
    box = entry["box_xyxy"]
    out["box_xyxy"] = np.array(box, dtype=np.float32, copy=True) if isinstance(box, np.ndarray) else list(box)
    out["track_id"] = int(person_id)
    out["raw_track_id"] = int(raw_id)
    out["first_seen_sec"] = float(first_seen_sec)
    out["reacquired"] = bool(reacquired)
    return out


DEFAULT_IDENTITY_CONFIG = IdentityConfig()


class TrackIdentityRegistry:
    """Session-only registry mapping volatile tracker raw IDs to persistent person IDs."""

    def __init__(self, config: IdentityConfig = DEFAULT_IDENTITY_CONFIG) -> None:
        self.config = config
        self._next_person_id = 1
        self._identities: dict[int, _PersonIdentity] = {}
        self._raw_to_person: dict[int, int] = {}

    def _mark_left(self, ident: _PersonIdentity) -> None:
        ident.status = STATUS_LEFT
        if ident.bound_raw_id is not None:
            if self._raw_to_person.get(ident.bound_raw_id) == ident.person_id:
                del self._raw_to_person[ident.bound_raw_id]
            ident.bound_raw_id = None
        ident.embedding = None
        ident.last_box = None

    def _prune_left(self) -> None:
        left_ids = [ident for ident in self._identities.values() if ident.status == STATUS_LEFT]
        if len(left_ids) <= self.config.max_roster:
            return
        left_ids.sort(key=lambda ident: (-ident.last_seen_sec, ident.person_id))
        for stale in left_ids[self.config.max_roster :]:
            self._identities.pop(stale.person_id, None)

    def _update_missing_statuses(self, ts_sec: float, active_person_ids: set[int]) -> None:
        for ident in list(self._identities.values()):
            if ident.person_id in active_person_ids or ident.status == STATUS_LEFT:
                continue
            gap = float(ts_sec) - ident.last_seen_sec
            if _should_mark_left(ident, gap, self.config):
                self._mark_left(ident)
            else:
                ident.status = STATUS_OCCLUDED if gap >= self.config.occluded_after_sec else STATUS_VISIBLE
        self._prune_left()

    def _update_observed_motion(
        self,
        ident: _PersonIdentity,
        new_box: np.ndarray,
        ts_sec: float,
        img_w: int,
        img_h: int,
    ) -> None:
        dt = float(ts_sec) - ident.last_seen_sec
        if ident.last_box is not None and dt >= self.config.min_dt_sec:
            prev_cx, prev_cy = _box_center(ident.last_box)
            curr_cx, curr_cy = _box_center(new_box)
            mean_h = 0.5 * (
                _box_height(ident.last_box, self.config.min_box_height)
                + _box_height(new_box, self.config.min_box_height)
            )
            inst_vx = (curr_cx - prev_cx) / (dt * mean_h)
            inst_vy = (curr_cy - prev_cy) / (dt * mean_h)
            if not ident.vel_initialized:
                ident.vel_h = (inst_vx, inst_vy)
                ident.vel_initialized = True
            else:
                a = self.config.vel_ema_alpha
                ident.vel_h = (
                    a * inst_vx + (1.0 - a) * ident.vel_h[0],
                    a * inst_vy + (1.0 - a) * ident.vel_h[1],
                )
        ident.last_box = new_box.copy()
        ident.last_seen_sec = float(ts_sec)
        ident.img_w = int(img_w)
        ident.img_h = int(img_h)
        ident.status = STATUS_VISIBLE

    def _rebind_identity(
        self,
        ident: _PersonIdentity,
        raw_id: int,
        new_box: np.ndarray,
        ts_sec: float,
        img_w: int,
        img_h: int,
    ) -> None:
        if ident.bound_raw_id is not None and self._raw_to_person.get(ident.bound_raw_id) == ident.person_id:
            del self._raw_to_person[ident.bound_raw_id]
        ident.bound_raw_id = raw_id
        self._raw_to_person[raw_id] = ident.person_id
        ident.last_box = new_box.copy()
        ident.last_seen_sec = float(ts_sec)
        ident.img_w = int(img_w)
        ident.img_h = int(img_h)
        ident.status = STATUS_VISIBLE
        ident.vel_h = (0.0, 0.0)
        ident.vel_initialized = False

    def _spawn_identity(
        self,
        raw_id: int,
        new_box: np.ndarray,
        ts_sec: float,
        img_w: int,
        img_h: int,
    ) -> _PersonIdentity:
        pid = self._next_person_id
        self._next_person_id += 1
        ident = _PersonIdentity(
            person_id=pid,
            first_seen_sec=float(ts_sec),
            last_seen_sec=float(ts_sec),
            status=STATUS_VISIBLE,
            bound_raw_id=raw_id,
            last_box=new_box.copy(),
            img_w=int(img_w),
            img_h=int(img_h),
        )
        self._identities[pid] = ident
        self._raw_to_person[raw_id] = pid
        return ident

    def _partition_active(
        self,
        active: list[dict[str, Any]],
        ts_sec: float,
        embed_fn: Callable[[list[np.ndarray]], np.ndarray] | None,
    ) -> tuple[
        list[tuple[int, dict[str, Any], np.ndarray, _PersonIdentity]],
        list[tuple[int, int, dict[str, Any], np.ndarray, _PersonIdentity]],
        list[tuple[int, int, dict[str, Any], np.ndarray]],
    ]:
        bound_ok: list[tuple[int, dict[str, Any], np.ndarray, _PersonIdentity]] = []
        bound_verify: list[tuple[int, int, dict[str, Any], np.ndarray, _PersonIdentity]] = []
        new_entries: list[tuple[int, int, dict[str, Any], np.ndarray]] = []
        claimed_pids: set[int] = set()
        for entry_idx, entry in enumerate(active):
            raw_id = int(entry["track_id"])
            box = np.asarray(entry["box_xyxy"], dtype=np.float32).reshape(4)
            pid = self._raw_to_person.get(raw_id)
            ident = self._identities.get(pid) if pid is not None else None
            if ident is not None and ident.status != STATUS_LEFT and ident.person_id not in claimed_pids:
                claimed_pids.add(ident.person_id)
                gap = ts_sec - ident.last_seen_sec
                if gap >= self.config.resume_verify_sec and embed_fn is not None and ident.embedding is not None:
                    bound_verify.append((entry_idx, raw_id, entry, box, ident))
                else:
                    bound_ok.append((raw_id, entry, box, ident))
            else:
                new_entries.append((entry_idx, raw_id, entry, box))
        return bound_ok, bound_verify, new_entries

    def _verify_resumed_entries(
        self,
        bound_verify: list[tuple[int, int, dict[str, Any], np.ndarray, _PersonIdentity]],
        embed_fn: Callable[[list[np.ndarray]], np.ndarray],
        emb_cache: dict[int, np.ndarray | None],
    ) -> tuple[
        list[tuple[int, dict[str, Any], np.ndarray, _PersonIdentity]],
        list[tuple[int, int, dict[str, Any], np.ndarray]],
    ]:
        kept: list[tuple[int, dict[str, Any], np.ndarray, _PersonIdentity]] = []
        demoted: list[tuple[int, int, dict[str, Any], np.ndarray]] = []
        raw_embs = np.asarray(embed_fn([item[3] for item in bound_verify]), dtype=np.float32)
        for pos, (entry_idx, raw_id, entry, box, ident) in enumerate(bound_verify):
            emb = _normalize_vec(raw_embs[pos])
            emb_cache[entry_idx] = emb
            if emb is not None and ident.embedding is not None:
                cos = float(np.clip(np.dot(emb, ident.embedding), -1.0, 1.0))
                if cos < self.config.resume_min_cos:
                    if self._raw_to_person.get(raw_id) == ident.person_id:
                        del self._raw_to_person[raw_id]
                    if ident.bound_raw_id == raw_id:
                        ident.bound_raw_id = None
                    demoted.append((entry_idx, raw_id, entry, box))
                    continue
            kept.append((raw_id, entry, box, ident))
        return kept, demoted

    def _match_new_entries(
        self,
        new_entries: list[tuple[int, int, dict[str, Any], np.ndarray]],
        candidates: list[_PersonIdentity],
        ts_sec: float,
        embed_fn: Callable[[list[np.ndarray]], np.ndarray] | None,
        emb_cache: dict[int, np.ndarray | None],
    ) -> dict[int, int]:
        if not new_entries or not candidates:
            return {}
        m, c = len(new_entries), len(candidates)
        gated: dict[tuple[int, int], tuple[float, float, float]] = {}
        need_emb: list[int] = []
        for i, (_, _, _, box) in enumerate(new_entries):
            has_cand = False
            for j, cand in enumerate(candidates):
                ok, gap, dist_h, reach = _passes_place_time_gate(cand, box, ts_sec, self.config)
                if ok:
                    gated[(i, j)] = (gap, dist_h, reach)
                    has_cand = True
            if has_cand:
                need_emb.append(i)
        if not gated:
            return {}

        new_embs: dict[int, np.ndarray | None] = {}
        to_encode: list[int] = []
        for i in need_emb:
            entry_idx = new_entries[i][0]
            if entry_idx in emb_cache:
                new_embs[i] = emb_cache[entry_idx]
            else:
                to_encode.append(i)
        if embed_fn is not None and to_encode:
            raw_embs = np.asarray(embed_fn([new_entries[i][3] for i in to_encode]), dtype=np.float32)
            for pos, i in enumerate(to_encode):
                emb = _normalize_vec(raw_embs[pos])
                emb_cache[new_entries[i][0]] = emb
                new_embs[i] = emb

        cost = np.full((m, c), self.config.infeasible_cost, dtype=np.float64)
        valid = np.zeros((m, c), dtype=bool)
        for (i, j), (gap, dist_h, reach) in gated.items():
            pair_c = _pair_cost(gap, dist_h, reach, new_embs.get(i), candidates[j].embedding, self.config)
            if pair_c is not None:
                cost[i, j] = pair_c
                valid[i, j] = True
        return _solve_hungarian_with_margin(cost, valid, self.config.ambiguity_margin)

    def assign(
        self,
        active: list[dict[str, Any]],
        ts_sec: float,
        img_w: int,
        img_h: int,
        embed_fn: Callable[[list[np.ndarray]], np.ndarray] | None = None,
    ) -> list[dict[str, Any]]:
        """Assign stable person IDs to tracker `active` entries without mutating inputs."""
        ts = float(ts_sec)
        bound_ok, bound_verify, new_entries = self._partition_active(active, ts, embed_fn)
        emb_cache: dict[int, np.ndarray | None] = {}
        if bound_verify and embed_fn is not None:
            kept, demoted = self._verify_resumed_entries(bound_verify, embed_fn, emb_cache)
            bound_ok.extend(kept)
            new_entries.extend(demoted)
            new_entries.sort(key=lambda item: item[0])

        outputs: list[dict[str, Any]] = []
        active_person_ids: set[int] = set()
        for raw_id, entry, box, ident in bound_ok:
            self._update_observed_motion(ident, box, ts, img_w, img_h)
            active_person_ids.add(ident.person_id)
            outputs.append(_build_output_entry(entry, ident.person_id, raw_id, ident.first_seen_sec, False))

        self._update_missing_statuses(ts, active_person_ids)
        candidates = sorted(
            (
                ident
                for ident in self._identities.values()
                if ident.person_id not in active_person_ids and ident.status != STATUS_LEFT
            ),
            key=lambda ident: ident.person_id,
        )
        matches = self._match_new_entries(new_entries, candidates, ts, embed_fn, emb_cache)
        for i, (_, raw_id, entry, box) in enumerate(new_entries):
            if i in matches:
                cand = candidates[matches[i]]
                self._rebind_identity(cand, raw_id, box, ts, img_w, img_h)
                outputs.append(_build_output_entry(entry, cand.person_id, raw_id, cand.first_seen_sec, True))
            else:
                ident = self._spawn_identity(raw_id, box, ts, img_w, img_h)
                outputs.append(_build_output_entry(entry, ident.person_id, raw_id, ident.first_seen_sec, False))

        outputs.sort(key=lambda r: int(r["track_id"]))
        return outputs

    def observe_embedding(self, person_id: int, emb: np.ndarray) -> None:
        """Update a person's running EMA appearance embedding with an L2-normalised vector."""
        ident = self._identities.get(int(person_id))
        if ident is None or ident.status == STATUS_LEFT:
            return
        vec = _normalize_vec(emb)
        if vec is None:
            return
        if ident.embedding is None:
            ident.embedding = vec
            return
        a = self.config.emb_ema_alpha
        ident.embedding = _normalize_vec((1.0 - a) * ident.embedding + a * vec)

    def roster(self, ts_sec: float) -> list[dict[str, Any]]:
        """Return up to `max_roster` identities ordered visible -> occluded -> left, newest last_seen first."""
        ts = float(ts_sec)
        for ident in list(self._identities.values()):
            if ident.status != STATUS_LEFT:
                gap = ts - ident.last_seen_sec
                if _should_mark_left(ident, gap, self.config):
                    self._mark_left(ident)
        self._prune_left()

        entries = [
            (status, ident)
            for ident in self._identities.values()
            if (status := _display_status(ident, ts, self.config)) == STATUS_VISIBLE
            or (ident.last_seen_sec - ident.first_seen_sec) >= self.config.roster_min_presence_sec
        ]
        entries.sort(key=lambda pair: (_STATUS_RANK[pair[0]], -pair[1].last_seen_sec, pair[1].person_id))
        return [
            {
                "track_id": ident.person_id,
                "status": status,
                "first_seen_sec": float(ident.first_seen_sec),
                "last_seen_sec": float(ident.last_seen_sec),
            }
            for status, ident in entries[: self.config.max_roster]
        ]
