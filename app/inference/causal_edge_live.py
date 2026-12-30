"""Causal Edge Live v2 frame adapter for the existing session/WebSocket contract.

The upstream demo owns a global video source. Here the model bundle is shared,
while each session has its own tracker, scene memory and caption history.
"""

from __future__ import annotations

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from app.core.config import (
    DEFAULT_CAUSAL_EDGE_REVIEW_LOOKAHEAD_SECONDS,
    DEFAULT_CAUSAL_EDGE_REVIEW_WINDOW_SECONDS,
)
from app.inference.edge_review import (
    MS_PER_SECOND,
    SUMMARY_WINDOW_MS,
    ReviewLane,
    ReviewWindowFn,
    TakeSnapshotFn,
)

VENDOR_ROOT = Path(__file__).resolve().parents[2] / "vendor" / "causal_edge_live_caption"
UPSTREAM_COMMIT = "61d804533488dcd99f5d538f0cb1f6bd6c68d836"
SUMMARY_WINDOW_SEC = SUMMARY_WINDOW_MS / MS_PER_SECOND
RECOGNITION_INTERVAL_MS = 1_000
MAX_ROSTER_SIZE = 50
REVIEW_WORKER_THREADS = 1
SHA256_CHUNK_SIZE = 1 << 20
REQUIRED_FILES = (
    "output/pt_scene_memory_full/r1_v3_scene4d_dev_winner.pt",
    "output/pt_n2/r2_late_gated_det.pt",
    "output/pt_n2/r3_causal_temporal_det.pt",
    "output/pt_r4_v2/r4_v2_causal_trained.pt",
    "output/pt_c1_refined/kaggle_out/out/A_gru_s42_lr0.5_f1_T2.pt",
    "output/pt_stage3/c2_event_captioner.pt",
)


def assets_available() -> bool:
    return all((VENDOR_ROOT / name).is_file() for name in REQUIRED_FILES)


def verify_assets() -> None:
    manifest = VENDOR_ROOT / "scripts" / "SHA256SUMS.txt"
    hashes = {
        name: digest
        for digest, name in (
            line.split() for line in manifest.read_text(encoding="ascii").splitlines()
        )
    }
    if set(hashes) != {Path(name).name for name in REQUIRED_FILES}:
        raise ValueError("Live v2 checksum manifest does not match the required checkpoints")
    for name in REQUIRED_FILES:
        path = VENDOR_ROOT / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(SHA256_CHUNK_SIZE), b""):
                digest.update(chunk)
        if digest.hexdigest() != hashes[path.name]:
            raise ValueError(f"Causal Edge Live v2 checkpoint failed SHA-256: {path.name}")


@dataclass
class EdgeStream:
    pipeline_state: Any
    review_lane: ReviewLane | None = None
    last_frame_index: int = -1
    last_timestamp_ms: int = -1
    last_recognition_ms: int = -1
    last_summary_end_ms: int = 0
    last_person_caption: dict[int, str] = field(default_factory=dict)
    finalized: bool = False


class CausalEdgeLiveRuntime:
    def __init__(
        self,
        device: str,
        max_active_tracks: int = 4,
        use_sahi: bool = False,
        review_window_sec: int = DEFAULT_CAUSAL_EDGE_REVIEW_WINDOW_SECONDS,
        review_lookahead_sec: int = DEFAULT_CAUSAL_EDGE_REVIEW_LOOKAHEAD_SECONDS,
        *,
        take_review_snapshot: TakeSnapshotFn | None = None,
        review_window: ReviewWindowFn | None = None,
    ) -> None:
        self.device = device
        self.max_active_tracks = max_active_tracks
        self.use_sahi = use_sahi
        self.review_window_sec = review_window_sec
        self.review_lookahead_sec = review_lookahead_sec
        self._take_review_snapshot = take_review_snapshot
        self._review_window = review_window
        self._review_executor: ThreadPoolExecutor | None = None
        self.pipe: Any = None
        self.streams: dict[str, EdgeStream] = {}

    def load(self) -> None:
        if not assets_available():
            raise FileNotFoundError(
                "Causal Edge Live v2 checkpoints are missing; "
                "run scripts.download_weights --preset live"
            )
        verify_assets()
        if str(VENDOR_ROOT) not in sys.path:
            sys.path.insert(0, str(VENDOR_ROOT))
        from online_lvc_pt.live_pipeline import LivePerPersonPipeline

        self.pipe = LivePerPersonPipeline(
            device=self.device,
            max_active_tracks=self.max_active_tracks,
            use_sahi=self.use_sahi,
            n2_dir=VENDOR_ROOT / "output/pt_n2",
            stage3_dir=VENDOR_ROOT / "output/pt_stage3",
            r1_v2_ckpt=VENDOR_ROOT / REQUIRED_FILES[0],
            r4_ckpt=VENDOR_ROOT / REQUIRED_FILES[3],
            c1_person_ckpt=VENDOR_ROOT / REQUIRED_FILES[4],
        )

    def _ensure_review_executor(self) -> ThreadPoolExecutor:
        if self._review_executor is None:
            self._review_executor = ThreadPoolExecutor(
                max_workers=REVIEW_WORKER_THREADS,
                thread_name_prefix="causal-edge-review",
            )
        return self._review_executor

    def initialize_session(self, session_id: str, review: bool = True) -> None:
        if self.pipe is None:
            raise RuntimeError("Causal Edge Live v2 pipeline is not loaded")
        existing = self.streams.pop(session_id, None)
        if existing is not None and existing.review_lane is not None:
            existing.review_lane.close()
        review_lane: ReviewLane | None = None
        if review and self.review_window_sec > 0:
            review_lane = ReviewLane(
                self.pipe,
                self._ensure_review_executor(),
                self.review_window_sec,
                self.review_lookahead_sec,
                take_snapshot=self._take_review_snapshot,
                review_fn=self._review_window,
            )
        self.streams[session_id] = EdgeStream(
            self.pipe.create_stream_state(),
            review_lane=review_lane,
        )

    def release_session(self, session_id: str) -> None:
        stream = self.streams.pop(session_id, None)
        if stream is not None and stream.review_lane is not None:
            stream.review_lane.close()

    def close(self) -> None:
        for stream in list(self.streams.values()):
            if stream.review_lane is not None:
                stream.review_lane.close()
        self.streams.clear()
        if self._review_executor is not None:
            self._review_executor.shutdown(wait=False, cancel_futures=True)
            self._review_executor = None
        self.pipe = None

    @staticmethod
    def _summary_event(
        summary: dict[str, Any], start_ms: int, end_ms: int
    ) -> dict[str, Any] | None:
        people = summary.get("people") or []
        if not any(person.get("actions") for person in people):
            return None
        return {
            "kind": "scene_caption",
            "start_ms": start_ms,
            "end_ms": end_ms,
            "caption": summary["text"],
            "payload": {"source": "scene_summary_v2", "people": people},
        }

    @staticmethod
    def _decode_rgb_frame(frame: bytes) -> Any:
        import cv2
        import numpy as np

        bgr = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid JPEG frame")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _person_caption_event(
        formatted_id: str, person: dict[str, Any], timestamp_ms: int, caption: str
    ) -> dict[str, Any]:
        return {
            "kind": "person_caption",
            "track_id": formatted_id,
            "start_ms": timestamp_ms,
            "end_ms": timestamp_ms,
            "caption": caption,
            "payload": {
                "track_id": formatted_id,
                "action": person.get("r1_action"),
                "action_conf": person.get("r1_conf"),
                "role": person.get("r2_object"),
                "carry": person.get("r3_carry") or [],
                "clarity": person.get("person_clarity"),
            },
        }

    @classmethod
    def _collect_persons(
        cls, stream: EdgeStream, snapshot: dict[str, Any], timestamp_ms: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        persons: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        for person in snapshot.get("persons") or ():
            box = tuple(max(0.0, min(1.0, float(v))) for v in person["box"])
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            track_id = int(person["track_id"])
            formatted_id = f"E{track_id}"
            caption = str(person.get("person_caption") or "").strip()
            first_seen_sec = person.get("first_seen_sec")
            first_seen_ms = (
                min(timestamp_ms, max(0, round(float(first_seen_sec) * MS_PER_SECOND)))
                if first_seen_sec is not None
                else None
            )
            persons.append({
                "track_id": formatted_id,
                "generation": 0,
                "bbox": box,
                "bbox_timestamp_ms": timestamp_ms,
                "action": person.get("r1_action"),
                "action_conf": person.get("r1_conf"),
                "role": person.get("r2_object"),
                "carry": person.get("r3_carry") or [],
                "caption": caption or None,
                "clarity": person.get("person_clarity"),
                "first_seen_ms": first_seen_ms,
                "reacquired": bool(person.get("reacquired", False)),
            })
            if caption and caption != stream.last_person_caption.get(track_id):
                stream.last_person_caption[track_id] = caption
                events.append(cls._person_caption_event(formatted_id, person, timestamp_ms, caption))
        return persons, events

    @staticmethod
    def _convert_roster(
        raw_roster: list[dict[str, Any]] | None, timestamp_ms: int
    ) -> list[dict[str, Any]]:
        if not raw_roster:
            return []
        entries = list(raw_roster)
        if len(entries) > MAX_ROSTER_SIZE:
            entries = sorted(
                entries,
                key=lambda item: float(item.get("last_seen_sec", 0.0)),
                reverse=True,
            )[:MAX_ROSTER_SIZE]
        roster: list[dict[str, Any]] = []
        for entry in entries:
            last_ms = min(
                timestamp_ms,
                max(0, round(float(entry["last_seen_sec"]) * MS_PER_SECOND)),
            )
            first_ms = min(
                last_ms,
                max(0, round(float(entry["first_seen_sec"]) * MS_PER_SECOND)),
            )
            roster.append({
                "track_id": f"E{int(entry['track_id'])}",
                "status": str(entry["status"]),
                "first_seen_ms": first_ms,
                "last_seen_ms": last_ms,
            })
        return roster

    def _collect_live_summaries(
        self, stream: EdgeStream, timestamp_ms: int
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while timestamp_ms >= stream.last_summary_end_ms + SUMMARY_WINDOW_MS:
            start_ms = stream.last_summary_end_ms
            end_ms = start_ms + SUMMARY_WINDOW_MS
            summary = self.pipe.scene_summary(
                stream.pipeline_state,
                start_ms / MS_PER_SECOND,
                end_ms / MS_PER_SECOND,
            )
            event = self._summary_event(summary, start_ms, end_ms)
            if event is not None:
                events.append(event)
            stream.last_summary_end_ms = end_ms
        return events

    def _trailing_live_summary(self, stream: EdgeStream) -> dict[str, Any] | None:
        if stream.last_timestamp_ms <= stream.last_summary_end_ms:
            return None
        summary = self.pipe.scene_summary(
            stream.pipeline_state,
            stream.last_summary_end_ms / MS_PER_SECOND,
            stream.last_timestamp_ms / MS_PER_SECOND,
        )
        return self._summary_event(
            summary, stream.last_summary_end_ms, stream.last_timestamp_ms
        )

    def process_frame(
        self, session_id: str, frame: bytes, frame_index: int, timestamp_ms: int
    ) -> dict[str, Any]:
        if self.pipe is None or session_id not in self.streams:
            raise RuntimeError("Causal Edge Live v2 session is not ready")
        stream = self.streams[session_id]
        if (
            stream.finalized
            or frame_index <= stream.last_frame_index
            or timestamp_ms <= stream.last_timestamp_ms
        ):
            raise ValueError(
                "Frames must have increasing indices and timestamps in an active session"
            )
        started = perf_counter()
        rgb = self._decode_rgb_frame(frame)
        due = (
            stream.last_recognition_ms < 0
            or timestamp_ms - stream.last_recognition_ms >= RECOGNITION_INTERVAL_MS
        )
        snapshot = self.pipe.step_frame(
            stream.pipeline_state, rgb, timestamp_ms / MS_PER_SECOND, run_recognition=due
        )
        if due:
            stream.last_recognition_ms = timestamp_ms
        persons, events = self._collect_persons(stream, snapshot, timestamp_ms)
        roster = self._convert_roster(snapshot.get("roster"), timestamp_ms)
        events.extend(self._collect_live_summaries(stream, timestamp_ms))
        stream.last_timestamp_ms = timestamp_ms
        stream.last_frame_index = frame_index
        if stream.review_lane is not None:
            stream.review_lane.maybe_submit(stream.pipeline_state, timestamp_ms)
            events.extend(stream.review_lane.drain())
        return {
            "persons": persons,
            "roster": roster,
            "events": events,
            "inference_ms": round((perf_counter() - started) * MS_PER_SECOND, 2),
        }

    def _finalize_legacy(self, stream: EdgeStream) -> list[dict[str, Any]]:
        result = self.pipe.flush_stream(
            stream.pipeline_state, summary_window_sec=SUMMARY_WINDOW_SEC
        )
        events: list[dict[str, Any]] = []
        for item in result["event_table"]:
            row = item["row"]
            if row["action"] == "unknown" or not item["caption"]:
                continue
            end_ms = min(stream.last_timestamp_ms, max(0, round(row["end_sec"] * MS_PER_SECOND)))
            start_ms = min(end_ms, max(0, round(row["start_sec"] * MS_PER_SECOND)))
            track_id = f"E{row['track_id']}"
            history = stream.pipeline_state.histories[row["track_id"]]
            ticks = [
                round(t * MS_PER_SECOND)
                for t in history.timestamps
                if row["start_sec"] <= t < row["end_sec"]
            ]
            events.append({
                "kind": "action_event",
                "track_id": track_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "caption": item["caption"],
                "payload": {
                    "track_id": track_id,
                    "action": row["action"],
                    "action_conf": row["action_conf"],
                    "role": row["object_interaction"],
                    "carry": row["carry_items"],
                    "zone": row["zone"],
                    "faithful": item["faithful"],
                    "recognition_ms": ticks,
                },
            })
        trailing = self._trailing_live_summary(stream)
        if trailing is not None:
            events.append(trailing)
        return events

    def finalize(self, session_id: str) -> list[dict[str, Any]]:
        if self.pipe is None or session_id not in self.streams:
            return []
        stream = self.streams[session_id]
        if stream.finalized or stream.last_timestamp_ms < 0:
            return []
        stream.finalized = True
        if stream.review_lane is None:
            return self._finalize_legacy(stream)
        events: list[dict[str, Any]] = []
        trailing = self._trailing_live_summary(stream)
        if trailing is not None:
            events.append(trailing)
        events.extend(stream.review_lane.finish(stream.pipeline_state, stream.last_timestamp_ms))
        return events
