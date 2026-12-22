"""Frame-push adapter for the upgraded Direction A live pipeline (`causal_edge_live`).

Upgrades in-place (Option 3B):
  - D-FINE-M (Apache-2.0, optional SAHI 2x2) + CausalByteTracker (0 AGPL)
  - CLIP ViT-L/14 (MIT) + ViTPose+ Small (Apache-2.0) + Scene Memory 4A/4D
  - R1 v3 Scene4D + R2 + R3 + R4 v2 + C2 (0% hallucination)
  - Winning C1-Person captioner (scratch A_gru/B_transformer or DistilGPT-2 v5)
  - 15-second causal rule-based `scene_summary` (replacing legacy C1-ActivityNet drift)

One shared `LivePerPersonPipeline` serves all active sessions; every session owns an
independent `LiveStreamState` so tracks, scene memory, and summaries never leak.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = REPO_ROOT / "vendor" / "causal_edge_live_caption"
ASSET_MANIFEST = REPO_ROOT / "MODEL_ASSETS.json"

# Explicit relative paths under VENDOR_ROOT (updated together with MODEL_ASSETS.json).
DEFAULT_C1_REL = "output/pt_c1_refined/A_gru_s42_lr0.5_f1_T2.pt"
R1_V3_REL = "output/pt_scene_memory_full/r1_v3_scene4d_dev_winner.pt"
R2_REL = "output/pt_n2/r2_late_gated_det.pt"
R3_REL = "output/pt_n2/r3_causal_temporal_det.pt"
R4_V2_REL = "output/pt_r4_v2/r4_v2_causal_trained.pt"
C2_REL = "output/pt_stage3/c2_event_captioner.pt"
REPORT_JSON_REL = "output/pt_n1_part_a/N1_PART_A_REPORT.json"


def _load_required_files() -> tuple[str, ...]:
    """Read required causal_edge_live paths relative to VENDOR_ROOT from MODEL_ASSETS.json."""
    if ASSET_MANIFEST.is_file():
        try:
            assets = json.loads(ASSET_MANIFEST.read_text(encoding="utf-8"))["assets"]["causal_edge_live"]
            prefix = "vendor/causal_edge_live_caption/"
            rels = [
                rel.removeprefix(prefix)
                for field_name, rel in assets.items()
                if field_name.endswith("_path")
            ]
            if rels:
                return tuple(rels)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return (R1_V3_REL, R2_REL, R3_REL, R4_V2_REL, C2_REL, DEFAULT_C1_REL, REPORT_JSON_REL)


REQUIRED_FILES: tuple[str, ...] = _load_required_files()


def assets_available() -> bool:
    return all((VENDOR_ROOT / name).is_file() for name in _load_required_files())


def _verify_asset_hashes() -> None:
    if not ASSET_MANIFEST.is_file():
        return
    assets = json.loads(ASSET_MANIFEST.read_text(encoding="utf-8"))["assets"]["causal_edge_live"]
    for field_name, rel_path in assets.items():
        if not field_name.endswith("_path"):
            continue
        expected = assets.get(field_name.replace("_path", "_sha256"))
        if not expected:
            continue
        full_path = REPO_ROOT / rel_path
        digest = hashlib.sha256()
        with full_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != str(expected).lower():
            raise ValueError(f"Causal-edge asset failed SHA-256: {rel_path}")


@dataclass
class EdgeStream:
    state: Any
    last_clip_ms: int = -1
    last_window_start_sec: float | None = None
    last_timestamp_ms: int = -1
    last_frame_index: int = -1
    emitted_person_captions: dict[int, str] = field(default_factory=dict)
    scene_caption: str = ""


class CausalEdgeLiveRuntime:
    def __init__(
        self,
        device: str,
        max_active_tracks: int = 4,
        *,
        use_sahi: bool = False,
        c1_ckpt: str | None = None,
        c1_beams: int | None = None,
        c1_no_repeat: int = 3,
        summary_window_sec: float = 15.0,
        pipeline: Any | None = None,
    ) -> None:
        self.device = device
        self.max_active_tracks = max(1, int(max_active_tracks))
        self.use_sahi = bool(use_sahi)
        self.c1_ckpt_override = c1_ckpt
        self.c1_beams = c1_beams
        self.c1_no_repeat = max(0, int(c1_no_repeat))
        self.summary_window_sec = max(5.0, float(summary_window_sec))
        self.pipe: Any = pipeline
        self.streams: dict[str, EdgeStream] = {}

    def _resolve_c1_path(self) -> Path:
        if self.c1_ckpt_override:
            p = Path(self.c1_ckpt_override)
            return p if p.is_absolute() else (VENDOR_ROOT / p)
        if ASSET_MANIFEST.is_file():
            try:
                assets = json.loads(ASSET_MANIFEST.read_text(encoding="utf-8"))["assets"]["causal_edge_live"]
                c1_rel = assets.get("c1_person_path")
                if c1_rel:
                    return REPO_ROOT / c1_rel
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return VENDOR_ROOT / DEFAULT_C1_REL

    def load(self) -> None:
        if self.pipe is not None:
            return
        if not assets_available():
            raise FileNotFoundError("Causal-edge live checkpoints or metadata are missing")
        _verify_asset_hashes()
        if str(VENDOR_ROOT) not in sys.path:
            sys.path.insert(0, str(VENDOR_ROOT))
        from online_lvc_pt.live_pipeline import LivePerPersonPipeline

        c1_path = self._resolve_c1_path()
        self.pipe = LivePerPersonPipeline(
            part_a_dir=VENDOR_ROOT / "output/pt_n1_part_a",
            n2_dir=VENDOR_ROOT / "output/pt_n2",
            n3_dir=VENDOR_ROOT / "output/pt_n3",
            stage3_dir=VENDOR_ROOT / "output/pt_stage3",
            device=self.device,
            max_active_tracks=self.max_active_tracks,
            use_sahi=self.use_sahi,
            r1_v2_ckpt=VENDOR_ROOT / R1_V3_REL,
            r4_ckpt=VENDOR_ROOT / R4_V2_REL,
            c1_person_ckpt=c1_path,
            c1_person_beams=self.c1_beams,
            c1_no_repeat_ngram=self.c1_no_repeat,
            use_scene_memory=True,
            verify_provenance=True,
        )

    def initialize_session(self, session_id: str) -> None:
        if self.pipe is None:
            raise RuntimeError("Causal-edge pipeline is not loaded")
        self.streams[session_id] = EdgeStream(state=self.pipe.create_stream_state())

    def release_session(self, session_id: str) -> None:
        self.streams.pop(session_id, None)

    def close(self) -> None:
        self.streams.clear()
        self.pipe = None

    def process_frame(self, session_id: str, frame: bytes, frame_index: int, timestamp_ms: int) -> dict[str, Any]:
        import cv2
        import numpy as np

        if self.pipe is None or session_id not in self.streams:
            raise RuntimeError("Causal-edge session is not ready")
        stream = self.streams[session_id]
        if frame_index <= stream.last_frame_index or timestamp_ms <= stream.last_timestamp_ms:
            raise ValueError("Frames must have increasing indices and timestamps")
        start = perf_counter()
        bgr = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid JPEG frame")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        now_sec = timestamp_ms / 1000.0
        due_rec = stream.last_clip_ms < 0 or (timestamp_ms - stream.last_clip_ms) >= 1000

        step_out = self.pipe.step_frame(stream.state, rgb, now_sec, run_recognition=due_rec)
        if due_rec:
            stream.last_clip_ms = timestamp_ms

        persons: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        for p in step_out.get("persons", []):
            tid = int(p["track_id"])
            box = tuple(float(v) for v in p["box"])
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            action = str(p.get("r1_action", "unknown"))
            action_conf = round(float(p.get("r1_conf", 0.0)), 3)
            role = str(p.get("r2_object", "unknown"))
            carry = list(p.get("r3_carry") or [])
            caption = str(p.get("person_caption") or p.get("caption") or "")
            clarity = str(p.get("person_clarity") or "unclear")
            persons.append({
                "track_id": f"E{tid}",
                "generation": 0,
                "bbox": box,
                "bbox_timestamp_ms": timestamp_ms,
                "action": action,
                "action_conf": action_conf,
                "role": role,
                "carry": carry,
                "caption": caption,
                "clarity": clarity,
            })
            if due_rec and p.get("person_caption"):
                p_cap = str(p["person_caption"])
                if p_cap != stream.emitted_person_captions.get(tid):
                    stream.emitted_person_captions[tid] = p_cap
                    hist = stream.state.histories.get(tid)
                    start_ms = int(hist.timestamps[0] * 1000) if (hist and hist.timestamps) else timestamp_ms
                    events.append({
                        "kind": "person_caption",
                        "track_id": f"E{tid}",
                        "start_ms": min(start_ms, timestamp_ms),
                        "end_ms": timestamp_ms,
                        "caption": p_cap,
                        "payload": {
                            "track_id": f"E{tid}",
                            "action": action,
                            "action_conf": action_conf,
                            "role": role,
                            "carry": carry,
                            "clarity": clarity,
                        },
                    })

        if stream.last_window_start_sec is None:
            stream.last_window_start_sec = now_sec
        if (now_sec - stream.last_window_start_sec) >= self.summary_window_sec - 1e-6:
            w_start = stream.last_window_start_sec
            stream.last_window_start_sec = now_sec
            summ = self.pipe.summarize_window(stream.state, start_sec=w_start, end_sec=now_sec)
            sc_obj = summ.get("scene_summary") or {}
            sc_text = str(sc_obj.get("text") or summ.get("summary") or "").strip()
            if sc_text and sc_text != stream.scene_caption:
                stream.scene_caption = sc_text
                events.append({
                    "kind": "scene_caption",
                    "start_ms": max(0, round(w_start * 1000)),
                    "end_ms": timestamp_ms,
                    "caption": sc_text,
                    "payload": {"source": "DirectionA-SceneSummary15s"},
                })

        stream.last_timestamp_ms = timestamp_ms
        stream.last_frame_index = frame_index
        return {
            "persons": persons,
            "events": events,
            "inference_ms": round((perf_counter() - start) * 1000, 2),
        }

    def finalize(self, session_id: str) -> list[dict[str, Any]]:
        if self.pipe is None or session_id not in self.streams:
            return []
        stream = self.streams[session_id]
        events: list[dict[str, Any]] = []
        for track_id, history in sorted(stream.state.histories.items()):
            for row in self.pipe._finalize_track_rows(history):
                caption, audit = self.pipe.c2_model.generate_caption(row, self.pipe.c2_tok, verify=True)
                end_ms = min(max(0, stream.last_timestamp_ms), max(0, round(row.end_sec * 1000)))
                start_ms = min(end_ms, max(0, round(row.start_sec * 1000)))
                events.append({
                    "kind": "action_event",
                    "track_id": f"E{track_id}",
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "caption": caption,
                    "payload": {
                        "track_id": f"E{track_id}",
                        "action": row.action,
                        "action_conf": row.action_conf,
                        "role": row.object_interaction,
                        "carry": row.carry_items,
                        "zone": row.zone,
                        "faithful": audit.get("faithful", False),
                    },
                })
        return events
