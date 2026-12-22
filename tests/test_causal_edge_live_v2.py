"""Unit tests for upgraded Direction A `CausalEdgeLiveRuntime` adapter (CPU, zero weight download)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.inference.causal_edge_live import CausalEdgeLiveRuntime


@dataclass
class _FakeHistory:
    timestamps: list[float] = field(default_factory=list)


@dataclass
class _FakeState:
    histories: dict[int, _FakeHistory] = field(default_factory=dict)


class _FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[int, float, bool]] = []
        self.c2_tok = object()
        self.c2_model = SimpleNamespace(
            generate_caption=lambda row, tok, verify=True: (f"Verified: {row.action}", {"faithful": True})
        )

    def create_stream_state(self) -> _FakeState:
        return _FakeState()

    def step_frame(self, state: _FakeState, rgb: np.ndarray, ts_sec: float, run_recognition: bool = True):
        self.calls.append((id(state), ts_sec, run_recognition))
        if run_recognition:
            h = state.histories.setdefault(1, _FakeHistory())
            h.timestamps.append(ts_sec)
        return {
            "persons": [
                {
                    "track_id": 1,
                    "box": [0.1, 0.2, 0.4, 0.9],
                    "r1_action": "person_sits_down",
                    "r1_conf": 0.88,
                    "r2_object": "none",
                    "r3_carry": [],
                    "person_caption": f"A person sits at t={int(ts_sec // 5)}.",
                    "person_clarity": "high",
                }
            ]
        }

    def summarize_window(self, state: _FakeState, start_sec: float, end_sec: float):
        return {"scene_summary": {"text": f"Scene summary {int(start_sec)}-{int(end_sec)}s."}}

    def _finalize_track_rows(self, history: _FakeHistory):
        return [
            SimpleNamespace(
                action="person_sits_down",
                action_conf=0.88,
                object_interaction="none",
                carry_items=[],
                zone="center",
                start_sec=0.0,
                end_sec=15.0,
            )
        ]


def _jpeg_bytes() -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_multi_session_isolation_scene_summary_and_finalize() -> None:
    pipe = _FakePipeline()
    rt = CausalEdgeLiveRuntime("cpu", summary_window_sec=15.0, pipeline=pipe)
    rt.initialize_session("s1")
    rt.initialize_session("s2")
    frame = _jpeg_bytes()

    r0 = rt.process_frame("s1", frame, 0, 0)
    assert len(r0["persons"]) == 1
    assert r0["persons"][0]["track_id"] == "E1"
    assert r0["persons"][0]["action"] == "person_sits_down"
    assert any(e["kind"] == "person_caption" for e in r0["events"])
    assert not any(e["kind"] == "scene_caption" for e in r0["events"])

    # Out-of-order rejected
    with pytest.raises(ValueError, match="increasing"):
        rt.process_frame("s1", frame, 0, 100)

    # Separate session does not share state
    r_s2 = rt.process_frame("s2", frame, 0, 0)
    assert any(e["kind"] == "person_caption" for e in r_s2["events"])
    assert rt.streams["s1"].state is not rt.streams["s2"].state

    # 15s boundary emits scene_caption from summarize_window
    r15 = rt.process_frame("s1", frame, 1, 15_000)
    scene_events = [e for e in r15["events"] if e["kind"] == "scene_caption"]
    assert len(scene_events) == 1
    assert scene_events[0]["payload"]["source"] == "DirectionA-SceneSummary15s"

    # Finalize emits action_event with faithful=True
    fin = rt.finalize("s1")
    assert len(fin) == 1
    assert fin[0]["kind"] == "action_event"
    assert fin[0]["payload"]["faithful"] is True
    assert fin[0]["payload"]["action"] == "person_sits_down"
    rt.release_session("s1")
    assert "s1" not in rt.streams and "s2" in rt.streams
