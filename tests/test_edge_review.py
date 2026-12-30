"""Tests for Causal Edge Live parallel review lane and roster/schema contracts."""

from __future__ import annotations

import base64
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import ValidationError

from app.core.config import CAUSAL_EDGE_REVIEW_WINDOW_CHOICES, Settings
from app.inference.causal_edge_live import CausalEdgeLiveRuntime
from app.inference.edge_review import (
    REVIEW_SOURCE,
    STAGE_REVIEWED,
    STATUS_FAILED,
    STATUS_REVIEWED,
    SUMMARY_WINDOW_MS,
    ReviewLane,
)
from app.inference.providers import CausalEdgeInferenceProvider
from app.schemas.contracts import SessionMode
from app.schemas.streaming import (
    MAX_ROSTER_ENTRIES,
    DetectedPerson,
    FrameMessage,
    ObservationMessage,
    RosterEntry,
)
from app.sessions.manager import InferenceSessionManager
from app.streaming.manager import StreamingManager

FAKE_JPEG_BYTES = b"\xff\xd8\xffedge-frame"
FAKE_JPEG_B64 = base64.b64encode(FAKE_JPEG_BYTES).decode()
EVENT_WAIT_TIMEOUT_SEC = 5.0
SHORT_DEADLINE_SEC = 0.05


@dataclass
class _FakeHistory:
    timestamps: list[float] = field(default_factory=list)


@dataclass
class _FakeState:
    session_tag: str = "s"
    frames: list[float] = field(default_factory=list)
    histories: dict[int, _FakeHistory] = field(default_factory=dict)


class _FakePipe:
    def __init__(self, *, include_roster: bool = True) -> None:
        self.include_roster = include_roster
        self.created_count = 0
        self.flush_calls: list[_FakeState] = []

    def create_stream_state(self) -> _FakeState:
        self.created_count += 1
        return _FakeState(session_tag=f"state-{self.created_count}")

    def step_frame(
        self, state: _FakeState, _rgb: Any, timestamp_sec: float, *, run_recognition: bool
    ) -> dict[str, Any]:
        state.frames.append(timestamp_sec)
        hist = state.histories.setdefault(3, _FakeHistory())
        if run_recognition:
            hist.timestamps.append(timestamp_sec)
        person: dict[str, Any] = {
            "track_id": 3,
            "box": [0.1, 0.1, 0.4, 0.8],
            "r1_action": "walking",
            "r1_conf": 0.9,
            "r2_object": None,
            "r3_carry": [],
            "person_caption": f"walking-{state.session_tag}",
            "person_clarity": "clear",
        }
        if self.include_roster:
            person["first_seen_sec"] = state.frames[0]
            person["reacquired"] = len(state.frames) > 1
        snapshot: dict[str, Any] = {"persons": [person]}
        if self.include_roster:
            snapshot["roster"] = [{
                "track_id": 3,
                "status": "visible",
                "first_seen_sec": state.frames[0],
                "last_seen_sec": timestamp_sec,
            }]
        return snapshot

    def scene_summary(self, _state: _FakeState, start_sec: float, end_sec: float) -> dict[str, Any]:
        return {
            "text": f"live {int(start_sec)}-{int(end_sec)}s",
            "people": [{"track_id": 3, "actions": ["walking"]}],
        }

    def flush_stream(self, state: _FakeState, *, summary_window_sec: float = 15.0) -> dict[str, Any]:
        self.flush_calls.append(state)
        end_sec = state.frames[-1] if state.frames else 0.0
        row = _make_action(3, 0.0, end_sec, "walking", "Legacy flushed walking.")
        return {"event_table": [{"row": row["row"], "caption": row["caption"], "faithful": True}]}


def _make_action(
    track_id: int,
    start_sec: float,
    end_sec: float,
    action: str,
    caption: str,
    *,
    live_action: str = "walking",
    changed: bool = True,
    ticks_sec: list[float] | None = None,
) -> dict[str, Any]:
    return {
        "row": {
            "track_id": track_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "action": action,
            "action_conf": 0.9,
            "object_interaction": "box",
            "carry_items": ["box"],
            "zone": "left",
        },
        "caption": caption,
        "faithful": True,
        "live_action": live_action,
        "changed": changed,
        "ticks_sec": ticks_sec if ticks_sec is not None else [start_sec],
    }


def _make_review_result(
    start_sec: float,
    end_sec: float,
    *,
    tag: str = "s",
    extra_actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    windows: list[dict[str, Any]] = []
    cursor = start_sec
    step = SUMMARY_WINDOW_MS / 1000.0
    while cursor < end_sec:
        sub_end = min(end_sec, cursor + step)
        windows.append({
            "start_sec": cursor,
            "end_sec": sub_end,
            "n_people": 1,
            "n_changed": 1,
            "n_unclear": 0,
            "summary": f"reviewed {tag} {int(cursor)}-{int(sub_end)}s",
        })
        cursor = sub_end
    base_action = _make_action(
        3,
        start_sec + 1.0,
        min(end_sec, start_sec + 5.0),
        "carrying",
        f"{tag} carries a box ({int(start_sec)}s).",
        ticks_sec=[start_sec + 1.0, start_sec + 2.0],
    )
    actions = [base_action, *(extra_actions or ())]
    return {"start_sec": start_sec, "end_sec": end_sec, "actions": actions, "windows": windows}


def _fake_snapshot(
    state: Any,
    start_sec: float,
    end_sec: float,
    lookahead_sec: float,
    *,
    context_sec: float = 60.0,
) -> dict[str, Any]:
    return {
        "tag": getattr(state, "session_tag", "s"),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "lookahead_sec": lookahead_sec,
        "context_sec": context_sec,
    }


def _barrier(executor: ThreadPoolExecutor) -> None:
    executor.submit(lambda: None).result(timeout=EVENT_WAIT_TIMEOUT_SEC)


def test_review_settings_validation() -> None:
    defaults = Settings(_env_file=None)
    assert defaults.causal_edge_review_window_seconds == 60
    assert defaults.causal_edge_review_lookahead_seconds == 10
    for choice in CAUSAL_EDGE_REVIEW_WINDOW_CHOICES:
        cfg = Settings(_env_file=None, CAUSAL_EDGE_REVIEW_WINDOW_SECONDS=choice)
        assert cfg.causal_edge_review_window_seconds == choice
    for bad_window in (-15, 10, 20, 135):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, CAUSAL_EDGE_REVIEW_WINDOW_SECONDS=bad_window)
    for bad_lookahead in (-1, 31):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, CAUSAL_EDGE_REVIEW_LOOKAHEAD_SECONDS=bad_lookahead)


def test_schema_defaults_and_roster_validation() -> None:
    person = DetectedPerson(
        track_id="E3", generation=0, bbox=(0.1, 0.2, 0.5, 0.8), bbox_timestamp_ms=1000
    )
    assert person.first_seen_ms is None and person.reacquired is False
    obs = ObservationMessage(
        stream_id="s1", frame_index=0, timestamp_ms=1000,
        persons=[person], number_of_persons_detected=1,
    )
    assert obs.roster == []
    valid_roster = [
        RosterEntry(track_id=f"E{idx}", status="occluded", first_seen_ms=0, last_seen_ms=1000)
        for idx in range(MAX_ROSTER_ENTRIES)
    ]
    obs_max = ObservationMessage(
        stream_id="s1", frame_index=0, timestamp_ms=1000,
        persons=[], number_of_persons_detected=0, roster=valid_roster,
    )
    assert len(obs_max.roster) == MAX_ROSTER_ENTRIES
    with pytest.raises(ValidationError):
        RosterEntry(track_id="E1", status="vanished", first_seen_ms=0, last_seen_ms=1000)
    with pytest.raises(ValidationError):
        RosterEntry(track_id="E1", status="left", first_seen_ms=2000, last_seen_ms=1000)
    with pytest.raises(ValidationError):
        ObservationMessage(
            stream_id="s1", frame_index=0, timestamp_ms=1000,
            persons=[], number_of_persons_detected=0, roster=valid_roster + [valid_roster[0]],
        )


def test_window_boundaries_lookahead_and_multi_window_jump() -> None:
    submitted: list[tuple[float, float, float]] = []

    def take_snap(
        state: Any, start_s: float, end_s: float, lookahead_s: float, context_sec: float = 60.0
    ) -> dict[str, Any]:
        submitted.append((start_s, end_s, lookahead_s))
        return _fake_snapshot(state, start_s, end_s, lookahead_s, context_sec=context_sec)

    with ThreadPoolExecutor(max_workers=1) as executor:
        lane = ReviewLane(
            object(), executor, window_sec=30, lookahead_sec=10,
            take_snapshot=take_snap,
            review_fn=lambda _p, snap: _make_review_result(snap["start_sec"], snap["end_sec"]),
        )
        lane.maybe_submit(_FakeState(), 39_999)
        assert submitted == []
        lane.maybe_submit(_FakeState(), 40_000)
        assert submitted == [(0.0, 30.0, 10.0)]
        lane.maybe_submit(_FakeState(), 105_000)
        assert submitted == [(0.0, 30.0, 10.0), (30.0, 60.0, 10.0), (60.0, 90.0, 10.0)]
        _barrier(executor)
        captions = [e for e in lane.drain() if e["kind"] == "scene_caption"]
        assert [(c["start_ms"], c["end_ms"]) for c in captions] == [
            (0, 15_000), (15_000, 30_000), (30_000, 45_000),
            (45_000, 60_000), (60_000, 75_000), (75_000, 90_000),
        ]


def test_conversion_clamping_unclear_filtering_and_event_ordering() -> None:
    extras = [
        _make_action(4, 2.0, 8.0, "unknown", "ignored unknown", live_action="unknown"),
        _make_action(5, 16.0, 40.0, "standing", "   ", live_action="standing"),
        _make_action(6, 18.0, 45.0, "sitting", "Person sits down.", ticks_sec=[18.0, 20.0]),
    ]
    with ThreadPoolExecutor(max_workers=1) as executor:
        lane = ReviewLane(
            object(), executor, window_sec=30, lookahead_sec=0,
            take_snapshot=_fake_snapshot,
            review_fn=lambda _p, snap: _make_review_result(
                snap["start_sec"], snap["end_sec"], extra_actions=extras
            ),
        )
        events = lane.finish(_FakeState(), 25_000)
        assert [e["kind"] for e in events] == [
            "action_event", "scene_caption", "action_event", "scene_caption",
        ]
        assert all(0 <= e["start_ms"] <= e["end_ms"] <= 25_000 for e in events)
        a1, w1, a2, w2 = events
        assert a1["track_id"] == "E3" and a1["payload"]["stage"] == STAGE_REVIEWED
        assert a1["payload"]["live_action"] == "walking" and a1["payload"]["changed"] is True
        assert a1["payload"]["recognition_ms"] == [1000, 2000]
        assert w1["payload"]["source"] == REVIEW_SOURCE and w1["payload"]["status"] == STATUS_REVIEWED
        assert w1["payload"]["n_unclear"] == 0 and w2["payload"]["n_unclear"] == 0
        assert a2["track_id"] == "E6" and a2["end_ms"] == 25_000 and w2["end_ms"] == 25_000


def test_n_unclear_emits_core_person_count_unchanged() -> None:
    unknown_rows = [
        _make_action(4, 1.0, 4.0, "unknown", "first unknown row", live_action="unknown"),
        _make_action(4, 6.0, 9.0, "unknown", "second unknown row", live_action="unknown"),
    ]
    with ThreadPoolExecutor(max_workers=1) as executor:
        lane = ReviewLane(
            object(), executor, window_sec=15, lookahead_sec=0,
            take_snapshot=_fake_snapshot,
            review_fn=lambda _p, snap: {
                "start_sec": snap["start_sec"],
                "end_sec": snap["end_sec"],
                "actions": unknown_rows,
                "windows": [{
                    "start_sec": snap["start_sec"],
                    "end_sec": snap["end_sec"],
                    "n_people": 1,
                    "n_changed": 0,
                    "n_unclear": 1,
                    "summary": "one unclear person",
                }],
            },
        )
        events = lane.finish(_FakeState(), 15_000)
        assert len(events) == 1
        assert events[0]["kind"] == "scene_caption"
        assert events[0]["payload"]["n_unclear"] == 1


def test_live_frame_returns_while_worker_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CausalEdgeLiveRuntime, "_decode_rgb_frame", staticmethod(lambda _b: "rgb"))
    worker_started = threading.Event()
    release_worker = threading.Event()

    def blocked_review(_pipe: Any, snap: dict[str, Any]) -> dict[str, Any]:
        worker_started.set()
        assert release_worker.wait(EVENT_WAIT_TIMEOUT_SEC)
        return _make_review_result(snap["start_sec"], snap["end_sec"])

    runtime = CausalEdgeLiveRuntime(
        "cpu", review_window_sec=15, review_lookahead_sec=5,
        take_review_snapshot=_fake_snapshot, review_window=blocked_review,
    )
    runtime.pipe = _FakePipe()
    try:
        runtime.initialize_session("live-1", review=True)
        res1 = runtime.process_frame("live-1", FAKE_JPEG_BYTES, 0, 20_000)
        assert worker_started.wait(EVENT_WAIT_TIMEOUT_SEC)
        assert not any(e["payload"].get("source") == REVIEW_SOURCE for e in res1["events"])
        res2 = runtime.process_frame("live-1", FAKE_JPEG_BYTES, 1, 21_000)
        assert res2["persons"][0]["first_seen_ms"] == 20_000
        assert res2["persons"][0]["reacquired"] is True
        assert res2["roster"][0]["track_id"] == "E3"
        release_worker.set()
        assert runtime._review_executor is not None
        _barrier(runtime._review_executor)
        res3 = runtime.process_frame("live-1", FAKE_JPEG_BYTES, 2, 22_000)
        reviewed = [e for e in res3["events"] if e["payload"].get("source") == REVIEW_SOURCE]
        assert len(reviewed) == 1 and (reviewed[0]["start_ms"], reviewed[0]["end_ms"]) == (0, 15_000)
    finally:
        release_worker.set()
        runtime.close()


def test_failure_redoes_at_finalize_and_succeeds(caplog: pytest.LogCaptureFixture) -> None:
    attempts: dict[float, int] = {}

    def flaky_review(_pipe: Any, snap: dict[str, Any]) -> dict[str, Any]:
        start_s = snap["start_sec"]
        attempts[start_s] = attempts.get(start_s, 0) + 1
        if start_s == 0.0 and attempts[start_s] == 1:
            raise RuntimeError("transient R4 error")
        return _make_review_result(start_s, snap["end_sec"])

    with ThreadPoolExecutor(max_workers=1) as executor:
        lane = ReviewLane(
            object(), executor, window_sec=15, lookahead_sec=5,
            take_snapshot=_fake_snapshot, review_fn=flaky_review,
        )
        lane.maybe_submit(_FakeState(), 20_000)
        _barrier(executor)
        assert lane.drain() == []
        assert "transient R4 error" in caplog.text
        captions = [e for e in lane.finish(_FakeState(), 25_000) if e["kind"] == "scene_caption"]
        assert [(c["start_ms"], c["end_ms"], c["payload"]["status"]) for c in captions] == [
            (0, 15_000, STATUS_REVIEWED),
            (15_000, 25_000, STATUS_REVIEWED),
        ]
        assert attempts[0.0] == 2


def test_second_failure_emits_failed_window_events_and_no_actions() -> None:
    def always_fail(_pipe: Any, snap: dict[str, Any]) -> dict[str, Any]:
        if snap["start_sec"] == 0.0:
            raise RuntimeError("persistent error")
        return _make_review_result(snap["start_sec"], snap["end_sec"])

    with ThreadPoolExecutor(max_workers=1) as executor:
        lane = ReviewLane(
            object(), executor, window_sec=30, lookahead_sec=5,
            take_snapshot=_fake_snapshot, review_fn=always_fail,
        )
        lane.maybe_submit(_FakeState(), 35_000)
        _barrier(executor)
        assert lane.drain() == []
        final_events = lane.finish(_FakeState(), 40_000)
        failed = [
            e for e in final_events
            if e["kind"] == "scene_caption" and e["payload"]["status"] == STATUS_FAILED
        ]
        assert [(f["start_ms"], f["end_ms"], f["caption"]) for f in failed] == [
            (0, 15_000, None),
            (15_000, 30_000, None),
        ]
        actions = [e for e in final_events if e["kind"] == "action_event"]
        assert all(a["start_ms"] >= 30_000 for a in actions)


def test_no_duplicate_actions_across_drain_and_finish() -> None:
    shared = _make_action(3, 14.0, 16.0, "walking", "Person crosses boundary.", changed=False)
    with ThreadPoolExecutor(max_workers=1) as executor:
        lane = ReviewLane(
            object(), executor, window_sec=15, lookahead_sec=5,
            take_snapshot=_fake_snapshot,
            review_fn=lambda _p, snap: _make_review_result(
                snap["start_sec"], snap["end_sec"], extra_actions=[shared]
            ),
        )
        lane.maybe_submit(_FakeState(), 20_000)
        _barrier(executor)
        all_events = lane.drain() + lane.finish(_FakeState(), 25_000)
        boundary = [
            e for e in all_events
            if e["kind"] == "action_event" and e["start_ms"] == 14_000 and e["end_ms"] == 16_000
        ]
        assert len(boundary) == 1


def test_finish_deadline_emits_failed_events_for_unreached_windows() -> None:
    started = threading.Event()
    unblock = threading.Event()

    def slow_review(_pipe: Any, snap: dict[str, Any]) -> dict[str, Any]:
        started.set()
        unblock.wait(EVENT_WAIT_TIMEOUT_SEC)
        return _make_review_result(snap["start_sec"], snap["end_sec"])

    with ThreadPoolExecutor(max_workers=1) as executor:
        lane = ReviewLane(
            object(), executor, window_sec=30, lookahead_sec=0,
            take_snapshot=_fake_snapshot, review_fn=slow_review,
        )
        try:
            lane.maybe_submit(_FakeState(), 30_000)
            assert started.wait(EVENT_WAIT_TIMEOUT_SEC)
            events = lane.finish(_FakeState(), 50_000, deadline_seconds=SHORT_DEADLINE_SEC)
            assert all(
                e["kind"] == "scene_caption"
                and e["caption"] is None
                and e["payload"]["status"] == STATUS_FAILED
                for e in events
            )
            assert [(e["start_ms"], e["end_ms"]) for e in events] == [
                (0, 15_000), (15_000, 30_000), (30_000, 45_000), (45_000, 50_000),
            ]
        finally:
            unblock.set()


def test_finalize_emits_live_caption_before_review(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CausalEdgeLiveRuntime, "_decode_rgb_frame", staticmethod(lambda _b: "rgb"))
    review_calls: list[tuple[float, float, float]] = []

    def review(_pipe: Any, snap: dict[str, Any]) -> dict[str, Any]:
        review_calls.append((snap["start_sec"], snap["end_sec"], snap["lookahead_sec"]))
        return _make_review_result(snap["start_sec"], snap["end_sec"])

    pipe = _FakePipe()
    runtime = CausalEdgeLiveRuntime(
        "cpu", review_window_sec=30, review_lookahead_sec=10,
        take_review_snapshot=_fake_snapshot, review_window=review,
    )
    runtime.pipe = pipe
    try:
        runtime.initialize_session("s-on", review=True)
        runtime.process_frame("s-on", FAKE_JPEG_BYTES, 0, 20_000)
        events = runtime.finalize("s-on")
        assert pipe.flush_calls == []
        assert review_calls == [(0.0, 20.0, 0.0)]
        assert events[0]["kind"] == "scene_caption"
        assert events[0]["payload"]["source"] == "scene_summary_v2"
        assert (events[0]["start_ms"], events[0]["end_ms"]) == (15_000, 20_000)
        assert events[1]["kind"] == "action_event"
        assert events[1]["payload"]["stage"] == STAGE_REVIEWED
    finally:
        runtime.close()


def test_review_off_and_window_zero_keep_legacy_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CausalEdgeLiveRuntime, "_decode_rgb_frame", staticmethod(lambda _b: "rgb"))
    for window_sec, review_flag in ((60, False), (0, True)):
        pipe = _FakePipe(include_roster=False)
        runtime = CausalEdgeLiveRuntime("cpu", review_window_sec=window_sec)
        runtime.pipe = pipe
        try:
            runtime.initialize_session("s-off", review=review_flag)
            frame_res = runtime.process_frame("s-off", FAKE_JPEG_BYTES, 0, 10_000)
            assert frame_res["roster"] == []
            assert frame_res["persons"][0]["first_seen_ms"] is None
            assert frame_res["persons"][0]["reacquired"] is False
            final_events = runtime.finalize("s-off")
            assert len(pipe.flush_calls) == 1
            assert final_events[0]["kind"] == "action_event"
            assert "stage" not in final_events[0]["payload"]
            assert final_events[1]["payload"]["source"] == "scene_summary_v2"
        finally:
            runtime.close()


def test_release_during_running_job_cancels_queued_and_drops_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(CausalEdgeLiveRuntime, "_decode_rgb_frame", staticmethod(lambda _b: "rgb"))
    first_started = threading.Event()
    unblock_first = threading.Event()
    executed: list[float] = []

    def review(_pipe: Any, snap: dict[str, Any]) -> dict[str, Any]:
        executed.append(snap["start_sec"])
        if snap["start_sec"] == 0.0:
            first_started.set()
            unblock_first.wait(EVENT_WAIT_TIMEOUT_SEC)
        return _make_review_result(snap["start_sec"], snap["end_sec"])

    runtime = CausalEdgeLiveRuntime(
        "cpu", review_window_sec=15, review_lookahead_sec=0,
        take_review_snapshot=_fake_snapshot, review_window=review,
    )
    runtime.pipe = _FakePipe()
    try:
        runtime.initialize_session("s-cancel", review=True)
        lane = runtime.streams["s-cancel"].review_lane
        assert lane is not None
        runtime.process_frame("s-cancel", FAKE_JPEG_BYTES, 0, 45_000)
        assert first_started.wait(EVENT_WAIT_TIMEOUT_SEC)
        runtime.release_session("s-cancel")
        unblock_first.set()
        assert runtime._review_executor is not None
        _barrier(runtime._review_executor)
        assert executed == [0.0]
        assert lane.drain() == []
        assert lane.finish(_FakeState(), 45_000) == []
    finally:
        unblock_first.set()
        runtime.close()


def test_two_sessions_do_not_mix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CausalEdgeLiveRuntime, "_decode_rgb_frame", staticmethod(lambda _b: "rgb"))
    runtime = CausalEdgeLiveRuntime(
        "cpu", review_window_sec=15, review_lookahead_sec=0,
        take_review_snapshot=_fake_snapshot,
        review_window=lambda _p, snap: _make_review_result(
            snap["start_sec"], snap["end_sec"], tag=snap["tag"]
        ),
    )
    runtime.pipe = _FakePipe()
    try:
        runtime.initialize_session("sess-a", review=True)
        runtime.initialize_session("sess-b", review=True)
        runtime.process_frame("sess-a", FAKE_JPEG_BYTES, 0, 15_000)
        runtime.process_frame("sess-b", FAKE_JPEG_BYTES, 0, 15_000)
        assert runtime._review_executor is not None
        _barrier(runtime._review_executor)
        ev_a = runtime.process_frame("sess-a", FAKE_JPEG_BYTES, 1, 20_000)["events"]
        ev_b = runtime.process_frame("sess-b", FAKE_JPEG_BYTES, 1, 20_000)["events"]
        ev_a.extend(runtime.finalize("sess-a"))
        ev_b.extend(runtime.finalize("sess-b"))
        rev_a = [e["caption"] for e in ev_a if e["payload"].get("source") == REVIEW_SOURCE]
        rev_b = [e["caption"] for e in ev_b if e["payload"].get("source") == REVIEW_SOURCE]
        assert rev_a and all("state-1" in text for text in rev_a)
        assert rev_b and all("state-2" in text for text in rev_b)
    finally:
        runtime.close()


def test_lazy_import_of_vendor_review_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pkg = types.ModuleType("online_lvc_pt")
    fake_mod = types.ModuleType("online_lvc_pt.review_lane")
    calls: list[tuple[float, float]] = []

    def review_window(_pipe: Any, snap: dict[str, Any]) -> dict[str, Any]:
        calls.append((snap["start_sec"], snap["end_sec"]))
        return _make_review_result(snap["start_sec"], snap["end_sec"])

    fake_mod.take_review_snapshot = _fake_snapshot
    fake_mod.review_window = review_window
    monkeypatch.setitem(sys.modules, "online_lvc_pt", fake_pkg)
    monkeypatch.setitem(sys.modules, "online_lvc_pt.review_lane", fake_mod)
    monkeypatch.setattr(CausalEdgeLiveRuntime, "_decode_rgb_frame", staticmethod(lambda _b: "rgb"))

    runtime = CausalEdgeLiveRuntime("cpu", review_window_sec=15, review_lookahead_sec=0)
    runtime.pipe = _FakePipe()
    try:
        runtime.initialize_session("lazy-1", review=True)
        frame_res = runtime.process_frame("lazy-1", FAKE_JPEG_BYTES, 0, 15_000)
        all_events = frame_res["events"] + runtime.finalize("lazy-1")
        assert calls == [(0.0, 15.0)]
        assert len([e for e in all_events if e["payload"].get("source") == REVIEW_SOURCE]) == 1
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_session_and_streaming_manager_edge_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.streaming.manager as stream_module

    monkeypatch.setattr(stream_module, "validate_image_bytes", lambda *_args: None)
    monkeypatch.setattr(CausalEdgeLiveRuntime, "_decode_rgb_frame", staticmethod(lambda _b: "rgb"))
    settings = Settings(_env_file=None)
    provider = CausalEdgeInferenceProvider(settings)
    runtime = CausalEdgeLiveRuntime(
        "cpu", review_window_sec=15, review_lookahead_sec=0,
        take_review_snapshot=_fake_snapshot,
        review_window=lambda _p, snap: _make_review_result(snap["start_sec"], snap["end_sec"]),
    )
    runtime.pipe = _FakePipe()
    provider.runtime = runtime
    provider.ready = True
    session_mgr = InferenceSessionManager(provider, settings)
    stream_mgr = StreamingManager(settings, provider)
    try:
        await session_mgr.create("live-edge", SessionMode.LIVE, None, exclusive=False)
        assert runtime.streams["live-edge"].review_lane is not None
        observed: list[ObservationMessage] = []
        await stream_mgr.process_frame(
            FrameMessage(
                stream_id="live-edge", frame_index=0, timestamp_ms=10_000, image_b64=FAKE_JPEG_B64
            ),
            on_observation=lambda obs: _async_append(observed, obs),
        )
        assert observed[0].roster[0].track_id == "E3"
        assert observed[0].persons[0].first_seen_ms == 10_000
        await session_mgr.delete("live-edge")
        await session_mgr.create("video-job", SessionMode.LIVE, None, exclusive=True)
        assert runtime.streams["video-job"].review_lane is None
        await session_mgr.delete("video-job")
    finally:
        runtime.close()


def test_edge_event_accepts_none_caption_and_separates_event_ids() -> None:
    live_item = {
        "kind": "scene_caption",
        "start_ms": 0,
        "end_ms": 15_000,
        "caption": "Same text",
        "payload": {"source": "scene_summary_v2", "people": []},
    }
    reviewed_item = {
        "kind": "scene_caption",
        "start_ms": 0,
        "end_ms": 15_000,
        "caption": "Same text",
        "payload": {
            "source": REVIEW_SOURCE, "status": STATUS_REVIEWED,
            "n_people": 1, "n_changed": 0, "n_unclear": 0,
        },
    }
    failed_item = {
        "kind": "scene_caption",
        "start_ms": 0,
        "end_ms": 15_000,
        "caption": None,
        "payload": {
            "source": REVIEW_SOURCE, "status": STATUS_FAILED,
            "n_people": 0, "n_changed": 0, "n_unclear": 0,
        },
    }
    live_ev = StreamingManager._edge_event("s1", 0, 15_000, live_item)
    rev_ev = StreamingManager._edge_event("s1", 0, 15_000, reviewed_item)
    fail_ev = StreamingManager._edge_event("s1", 0, 15_000, failed_item)
    assert fail_ev.caption is None
    assert len({live_ev.event_id, rev_ev.event_id, fail_ev.event_id}) == 3


async def _async_append(items: list[ObservationMessage], value: ObservationMessage) -> None:
    items.append(value)
