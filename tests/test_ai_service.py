import asyncio
import base64
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.errors import ServiceError
from app.inference.personstream.person_stream_views import inspect_window
from app.inference.providers import (
    RealInferenceProvider,
    Scratch110kInferenceProvider,
    build_provider,
)
from app.main import app, manager, streaming_manager
from app.schemas.streaming import DetectedPerson, FrameMessage, ObservationMessage, StreamConfig
from app.streaming.manager import StreamingManager


def test_catalog_exposes_stable_models_and_capture_profiles():
    with TestClient(app) as ac:
        response = ac.get("/v1/models")
        assert response.status_code == 200
        models = {item["model_id"]: item for item in response.json()["items"]}
        assert set(models) == {"full075", "scratch110k", "causal_edge_live"}
        assert models["scratch110k"]["sample_frames"] == 16
        assert models["scratch110k"]["frame_interval_ms"] == 250
        assert models["causal_edge_live"]["frame_interval_ms"] == 250
        assert {"bbox", "person_caption", "scene_caption", "action_event"} == set(models["causal_edge_live"]["output_types"])
        assert models["full075"]["training_evaluation"] == []
        assert models["scratch110k"]["training_evaluation"] == []
        unknown = ac.post("/internal/v1/sessions", json={
            "session_id": "unknown-model", "mode": "LIVE", "model_id": "wrong",
        })
        assert unknown.status_code == 422
        for removed_id in (
            "pbl6:online_lvc_v2_purescratch", "pbl6:online_lvc_chapter_scratch",
            "pbl6:online_lvc_scratch", "pbl6:temporal_attn_scratch",
            "pbl6:s2vt_scratch",
        ):
            removed = ac.post("/internal/v1/sessions", json={
                "session_id": f"removed-{removed_id}", "mode": "LIVE", "model_id": removed_id,
            })
            assert removed.status_code == 422
            assert removed.json()["error"]["code"] == "UNKNOWN_MODEL"


@pytest.mark.asyncio
async def test_expired_session_is_released_and_removed_from_active_list():
    from app.schemas.contracts import SessionMode, SessionStatus
    from app.sessions.manager import InferenceSessionState

    state = InferenceSessionState(session_id="expired-demo", mode=SessionMode.DEMO,
                                  status=SessionStatus.ACTIVE, scenario_id="cup_interaction")
    state.last_accessed_at = datetime.now(UTC) - timedelta(hours=1)
    manager._sessions[state.session_id] = state
    try:
        assert state.session_id in manager.session_ids
        assert await manager.cleanup_expired() == 1
        assert state.session_id not in manager.session_ids
    finally:
        manager._sessions.pop(state.session_id, None)


def test_catalog_reports_missing_checkpoints_without_loading_torch(tmp_path, monkeypatch):
    from app.inference import catalog, causal_edge_live

    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    monkeypatch.setattr(causal_edge_live, "VENDOR_ROOT", tmp_path)
    settings = Settings(_env_file=None).model_copy(update={
        "model_checkpoint_path": None,
        "scratch110k_checkpoint_path": None,
        "scratch110k_vocab_path": None,
    })
    assert all(not spec.available for spec in catalog.model_catalog(settings).values())


def test_scratch110k_provider_and_temporal_sampling():
    settings = Settings(_env_file=None, inference_provider="scratch110k")
    provider = build_provider(settings)
    assert isinstance(provider, Scratch110kInferenceProvider)
    assert provider.model_info().model_version == "scratch110k:auto"

    four_fps = [(timestamp, b"frame") for timestamp in range(0, 4_001, 250)]
    selected = StreamingManager._select_temporal_samples(four_fps, 4_000, 16, 4_000)
    assert selected is not None
    assert len(selected) == 16
    assert selected[0][0] == 0
    assert selected[-1][0] == 4_000
    assert len({item[0] for item in selected}) == 16

    two_fps = [(timestamp, b"frame") for timestamp in range(0, 4_001, 500)]
    assert StreamingManager._select_temporal_samples(two_fps, 4_000, 16, 4_000) is None


def test_scratch110k_requires_explicit_model_files():
    provider = Scratch110kInferenceProvider(
        Settings(_env_file=None, inference_provider="scratch110k")
    )
    with pytest.raises(RuntimeError, match="SCRATCH110K_CHECKPOINT_PATH"):
        provider.load()


def test_personstream_geometry_rejects_small_and_nested_targets():
    target = (0.1, 0.1, 0.4, 0.8)
    crop = (0.0, 0.0, 0.5, 0.9)
    assert inspect_window([target] * 4, crop, [[] for _ in range(4)])["allowed"]
    small = (0.1, 0.1, 0.4, 0.18)
    assert inspect_window([small] * 4, crop, [[] for _ in range(4)])["reason"] == "target_too_small"
    nested = (0.15, 0.15, 0.3, 0.7)
    assert inspect_window([target] * 4, crop, [[nested] for _ in range(4)])["reason"] == "nested_person_ownership_unresolved"


def test_person_observation_contract_rejects_invalid_boxes_and_counts():
    person = DetectedPerson(track_id="P0", generation=0, bbox=(0.1, 0.2, 0.8, 0.9), bbox_timestamp_ms=500)
    observation = ObservationMessage(stream_id="s", frame_index=1, timestamp_ms=500, persons=[person], number_of_persons_detected=1)
    assert observation.persons[0].bbox == (0.1, 0.2, 0.8, 0.9)
    with pytest.raises(ValueError):
        DetectedPerson(track_id="P0", generation=0, bbox=(0.8, 0.2, 0.1, 0.9), bbox_timestamp_ms=500)
    with pytest.raises(ValueError):
        ObservationMessage(stream_id="s", frame_index=1, timestamp_ms=500, persons=[person], number_of_persons_detected=0)


@pytest.mark.asyncio
async def test_person_observation_is_published_before_caption(monkeypatch):
    import app.streaming.manager as stream_module

    monkeypatch.setattr(stream_module, "validate_image_bytes", lambda *_args: None)
    settings = Settings(_env_file=None, inference_provider="real")
    provider = RealInferenceProvider(settings)
    detector_calls = []

    class FakeDetector:
        def detect(self, stream_id, _frame, timestamp_ms):
            detector_calls.append(stream_id)
            return [DetectedPerson(track_id="P0", generation=0, bbox=(0.1, 0.1, 0.9, 0.9), bbox_timestamp_ms=timestamp_ms)]

    service = StreamingManager(settings, provider)
    service.person_detector = FakeDetector()
    observed = []

    async def publish(value):
        observed.append(value)

    response = await service.process_frame(
        FrameMessage(stream_id="s", frame_index=0, timestamp_ms=0, image_b64=base64.b64encode(b"fake").decode()),
        on_observation=publish,
    )
    assert detector_calls == ["s"]
    assert len(observed) == 1 and observed[0].number_of_persons_detected == 1
    assert response.type == "no_event"


@pytest.mark.asyncio
async def test_person_captions_rotate_between_observed_tracks(monkeypatch):
    import app.streaming.manager as stream_module

    monkeypatch.setattr(stream_module, "validate_image_bytes", lambda *_args: None)
    settings = Settings(_env_file=None)
    provider = RealInferenceProvider(settings)
    chosen_boxes = []

    async def caption_person(_frames, _times, boxes, peers):
        chosen_boxes.append((boxes, peers))
        return "A person is walking.", 25.0

    provider.caption_person = caption_person

    class FakeDetector:
        def detect(self, _stream_id, _frame, timestamp_ms):
            return [
                DetectedPerson(track_id="P0", generation=0, bbox=(0.1, 0.1, 0.4, 0.8), bbox_timestamp_ms=timestamp_ms),
                DetectedPerson(track_id="P1", generation=0, bbox=(0.6, 0.1, 0.9, 0.8), bbox_timestamp_ms=timestamp_ms),
            ]

    service = StreamingManager(settings, provider)
    service.person_detector = FakeDetector()
    captions = []
    for index, timestamp in enumerate(range(0, 5_000, 500)):
        response = await service.process_frame(FrameMessage(
            stream_id="two-persons", frame_index=index, timestamp_ms=timestamp,
            image_b64=base64.b64encode(b"fake").decode(),
        ))
        if response.type == "observation" and response.caption is not None:
            captions.append(response.caption)
    assert [(item.subject_track_id, item.subject_generation) for item in captions] == [("P0", 0), ("P1", 0)]
    assert chosen_boxes[0][0][0] == (0.1, 0.1, 0.4, 0.8)
    assert chosen_boxes[0][1][0] == [(0.6, 0.1, 0.9, 0.8)]
    assert chosen_boxes[1][0][0] == (0.6, 0.1, 0.9, 0.8)


@pytest.mark.asyncio
async def test_scratch110k_falls_back_to_scene_when_person_track_is_missing(monkeypatch):
    import app.streaming.manager as stream_module

    monkeypatch.setattr(stream_module, "validate_image_bytes", lambda *_args: None)
    settings = Settings(_env_file=None)
    provider = Scratch110kInferenceProvider(settings)
    calls = []

    async def caption(frames, timestamps_ms):
        calls.append((len(frames), timestamps_ms))
        return "A person enters the room.", 12.0

    provider.caption = caption

    class MissingTracker:
        def detect(self, _stream_id, _frame, _timestamp_ms):
            return []

    service = StreamingManager(settings, provider)
    service.person_detector = MissingTracker()
    responses = []
    for index, timestamp in enumerate(range(0, 4_251, 250)):
        responses.append(await service.process_frame(FrameMessage(
            stream_id="missing-person", frame_index=index, timestamp_ms=timestamp,
            image_b64=base64.b64encode(b"frame").decode(),
        )))

    captions = [response.caption for response in responses
                if response.type == "observation" and response.caption is not None]
    assert len(captions) == 1
    assert captions[0].caption == "A person enters the room."
    assert captions[0].subject_track_id is None
    assert calls[0][0] == 16


@pytest.fixture(autouse=True)
async def clear_sessions():
    manager._sessions.clear()
    manager._completed.clear()
    streaming_manager._states.clear()
    streaming_manager.config = StreamConfig()
    yield
    manager._sessions.clear()
    manager._completed.clear()
    streaming_manager._states.clear()


async def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


async def create_demo(ac: AsyncClient, session_id: str, scenario_id: str = "cup_interaction"):
    return await ac.post(
        "/internal/v1/sessions",
        json={"session_id": session_id, "mode": "DEMO", "scenario_id": scenario_id},
    )


@pytest.mark.asyncio
async def test_mock_demo_sequence_is_deterministic():
    async with await client() as ac:
        assert (await create_demo(ac, "s1")).status_code == 200
        decisions = []
        for _ in range(4):
            response = await ac.post("/internal/v1/sessions/s1/advance")
            assert response.status_code == 200
            decisions.append(response.json()["decision"])
        assert decisions == ["WAIT", "WAIT", "SPEAK", "UPDATE"]
        assert (await ac.post("/internal/v1/sessions/s1/advance")).status_code == 409


@pytest.mark.asyncio
async def test_sessions_keep_independent_cursors():
    async with await client() as ac:
        await create_demo(ac, "s1")
        await create_demo(ac, "s2")
        await ac.post("/internal/v1/sessions/s1/advance")
        second = await ac.post("/internal/v1/sessions/s2/advance")
        assert second.json()["frame_index"] == 0


@pytest.mark.asyncio
async def test_pause_resume_and_delete():
    async with await client() as ac:
        await create_demo(ac, "s1")
        assert (await ac.post("/internal/v1/sessions/s1/pause")).status_code == 200
        assert (await ac.post("/internal/v1/sessions/s1/advance")).status_code == 409
        assert (await ac.post("/internal/v1/sessions/s1/resume")).status_code == 200
        assert (await ac.post("/internal/v1/sessions/s1/advance")).status_code == 200
        assert (await ac.delete("/internal/v1/sessions/s1")).status_code == 200
        assert (await ac.delete("/internal/v1/sessions/s1")).status_code == 200
        assert (await ac.post("/internal/v1/sessions/s1/advance")).status_code == 404


@pytest.mark.asyncio
async def test_mock_provider_accepts_live_session():
    async with await client() as ac:
        response = await ac.post("/internal/v1/sessions", json={"session_id": "live1", "mode": "LIVE"})
        assert response.status_code == 200
        missing = await ac.post("/internal/v1/sessions/missing/advance")
        assert missing.status_code == 404


@pytest.mark.asyncio
async def test_concurrent_advances_do_not_corrupt_state():
    async with await client() as ac:
        await create_demo(ac, "s1")
        responses = await asyncio.gather(
            ac.post("/internal/v1/sessions/s1/advance"),
            ac.post("/internal/v1/sessions/s1/advance"),
        )
        frames = sorted(response.json()["frame_index"] for response in responses)
        assert frames == [0, 1]


def test_streaming_contract_is_causal_and_resettable():
    jpeg = base64.b64encode(b"\xff\xd8\xffmock-frame").decode()
    with TestClient(app) as ac:
        created = ac.post(
            "/internal/v1/sessions",
            json={"session_id": "stream-1", "mode": "LIVE"},
        )
        assert created.status_code == 200

        with ac.websocket_connect("/v1/streams/stream-1") as websocket:
            websocket.send_json(
                {
                    "type": "frame",
                    "stream_id": "stream-1",
                    "frame_index": 0,
                    "timestamp_ms": 1_000,
                    "image_b64": jpeg,
                }
            )
            assert websocket.receive_json()["type"] == "no_event"

            websocket.send_json(
                {
                    "type": "frame",
                    "stream_id": "stream-1",
                    "frame_index": 1,
                    "timestamp_ms": 2_300,
                    "image_b64": jpeg,
                }
            )
            first = websocket.receive_json()
            assert first["type"] == "caption"
            assert first["end_ms"] <= 2_300
            assert first["caption"] == "A person is picking up a ball."

            websocket.send_json({
                "type": "frame", "stream_id": "stream-1", "frame_index": 1,
                "timestamp_ms": 2_300, "image_b64": jpeg,
            })
            assert websocket.receive_json() == first

            websocket.send_json(
                {
                    "type": "frame",
                    "stream_id": "stream-1",
                    "frame_index": 2,
                    "timestamp_ms": 8_700,
                    "image_b64": jpeg,
                }
            )
            second = websocket.receive_json()
            assert second["caption"] == "The same person throws the ball."

        with ac.websocket_connect("/v1/streams/stream-1") as reconnected:
            reconnected.send_json({
                "type": "frame", "stream_id": "stream-1", "frame_index": 2,
                "timestamp_ms": 8_700, "image_b64": jpeg,
            })
            assert reconnected.receive_json() == second

        reset = ac.post("/v1/streams/stream-1/reset")
        assert reset.status_code == 200
        assert streaming_manager.history("stream-1") == []


def test_stream_config_supports_memory_ab_test():
    with TestClient(app) as ac:
        updated = ac.put(
            "/v1/config",
            json={"memory_enabled": False, "memory_k": 0, "sample_frames": 2},
        )
        assert updated.status_code == 200
        assert updated.json()["memory_enabled"] is False
        assert updated.json()["memory_k"] == 0
        models = ac.get("/v1/models")
        items = models.json()["items"]
        assert {item["model_id"] for item in items} == {
            "full075", "scratch110k", "causal_edge_live",
        }
        # Fresh clones may have no model checkpoints installed.
        assert all(item["streaming_ready"] == item["available"] for item in items)


@pytest.mark.asyncio
async def test_real_stream_uses_four_past_frames_and_skips_empty_caption():
    class FakeRuntime:
        def __init__(self):
            self.windows = []

        def generate(self, frames, timestamps_ms):
            self.windows.append((frames, timestamps_ms))
            return ("A person washes their hands." if len(self.windows) == 1 else "", 1200.0)

    settings = Settings(_env_file=None, INFERENCE_PROVIDER="real", MODEL_VERSION="full075-test")
    provider = RealInferenceProvider(settings)
    provider.runtime = FakeRuntime()
    provider.ready = True
    streaming = StreamingManager(settings, provider)
    image = base64.b64encode(b"\xff\xd8\xffreal-frame").decode()
    responses = []
    for index, timestamp in enumerate(range(0, 5_000, 500)):
        frame = FrameMessage(
            stream_id="real-1", frame_index=index, timestamp_ms=timestamp, image_b64=image
        )
        responses.append(await streaming.process_frame(frame))
        if index in {0, 3, 9}:
            assert await streaming.process_frame(frame) == responses[index]

    with pytest.raises(ServiceError):
        await streaming.process_frame(FrameMessage(
            stream_id="real-1", frame_index=9, timestamp_ms=4_500,
            image_b64=base64.b64encode(b"\xff\xd8\xffchanged").decode(),
        ))

    assert [response.type for response in responses[:3]] == ["no_event"] * 3
    assert responses[3].type == "caption"
    assert responses[3].start_ms == 0
    assert responses[3].end_ms == 1_500
    assert responses[3].is_mock is False
    assert responses[3].model_id == "full075-test"
    assert responses[9].type == "no_event"
    assert len(provider.runtime.windows) == 2
    assert provider.runtime.windows[0][1] == [0, 500, 1_000, 1_500]
    assert provider.runtime.windows[1][1] == [3_000, 3_500, 4_000, 4_500]


def test_causal_edge_live_json_assets_match_sha256():
    root = Path(__file__).resolve().parents[1]
    assets = json.loads((root / "MODEL_ASSETS.json").read_text(encoding="utf-8"))["assets"][
        "causal_edge_live"
    ]
    json_entries = [
        (rel_path, assets[field.replace("_path", "_sha256")])
        for field, rel_path in assets.items()
        if field.endswith("_path") and rel_path.endswith(".json")
    ]
    assert json_entries
    for rel_path, expected in json_entries:
        path = root / rel_path
        assert path.is_file(), f"Missing tracked JSON asset: {rel_path}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual.lower() == expected.lower(), (
            f"SHA-256 mismatch for {rel_path} (expected {expected}, got {actual}). "
            "Check CRLF/LF line endings and re-checkout the file from Git."
        )

