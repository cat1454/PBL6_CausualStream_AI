import asyncio
import base64
import binascii
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from hashlib import sha256
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

from app.core.config import Settings
from app.core.errors import ServiceError
from app.inference.providers import (
    CausalEdgeInferenceProvider,
    InferenceProvider,
    OpenAIInferenceProvider,
    RealInferenceProvider,
    Scratch110kInferenceProvider,
)
from app.preprocessing.validation import validate_image_bytes
from app.schemas.streaming import (
    AnalysisEventMessage,
    CaptionMessage,
    DetectedPerson,
    FlushMessage,
    FrameMessage,
    NoEventMessage,
    ObservationMessage,
    RosterEntry,
    SegmentBatchMessage,
    StreamConfig,
)
from app.streaming.motion_window import (
    BATCH_DURATION_MS,
    SEGMENT_DURATION_MS,
    MotionWindow,
    Snapshot,
)


@dataclass(frozen=True)
class MockCaptionEvent:
    start_ms: int
    end_ms: int
    caption_without_memory: str
    caption_with_memory: str


MOCK_CAPTION_EVENTS = (
    MockCaptionEvent(
        400,
        2_300,
        "A person is picking up a ball.",
        "A person is picking up a ball.",
    ),
    MockCaptionEvent(
        4_100,
        8_700,
        "A person throws the ball.",
        "The same person throws the ball.",
    ),
    MockCaptionEvent(
        10_300,
        12_000,
        "A person is standing up.",
        "The person is standing up after throwing the ball.",
    ),
)


@dataclass
class StreamingState:
    stream_id: str
    last_frame_index: int = -1
    last_timestamp_ms: int = -1
    last_frame_digest: str | None = None
    last_response: CaptionMessage | SegmentBatchMessage | NoEventMessage | ObservationMessage | None = None
    next_event_index: int = 0
    frames_received: int = 0
    caption_history: list[str] = field(default_factory=list)
    first_frame_ms: int | None = None
    last_inference_ms: int | None = None
    frames: deque[tuple[int, bytes]] = field(default_factory=lambda: deque(maxlen=96))
    person_frames: deque[tuple[int, bytes, list[DetectedPerson]]] = field(
        default_factory=lambda: deque(maxlen=96)
    )
    person_last_caption_ms: dict[tuple[str, int], int] = field(default_factory=dict)
    motion_window: MotionWindow = field(default_factory=MotionWindow)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class StreamingManager:
    def __init__(self, settings: Settings, provider: InferenceProvider) -> None:
        self.settings = settings
        self.provider = provider
        self.config = StreamConfig(
            memory_enabled=settings.memory_enabled,
            memory_k=settings.memory_k,
            sample_frames=settings.sample_frames,
            mock_latency_ms=settings.mock_latency_ms,
            mock_fail_after_frames=settings.mock_fail_after_frames,
        )
        self._states: dict[str, StreamingState] = {}
        self._global_lock = asyncio.Lock()
        self._process_lock = asyncio.Lock()
        self._inference_lock = asyncio.Lock()
        self.person_detector = None
        if settings.person_detector_path:
            from app.streaming.person_detector import PersonDetector

            self.person_detector = PersonDetector(settings.person_detector_path)

    def set_provider(self, provider: InferenceProvider) -> None:
        self.provider = provider
        if isinstance(provider, CausalEdgeInferenceProvider):
            self.person_detector = None
        elif self.person_detector is None and self.settings.person_detector_path:
            from app.streaming.person_detector import PersonDetector

            self.person_detector = PersonDetector(self.settings.person_detector_path)

    async def process_frame(
        self, message: FrameMessage | FlushMessage,
        on_observation: Callable[[ObservationMessage], Awaitable[None]] | None = None,
        on_analysis_event: Callable[[AnalysisEventMessage], Awaitable[None]] | None = None,
    ) -> CaptionMessage | SegmentBatchMessage | NoEventMessage | ObservationMessage:
        async with self._process_lock:
            return await self._process_frame_inner(message, on_observation, on_analysis_event)

    async def _process_frame_inner(
        self, message: FrameMessage | FlushMessage,
        on_observation: Callable[[ObservationMessage], Awaitable[None]] | None = None,
        on_analysis_event: Callable[[AnalysisEventMessage], Awaitable[None]] | None = None,
    ) -> CaptionMessage | SegmentBatchMessage | NoEventMessage | ObservationMessage:
        state = await self._get_or_create(message.stream_id)
        async with state.lock:
            digest = (
                sha256(message.image_b64.encode()).hexdigest()
                if isinstance(message, FrameMessage)
                else "flush"
            )
            if (
                message.frame_index == state.last_frame_index
                and message.timestamp_ms == state.last_timestamp_ms
                and digest == state.last_frame_digest
                and state.last_response is not None
            ):
                return state.last_response
            if message.frame_index <= state.last_frame_index:
                raise ServiceError(
                    "FRAME_OUT_OF_ORDER", "Frame index must increase within a stream.", 409
                )
            if message.timestamp_ms < state.last_timestamp_ms or (
                isinstance(message, FrameMessage) and message.timestamp_ms == state.last_timestamp_ms
            ):
                raise ServiceError(
                    "TIMESTAMP_OUT_OF_ORDER",
                    "Frame timestamp must increase within a stream.",
                    409,
                )
            if isinstance(message, FlushMessage):
                response = (
                    await self._process_motion_window(state, message)
                    if isinstance(self.provider, OpenAIInferenceProvider)
                    else self._no_event(message)
                )
                self._record_processed_frame(state, message, digest, response)
                return response

            if (
                not isinstance(self.provider, RealInferenceProvider)
                and self.config.mock_fail_after_frames is not None
                and state.frames_received >= self.config.mock_fail_after_frames
            ):
                raise ServiceError(
                    "MOCK_STREAM_FAILURE",
                    "Mock stream failure was triggered by configuration.",
                    503,
                )

            frame = self._decode_frame(message.image_b64)
            validate_image_bytes(frame, self.settings.max_frame_size_mb)
            started = perf_counter()
            if isinstance(self.provider, CausalEdgeInferenceProvider):
                result = await self.provider.process_edge_frame(
                    message.stream_id, frame, message.frame_index, message.timestamp_ms
                )
                observation = ObservationMessage(
                    stream_id=message.stream_id, frame_index=message.frame_index,
                    timestamp_ms=message.timestamp_ms,
                    persons=[DetectedPerson.model_validate(person) for person in result["persons"]],
                    number_of_persons_detected=len(result["persons"]),
                    roster=[
                        RosterEntry.model_validate(entry)
                        for entry in (result.get("roster") or ())
                    ],
                )
                if on_observation is not None:
                    await on_observation(observation)
                if on_analysis_event is not None:
                    for item in result["events"]:
                        await on_analysis_event(self._edge_event(
                            message.stream_id, message.frame_index, message.timestamp_ms, item
                        ))
                response = self._no_event(message)
                response.inference_ms = result["inference_ms"]
                self._record_processed_frame(state, message, digest, response)
                return response
            if not isinstance(self.provider, RealInferenceProvider) and self.config.mock_latency_ms:
                await asyncio.sleep(self.config.mock_latency_ms / 1_000)

            if isinstance(self.provider, RealInferenceProvider):
                if self.person_detector is not None:
                    persons = await asyncio.to_thread(
                        self.person_detector.detect, message.stream_id, frame, message.timestamp_ms
                    )
                    response = ObservationMessage(
                        stream_id=message.stream_id,
                        frame_index=message.frame_index,
                        timestamp_ms=message.timestamp_ms,
                        persons=persons,
                        number_of_persons_detected=len(persons),
                    )
                    if on_observation is not None:
                        await on_observation(response)
                    caption_result = (
                        await self._process_motion_window(state, message, frame)
                        if isinstance(self.provider, OpenAIInferenceProvider)
                        else await self._process_person_frame(state, message, frame, persons)
                    )
                    if on_observation is not None or isinstance(caption_result, SegmentBatchMessage):
                        self._record_processed_frame(state, message, digest, caption_result)
                        return caption_result
                    response.caption = caption_result if isinstance(caption_result, CaptionMessage) else None
                    self._record_processed_frame(state, message, digest, response)
                    return response
                response = (
                    await self._process_motion_window(state, message, frame)
                    if isinstance(self.provider, OpenAIInferenceProvider)
                    else await self._process_real_frame(state, message, frame)
                )
                self._record_processed_frame(state, message, digest, response)
                return response

            event = self._next_supported_event(state, message.timestamp_ms)
            if event is None:
                response = NoEventMessage(
                    stream_id=message.stream_id,
                    frame_index=message.frame_index,
                    timestamp_ms=message.timestamp_ms,
                )
                self._record_processed_frame(state, message, digest, response)
                return response

            use_memory = self.config.memory_enabled and self.config.memory_k > 0
            caption = (
                event.caption_with_memory
                if use_memory and state.caption_history
                else event.caption_without_memory
            )
            event_index = state.next_event_index
            state.next_event_index += 1
            state.caption_history.append(caption)
            if self.config.memory_k == 0:
                state.caption_history.clear()
            else:
                state.caption_history[:] = state.caption_history[-self.config.memory_k :]

            inference_ms = round((perf_counter() - started) * 1_000, 3)
            response = CaptionMessage(
                stream_id=message.stream_id,
                event_id=str(
                    uuid5(
                        NAMESPACE_URL,
                        f"causalstream:stream:{message.stream_id}:event:{event_index}",
                    )
                ),
                start_ms=event.start_ms,
                end_ms=event.end_ms,
                caption=caption,
                model_id=self.provider.model_info().model_version,
                inference_ms=inference_ms,
                processing_delay_ms=float(self.config.mock_latency_ms),
                is_mock=True,
            )
            self._record_processed_frame(state, message, digest, response)
            return response

    async def wait_for_inference(self) -> None:
        async with self._process_lock:
            return

    async def finalize(self, stream_id: str) -> list[AnalysisEventMessage]:
        if not isinstance(self.provider, CausalEdgeInferenceProvider):
            return []
        async with self._process_lock:
            state = self._states.get(stream_id)
            if state is None or state.last_timestamp_ms < 0:
                return []
            results = await self.provider.finalize_edge(stream_id)
            return [self._edge_event(stream_id, state.last_frame_index,
                                     state.last_timestamp_ms, item) for item in results]
    @staticmethod
    def _edge_event(
        stream_id: str,
        frame_index: int,
        timestamp_ms: int,
        item: dict,
    ) -> AnalysisEventMessage:
        caption = item.get("caption")
        payload = item["payload"]
        source = payload.get("source", "")
        status = payload.get("status", "")
        caption_key = "" if caption is None else caption
        key = (
            f"causalstream:edge:{stream_id}:{item['kind']}:{item.get('track_id', '')}:"
            f"{source}:{status}:{item['start_ms']}:{item['end_ms']}:{caption_key}"
        )
        return AnalysisEventMessage(
            stream_id=stream_id,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            event_id=str(uuid5(NAMESPACE_URL, key)),
            event_type=item["kind"],
            model_id="causal_edge_live",
            start_ms=item["start_ms"],
            end_ms=item["end_ms"],
            caption=caption,
            payload=payload,
        )

    @staticmethod
    def _record_processed_frame(
        state: StreamingState,
        message: FrameMessage | FlushMessage,
        digest: str,
        response: CaptionMessage | SegmentBatchMessage | NoEventMessage | ObservationMessage,
    ) -> None:
        state.last_frame_index = message.frame_index
        state.last_timestamp_ms = message.timestamp_ms
        state.last_frame_digest = digest
        state.last_response = response
        state.frames_received += 1

    async def _process_motion_window(
        self, state: StreamingState, message: FrameMessage | FlushMessage, frame: bytes | None = None,
    ) -> SegmentBatchMessage | NoEventMessage:
        provider = self.provider
        assert isinstance(provider, OpenAIInferenceProvider)
        window = state.motion_window
        if frame is None:
            next_window, completed = MotionWindow(), window if window.has_motion else None
        else:
            next_window, completed = await asyncio.to_thread(window.add, message.timestamp_ms, frame)

        if completed is None:
            state.motion_window = next_window
            return self._no_event(message)

        end_ms = min(completed.start_ms + BATCH_DURATION_MS, message.timestamp_ms)
        candidates: dict[int, list[Snapshot]] = {}
        for start_ms in range(completed.start_ms, end_ms, SEGMENT_DURATION_MS):
            segment_end = min(end_ms, start_ms + SEGMENT_DURATION_MS)
            samples = [
                sample for sample in completed.samples if start_ms <= sample[0] < segment_end
            ]
            # Require two distinct observations that cover a meaningful portion of the interval.
            if len(samples) < 2 or samples[-1][0] - samples[0][0] < (segment_end - start_ms) / 2:
                continue
            count = min(4, len(samples))
            candidates[start_ms] = [
                samples[round(i * (len(samples) - 1) / (count - 1))] for i in range(count)
            ]

        captions, inference_ms = await provider.summarize_segments(candidates) if candidates else ({}, None)
        segments = []
        for start_ms in range(completed.start_ms, end_ms, SEGMENT_DURATION_MS):
            caption = captions.get(start_ms)
            segment_status = "event" if caption else "no_event" if start_ms in candidates else "insufficient_evidence"
            segments.append(CaptionMessage(
                stream_id=message.stream_id,
                event_id=str(uuid5(NAMESPACE_URL, f"causalstream:segment:{message.stream_id}:{start_ms}")),
                start_ms=start_ms,
                end_ms=min(end_ms, start_ms + SEGMENT_DURATION_MS),
                caption=caption,
                segment_status=segment_status,
                model_id=provider.model_info().model_version,
                inference_ms=inference_ms if start_ms in candidates else None,
                processing_delay_ms=0,
            ))
            if caption:
                state.caption_history.append(caption)

        state.caption_history[:] = (
            state.caption_history[-self.config.memory_k:] if self.config.memory_k else []
        )
        state.motion_window = next_window
        if not segments:
            return self._no_event(message)

        return SegmentBatchMessage(
            stream_id=message.stream_id, frame_index=message.frame_index,
            timestamp_ms=message.timestamp_ms, segments=segments,
        )

    async def _process_real_frame(
        self, state: StreamingState, message: FrameMessage, frame: bytes
    ) -> CaptionMessage | NoEventMessage:
        if state.first_frame_ms is None:
            state.first_frame_ms = message.timestamp_ms
        state.frames.append((message.timestamp_ms, frame))
        sample_count, window_ms, interval_ms = self._temporal_profile()
        due_at = (
            state.first_frame_ms + window_ms
            if state.last_inference_ms is None
            else state.last_inference_ms + interval_ms
        )
        if message.timestamp_ms < due_at:
            return self._no_event(message)
        selected = self._select_temporal_samples(
            list(state.frames), message.timestamp_ms, sample_count, window_ms
        )
        if selected is None:
            return self._no_event(message)

        return await self._caption_global(state, message, selected)

    async def _caption_global(
        self, state: StreamingState, message: FrameMessage, selected: list[tuple],
    ) -> CaptionMessage | NoEventMessage:

        async with self._inference_lock:
            caption, inference_ms = await self.provider.caption(
                [item[1] for item in selected],
                [item[0] for item in selected],
            )
        state.last_inference_ms = message.timestamp_ms
        if not caption:
            return self._no_event(message)
        event_index = state.next_event_index
        state.next_event_index += 1
        state.caption_history.append(caption)
        state.caption_history[:] = state.caption_history[-self.config.memory_k :] if self.config.memory_k else []
        return CaptionMessage(
            stream_id=message.stream_id,
            event_id=str(uuid5(NAMESPACE_URL, f"causalstream:stream:{message.stream_id}:event:{event_index}")),
            start_ms=selected[0][0],
            end_ms=selected[-1][0],
            caption=caption,
            model_id=self.provider.model_info().model_version,
            inference_ms=inference_ms,
            processing_delay_ms=0,
            is_mock=False,
        )

    async def _process_person_frame(
        self, state: StreamingState, message: FrameMessage, frame: bytes,
        persons: list[DetectedPerson],
    ) -> CaptionMessage | NoEventMessage:
        if state.first_frame_ms is None:
            state.first_frame_ms = message.timestamp_ms
        state.person_frames.append((message.timestamp_ms, frame, persons))
        sample_count, window_ms, interval_ms = self._temporal_profile()
        due_at = (
            state.first_frame_ms + window_ms
            if state.last_inference_ms is None
            else state.last_inference_ms + interval_ms
        )
        if message.timestamp_ms < due_at:
            return self._no_event(message)
        selected = self._select_temporal_samples(
            list(state.person_frames), message.timestamp_ms, sample_count, window_ms
        )
        if selected is None:
            return self._no_event(message)

        def keys(item):
            return {(person.track_id, person.generation) for person in item[2]}

        eligible = set.intersection(*(keys(item) for item in selected))
        if not eligible:
            return await self._caption_global(state, message, selected)
        subject = min(eligible, key=lambda key: (state.person_last_caption_ms.get(key, -1), key))
        boxes = [
            next(person.bbox for person in item[2] if (person.track_id, person.generation) == subject)
            for item in selected
        ]
        peers = [
            [person.bbox for person in item[2] if (person.track_id, person.generation) != subject]
            for item in selected
        ]
        async with self._inference_lock:
            caption, inference_ms = await self.provider.caption_person(
                [payload for _, payload, _ in selected],
                [timestamp for timestamp, _, _ in selected],
                boxes,
                peers,
            )
        state.last_inference_ms = message.timestamp_ms
        state.person_last_caption_ms[subject] = message.timestamp_ms
        caption = caption.strip()
        if not caption or caption.upper().rstrip(".") == "UNKNOWN":
            return NoEventMessage(
                stream_id=message.stream_id, frame_index=message.frame_index,
                timestamp_ms=message.timestamp_ms, subject_track_id=subject[0],
                subject_generation=subject[1], caption_status="unknown",
            )
        event_index = state.next_event_index
        state.next_event_index += 1
        state.caption_history.append(caption)
        state.caption_history[:] = state.caption_history[-self.config.memory_k:] if self.config.memory_k else []
        return CaptionMessage(
            stream_id=message.stream_id,
            event_id=str(uuid5(NAMESPACE_URL, f"causalstream:stream:{message.stream_id}:event:{event_index}")),
            start_ms=selected[0][0], end_ms=selected[-1][0], caption=caption,
            model_id=self.provider.model_info().model_version, inference_ms=inference_ms,
            processing_delay_ms=0, is_mock=False,
            subject_track_id=subject[0], subject_generation=subject[1],
        )

    def _temporal_profile(self) -> tuple[int, int, int]:
        if isinstance(self.provider, Scratch110kInferenceProvider):
            return (
                self.provider.sample_count,
                self.settings.scratch110k_window_ms,
                self.settings.scratch110k_interval_ms,
            )
        return 4, 1_500, 3_000

    @staticmethod
    def _select_temporal_samples(
        items: list[tuple], end_ms: int, count: int, window_ms: int,
    ) -> list[tuple] | None:
        if len(items) < count:
            return None
        targets = [
            end_ms - window_ms + round(index * window_ms / (count - 1))
            for index in range(count)
        ]
        tolerance = max(200, round(window_ms / (count - 1) * 0.8))
        selected = [min(items, key=lambda item: abs(item[0] - target)) for target in targets]
        if any(abs(item[0] - target) > tolerance for item, target in zip(selected, targets, strict=True)):
            return None
        if len({item[0] for item in selected}) != count:
            return None
        return selected

    @staticmethod
    def _no_event(message: FrameMessage | FlushMessage) -> NoEventMessage:
        return NoEventMessage(
            stream_id=message.stream_id,
            frame_index=message.frame_index,
            timestamp_ms=message.timestamp_ms,
        )

    def reset(self, stream_id: str) -> bool:
        self._states.pop(stream_id, None)
        if self.person_detector is not None:
            self.person_detector.forget(stream_id)
        return True

    def update_config(self, values: dict[str, object]) -> StreamConfig:
        self.config = self.config.model_copy(update=values)
        return self.config

    def history(self, stream_id: str) -> list[str]:
        state = self._states.get(stream_id)
        return list(state.caption_history) if state is not None else []

    async def _get_or_create(self, stream_id: str) -> StreamingState:
        state = self._states.get(stream_id)
        if state is not None:
            return state
        async with self._global_lock:
            return self._states.setdefault(stream_id, StreamingState(stream_id=stream_id))

    @staticmethod
    def _decode_frame(image_b64: str) -> bytes:
        try:
            return base64.b64decode(image_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ServiceError("INVALID_FRAME", "image_b64 is not valid base64.", 422) from exc

    @staticmethod
    def _next_supported_event(
        state: StreamingState, timestamp_ms: int
    ) -> MockCaptionEvent | None:
        if state.next_event_index >= len(MOCK_CAPTION_EVENTS):
            return None
        event = MOCK_CAPTION_EVENTS[state.next_event_index]
        if event.end_ms > timestamp_ms:
            return None
        return event
