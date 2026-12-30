from typing import Any, Literal

from pydantic import BaseModel, Field, TypeAdapter, model_validator


class FrameMessage(BaseModel):
    type: Literal["frame"] = "frame"
    stream_id: str = Field(min_length=1, max_length=128)
    frame_index: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    image_b64: str = Field(min_length=1)


class FlushMessage(BaseModel):
    type: Literal["flush"]
    stream_id: str = Field(min_length=1, max_length=128)
    frame_index: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)


stream_input_adapter = TypeAdapter(FrameMessage | FlushMessage)


MAX_ROSTER_ENTRIES = 50
RosterStatus = Literal["visible", "occluded", "left"]


class DetectedPerson(BaseModel):
    track_id: str
    generation: int = Field(ge=0)
    bbox: tuple[float, float, float, float]
    bbox_timestamp_ms: int = Field(ge=0)
    action: str | None = None
    action_conf: float | None = Field(default=None, ge=0, le=1)
    role: str | None = None
    carry: list[str] = Field(default_factory=list)
    caption: str | None = None
    clarity: str | None = None
    first_seen_ms: int | None = Field(default=None, ge=0)
    reacquired: bool = False

    @model_validator(mode="after")
    def validate_bbox(self) -> "DetectedPerson":
        x1, y1, x2, y2 = self.bbox
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("bbox must be normalized xyxy coordinates")
        return self


class RosterEntry(BaseModel):
    track_id: str = Field(min_length=1)
    status: RosterStatus
    first_seen_ms: int = Field(ge=0)
    last_seen_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_times(self) -> "RosterEntry":
        if self.first_seen_ms > self.last_seen_ms:
            raise ValueError("first_seen_ms must be less than or equal to last_seen_ms")
        return self


class ObservationMessage(BaseModel):
    type: Literal["observation"] = "observation"
    stream_id: str
    frame_index: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    persons: list[DetectedPerson]
    number_of_persons_detected: int = Field(ge=0)
    roster: list[RosterEntry] = Field(default_factory=list, max_length=MAX_ROSTER_ENTRIES)
    caption: "CaptionMessage | None" = None

    @model_validator(mode="after")
    def validate_count(self) -> "ObservationMessage":
        if self.number_of_persons_detected != len(self.persons):
            raise ValueError("person count differs from persons length")
        if any(person.bbox_timestamp_ms > self.timestamp_ms for person in self.persons):
            raise ValueError("person bbox is newer than its frame")
        return self


SegmentStatus = Literal["event", "no_event", "insufficient_evidence"]


class CaptionMessage(BaseModel):
    type: Literal["caption"] = "caption"
    stream_id: str
    event_id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    caption: str | None = Field(min_length=1)
    segment_status: SegmentStatus | None = None
    model_id: str
    inference_ms: float | None = Field(default=None, ge=0)
    processing_delay_ms: float | None = Field(default=None, ge=0)
    is_mock: bool = False
    subject_track_id: str | None = None
    subject_generation: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_interval(self) -> "CaptionMessage":
        if (self.caption is not None) != (self.segment_status in (None, "event")):
            raise ValueError("caption text and segment status disagree")
        if self.start_ms > self.end_ms:
            raise ValueError("start_ms must be less than or equal to end_ms")
        if (self.subject_track_id is None) != (self.subject_generation is None):
            raise ValueError("caption subject requires track ID and generation")
        return self


class SegmentBatchMessage(BaseModel):
    type: Literal["segment_batch"] = "segment_batch"
    stream_id: str
    frame_index: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    segments: list[CaptionMessage] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def validate_segments(self) -> "SegmentBatchMessage":
        starts = [segment.start_ms for segment in self.segments]
        if starts != sorted(set(starts)):
            raise ValueError("segment starts must be unique and ordered")
        if len({segment.event_id for segment in self.segments}) != len(self.segments):
            raise ValueError("segment IDs must be unique")
        if any(
            segment.stream_id != self.stream_id
            or segment.segment_status is None
            or segment.start_ms % 5_000
            or not segment.start_ms < segment.end_ms <= min(segment.start_ms + 5_000, self.timestamp_ms)
            for segment in self.segments
        ):
            raise ValueError("invalid interval or stream in segment batch")
        return self


class NoEventMessage(BaseModel):
    type: Literal["no_event"] = "no_event"
    stream_id: str
    frame_index: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    inference_ms: float | None = Field(default=None, ge=0)
    subject_track_id: str | None = None
    subject_generation: int | None = Field(default=None, ge=0)
    caption_status: Literal["unknown"] | None = None

    @model_validator(mode="after")
    def validate_subject(self) -> "NoEventMessage":
        if self.caption_status == "unknown" and (self.subject_track_id is None or self.subject_generation is None):
            raise ValueError("unknown caption status requires a subject")
        return self


class StreamErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str
    details: dict[str, object] | None = None


class AnalysisEventMessage(BaseModel):
    type: Literal["analysis_event"] = "analysis_event"
    stream_id: str
    frame_index: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    event_id: str
    event_type: Literal["micro_step", "scene_popup", "chapter_summary", "person_caption", "scene_caption", "action_event"]
    model_id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    caption: str | None = None
    payload: dict[str, Any]

    @model_validator(mode="after")
    def validate_interval(self) -> "AnalysisEventMessage":
        if self.start_ms > self.end_ms or self.end_ms > self.timestamp_ms:
            raise ValueError("analysis event must not extend beyond the input frame")
        return self


class StreamConfig(BaseModel):
    memory_enabled: bool = True
    memory_k: int = Field(default=2, ge=0, le=16)
    sample_frames: int = Field(default=4, ge=1, le=32)
    mock_latency_ms: int = Field(default=0, ge=0, le=30_000)
    mock_fail_after_frames: int | None = Field(default=None, ge=1)


class StreamConfigUpdate(BaseModel):
    memory_enabled: bool | None = None
    memory_k: int | None = Field(default=None, ge=0, le=16)
    sample_frames: int | None = Field(default=None, ge=1, le=32)
    mock_latency_ms: int | None = Field(default=None, ge=0, le=30_000)
    mock_fail_after_frames: int | None = Field(default=None, ge=1)


class ModelListItem(BaseModel):
    model_id: str
    name: str = ""
    provider_type: str
    streaming_ready: bool
    is_mock: bool
    available: bool = False
    loaded: bool = False
    sample_frames: int = 4
    frame_interval_ms: int = 500
    window_ms: int = 1500
    inference_interval_ms: int = 3000
    output_types: list[str] = Field(default_factory=lambda: ["caption"])
    training_evaluation: list[dict] = Field(default_factory=list)


class ModelListResponse(BaseModel):
    items: list[ModelListItem]


class ResetStreamResponse(BaseModel):
    stream_id: str
    reset: bool = True
