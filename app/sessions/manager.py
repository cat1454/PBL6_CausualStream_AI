import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from app.core.config import Settings
from app.core.errors import ServiceError
from app.decision.policy import DecisionPolicy
from app.inference.catalog import model_catalog
from app.inference.providers import (
    CausalEdgeInferenceProvider,
    InferenceProvider,
    MockInferenceProvider,
)
from app.inference.scenarios import SCENARIOS
from app.preprocessing.validation import validate_image_bytes
from app.schemas.contracts import (
    CompletionResponse,
    InferenceSessionResponse,
    PredictionResponse,
    SessionMode,
    SessionStatus,
)


@dataclass
class InferenceSessionState:
    session_id: str
    mode: SessionMode
    status: SessionStatus
    scenario_id: str | None
    model_id: str | None = None
    exclusive: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_accessed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_frame_index: int = -1
    last_timestamp_ms: int = -1
    cursor: int = 0
    policy: DecisionPolicy = field(default_factory=DecisionPolicy)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class InferenceSessionManager:
    def __init__(self, provider: InferenceProvider, settings: Settings) -> None:
        self.provider = provider
        self.settings = settings
        self._sessions: dict[str, InferenceSessionState] = {}
        self._completed: dict[str, tuple[datetime, CompletionResponse]] = {}
        self._global_lock = asyncio.Lock()
        self.model_id: str | None = None
        self.on_provider_change = None
        self.before_release = None
        self.after_expire = None
        self.demo_provider = MockInferenceProvider(settings)

    @property
    def active_count(self) -> int:
        return len(self._sessions)

    @property
    def session_ids(self) -> list[str]:
        return list(self._sessions)

    def completed_response(self, session_id: str) -> CompletionResponse | None:
        cached = self._completed.get(session_id)
        return cached[1] if cached is not None else None

    async def create(self, session_id: str, mode: SessionMode, scenario_id: str | None, model_id: str | None = None, *, exclusive: bool = False) -> InferenceSessionResponse:
        async with self._global_lock:
            self._cleanup_expired_unlocked()
            if mode == SessionMode.LIVE and any(
                state.mode == SessionMode.LIVE and (exclusive or state.exclusive)
                for state in self._sessions.values()
            ):
                raise ServiceError("MODEL_BUSY", "AI is processing another session.", 409)
            if len(self._sessions) >= self.settings.max_active_sessions:
                raise ServiceError("MAX_SESSIONS_REACHED", "Maximum active inference sessions reached.", 503)
            if mode == SessionMode.LIVE and model_id is not None:
                await self._select_model(model_id)
            elif mode == SessionMode.LIVE and self.model_id is not None and model_id is None:
                model_id = self.model_id
            selected_provider = self.demo_provider if mode == SessionMode.DEMO else self.provider
            if isinstance(selected_provider, CausalEdgeInferenceProvider):
                selected_provider.initialize_session(
                    session_id, mode, scenario_id, review=not exclusive
                )
            else:
                selected_provider.initialize_session(session_id, mode, scenario_id)
            state = InferenceSessionState(
                session_id=session_id,
                mode=mode,
                status=SessionStatus.ACTIVE,
                scenario_id=scenario_id,
                model_id=model_id,
                exclusive=exclusive,
            )
            self._sessions[session_id] = state
            return InferenceSessionResponse(
                session_id=session_id,
                mode=mode,
                status=state.status,
                model_version=selected_provider.model_info().model_version,
                is_demo=mode == SessionMode.DEMO,
                model_id=model_id,
                frame_interval_ms=model_catalog(self.settings)[model_id].frame_interval_ms if model_id in model_catalog(self.settings) else 500,
            )

    async def _select_model(self, model_id: str) -> None:
        from app.inference.providers import (
            RealInferenceProvider,
            Scratch110kInferenceProvider,
        )

        specs = model_catalog(self.settings)
        if model_id not in specs:
            raise ServiceError("UNKNOWN_MODEL", "Selected model is not in the catalog.", 422)
        if not specs[model_id].available:
            raise ServiceError("MODEL_NOT_INSTALLED", "Selected model files are missing.", 503)
        if self.model_id == model_id:
            return
        if any(state.mode == SessionMode.LIVE for state in self._sessions.values()):
            raise ServiceError("MODEL_BUSY", "Another model has active sessions.", 409,
                               {"active_model_id": self.model_id})
        old = self.provider
        self.model_id = None
        if hasattr(old, "close"):
            await old.close()
        if hasattr(old, "runtime"):
            old.runtime = None
            old.ready = False
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except ImportError:
            pass
        if model_id == "full075":
            provider = RealInferenceProvider(self.settings.model_copy(update={
                "model_checkpoint_path": str(specs[model_id].required_paths[0].parent),
                "model_version": "full075",
            }))
        elif model_id == "scratch110k":
            provider = Scratch110kInferenceProvider(self.settings.model_copy(update={
                "scratch110k_checkpoint_path": str(specs[model_id].required_paths[0]),
                "scratch110k_vocab_path": str(specs[model_id].required_paths[1]),
            }))
        elif model_id == "causal_edge_live":
            provider = CausalEdgeInferenceProvider(self.settings)
        try:
            await asyncio.to_thread(provider.load)
        except Exception as exc:
            raise ServiceError("MODEL_LOAD_FAILED", f"Could not load {model_id}: {exc}", 503) from exc
        self.provider = provider
        self.model_id = model_id
        if self.on_provider_change is not None:
            self.on_provider_change(provider)
        del old

    def get(self, session_id: str) -> InferenceSessionState:
        state = self._sessions.get(session_id)
        if state is None:
            raise ServiceError("SESSION_NOT_FOUND", "Inference session was not found.", 404)
        state.last_accessed_at = datetime.now(UTC)
        return state

    async def advance(self, session_id: str) -> PredictionResponse:
        state = self.get(session_id)
        async with state.lock:
            if state.status != SessionStatus.ACTIVE:
                raise ServiceError("SESSION_NOT_ACTIVE", "Inference session is not active.", 409)
            if state.mode != SessionMode.DEMO or state.scenario_id is None:
                raise ServiceError("INVALID_SESSION_MODE", "Only DEMO sessions can be advanced.", 409)
            if state.cursor >= len(SCENARIOS[state.scenario_id]):
                raise ServiceError("SCENARIO_COMPLETED", "Demo scenario has no remaining events.", 409)
            previous = state.policy.previous_for(SCENARIOS[state.scenario_id][state.cursor].decision)
            prediction = await self.demo_provider.advance_demo(session_id, state.scenario_id, state.cursor, previous)
            state.cursor += 1
            state.last_frame_index = prediction.frame_index
            state.last_timestamp_ms = prediction.timestamp_ms
            state.policy.record(prediction.decision, prediction.prediction_id)
            return prediction

    async def infer(self, session_id: str, frame: bytes, frame_index: int, timestamp_ms: int) -> PredictionResponse:
        state = self.get(session_id)
        async with state.lock:
            if state.status != SessionStatus.ACTIVE:
                raise ServiceError("SESSION_NOT_ACTIVE", "Inference session is not active.", 409)
            if state.mode != SessionMode.LIVE:
                raise ServiceError("INVALID_SESSION_MODE", "Only LIVE sessions accept frames.", 409)
            if frame_index <= state.last_frame_index or timestamp_ms <= state.last_timestamp_ms:
                raise ServiceError("FRAME_OUT_OF_ORDER", "Frame index and timestamp must increase.", 409)
            validate_image_bytes(frame, self.settings.max_frame_size_mb)
            prediction = await self.provider.infer(session_id, frame, frame_index, timestamp_ms)
            state.last_frame_index = frame_index
            state.last_timestamp_ms = timestamp_ms
            state.policy.record(prediction.decision, prediction.prediction_id)
            return prediction

    async def pause(self, session_id: str) -> InferenceSessionResponse:
        state = self.get(session_id)
        async with state.lock:
            if state.status != SessionStatus.ACTIVE:
                raise ServiceError("INVALID_STATE_TRANSITION", "Only ACTIVE sessions can be paused.", 409)
            state.status = SessionStatus.PAUSED
            return self._response(state)

    async def resume(self, session_id: str) -> InferenceSessionResponse:
        state = self.get(session_id)
        async with state.lock:
            if state.status != SessionStatus.PAUSED:
                raise ServiceError("INVALID_STATE_TRANSITION", "Only PAUSED sessions can be resumed.", 409)
            state.status = SessionStatus.ACTIVE
            return self._response(state)

    async def delete(self, session_id: str) -> CompletionResponse:
        async with self._global_lock:
            cached = self._completed.get(session_id)
            if cached is not None:
                return cached[1]
            state = self._sessions.get(session_id)
            if state is None:
                raise ServiceError("SESSION_NOT_FOUND", "Inference session was not found.", 404)
            if state.mode == SessionMode.LIVE and self.before_release is not None:
                await self.before_release()
            (self.demo_provider if state.mode == SessionMode.DEMO else self.provider).release_session(session_id)
            self._sessions.pop(session_id, None)
            response = CompletionResponse(session_id=session_id, message="Inference session released.")
            self._completed[session_id] = (datetime.now(UTC), response)
            return response

    async def cleanup_expired(self) -> int:
        async with self._global_lock:
            return self._cleanup_expired_unlocked()

    def _cleanup_expired_unlocked(self) -> int:
        cutoff = datetime.now(UTC) - timedelta(seconds=self.settings.session_timeout_seconds)
        completed_cutoff = datetime.now(UTC) - timedelta(seconds=max(86400, self.settings.session_timeout_seconds))
        for session_id, (completed_at, _) in list(self._completed.items()):
            if completed_at < completed_cutoff:
                del self._completed[session_id]
        expired = [
            session_id for session_id, state in self._sessions.items()
            if state.last_accessed_at < cutoff
        ]
        for session_id in expired:
            state = self._sessions.pop(session_id, None)
            if state is not None:
                (self.demo_provider if state.mode == SessionMode.DEMO else self.provider).release_session(session_id)
                if self.after_expire is not None:
                    self.after_expire(session_id)
        return len(expired)

    def _response(self, state: InferenceSessionState) -> InferenceSessionResponse:
        return InferenceSessionResponse(
            session_id=state.session_id,
            mode=state.mode,
            status=state.status,
            model_version=(self.demo_provider if state.mode == SessionMode.DEMO else self.provider).model_info().model_version,
            is_demo=state.mode == SessionMode.DEMO,
            model_id=state.model_id,
            frame_interval_ms=model_catalog(self.settings)[state.model_id].frame_interval_ms if state.model_id in model_catalog(self.settings) else 500,
        )
