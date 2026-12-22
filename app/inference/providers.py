import asyncio
import base64
import json
from pathlib import Path
from time import perf_counter
from typing import Protocol
from uuid import uuid4

from app.core.config import Settings
from app.core.errors import ServiceError
from app.inference.scenarios import SCENARIOS
from app.schemas.contracts import Decision, ModelInfoResponse, PredictionResponse, SessionMode


class InferenceProvider(Protocol):
    def initialize_session(self, session_id: str, mode: SessionMode, scenario_id: str | None) -> None:
        ...

    async def advance_demo(self, session_id: str, scenario_id: str, cursor: int, previous_prediction_id: str | None) -> PredictionResponse:
        ...

    async def infer(self, session_id: str, frame: bytes, frame_index: int, timestamp_ms: int) -> PredictionResponse:
        ...

    def release_session(self, session_id: str) -> None:
        ...

    def model_info(self) -> ModelInfoResponse:
        ...


class MockInferenceProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def initialize_session(self, session_id: str, mode: SessionMode, scenario_id: str | None) -> None:
        if mode == SessionMode.DEMO:
            if scenario_id not in SCENARIOS:
                raise ServiceError("INVALID_SCENARIO", "Demo scenario is not available.", 422)
            return
        if mode == SessionMode.LIVE:
            return
        raise ServiceError("INVALID_SESSION_MODE", "Session mode is not supported.", 409)

    async def advance_demo(self, session_id: str, scenario_id: str, cursor: int, previous_prediction_id: str | None) -> PredictionResponse:
        scenario = SCENARIOS[scenario_id]
        if cursor >= len(scenario):
            raise ServiceError("SCENARIO_COMPLETED", "Demo scenario has no remaining events.", 409)
        event = scenario[cursor]
        prediction_id = str(uuid4())
        return PredictionResponse(
            prediction_id=prediction_id,
            session_id=session_id,
            frame_index=event.frame_index,
            timestamp_ms=event.timestamp_ms,
            action_id=event.action_id,
            action_label=event.action_label,
            confidence=event.confidence,
            decision=event.decision,
            message=event.message,
            previous_prediction_id=previous_prediction_id if event.decision == Decision.UPDATE else None,
            model_version=self.settings.model_version,
            inference_time_ms=None,
            is_demo=True,
        )

    async def infer(self, session_id: str, frame: bytes, frame_index: int, timestamp_ms: int) -> PredictionResponse:
        raise ServiceError("MODEL_NOT_READY", "Real inference model is not available.", 503)

    def release_session(self, session_id: str) -> None:
        return None

    def model_info(self) -> ModelInfoResponse:
        return ModelInfoResponse(
            provider="mock",
            provider_type="MOCK",
            model_name="Deterministic Streaming Mock",
            model_version=self.settings.model_version,
            real_model_ready=False,
            supported_modes=[SessionMode.DEMO, SessionMode.LIVE],
        )


class RealInferenceProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.runtime = None
        self.ready = False

    def load(self) -> None:
        from app.inference.full075 import Full075Runtime

        if not self.settings.model_checkpoint_path:
            raise RuntimeError("MODEL_CHECKPOINT_PATH is required for real inference.")
        runtime = Full075Runtime(Path(self.settings.model_checkpoint_path))
        runtime.load()
        self.runtime = runtime
        self.ready = True

    def initialize_session(self, session_id: str, mode: SessionMode, scenario_id: str | None) -> None:
        if not self.ready:
            raise ServiceError("MODEL_NOT_READY", "Real inference model is not available.", 503)
        if mode != SessionMode.LIVE:
            raise ServiceError("INVALID_SESSION_MODE", "Real provider only supports LIVE.", 409)

    async def caption(self, frames: list[bytes], timestamps_ms: list[int]) -> tuple[str, float]:
        if not self.ready or self.runtime is None:
            raise ServiceError("MODEL_NOT_READY", "Real inference model is not available.", 503)
        try:
            return await asyncio.to_thread(self.runtime.generate, frames, timestamps_ms)
        except Exception as exc:
            raise ServiceError("INFERENCE_FAILED", "Full075 inference failed.", 503) from exc

    async def caption_person(
        self, frames: list[bytes], timestamps_ms: list[int],
        boxes: list[tuple[float, float, float, float]],
        peers: list[list[tuple[float, float, float, float]]],
    ) -> tuple[str, float]:
        if not self.ready or self.runtime is None:
            raise ServiceError("MODEL_NOT_READY", "Real inference model is not available.", 503)
        try:
            return await asyncio.to_thread(self.runtime.generate_person, frames, timestamps_ms, boxes, peers)
        except Exception as exc:
            raise ServiceError("INFERENCE_FAILED", "Full075 person inference failed.", 503) from exc

    async def advance_demo(self, session_id: str, scenario_id: str, cursor: int, previous_prediction_id: str | None) -> PredictionResponse:
        raise ServiceError("INVALID_SESSION_MODE", "Real provider does not serve demo scenarios.", 409)

    async def infer(self, session_id: str, frame: bytes, frame_index: int, timestamp_ms: int) -> PredictionResponse:
        raise ServiceError("MODEL_NOT_READY", "Real inference adapter is not implemented yet.", 503)

    def release_session(self, session_id: str) -> None:
        return None

    def model_info(self) -> ModelInfoResponse:
        return ModelInfoResponse(
            provider="real",
            provider_type="REAL",
            model_name="Full075 Qwen3-VL-2B",
            model_version=self.settings.model_version,
            real_model_ready=self.ready,
            supported_modes=[SessionMode.LIVE] if self.ready else [],
        )


class Scratch110kInferenceProvider(RealInferenceProvider):
    sample_count = 16

    def load(self) -> None:
        from app.inference.scratch110k import Scratch110kRuntime

        if not self.settings.scratch110k_checkpoint_path:
            raise RuntimeError(
                "SCRATCH110K_CHECKPOINT_PATH is required for scratch110k inference."
            )
        if not self.settings.scratch110k_vocab_path:
            raise RuntimeError("SCRATCH110K_VOCAB_PATH is required for scratch110k inference.")
        runtime = Scratch110kRuntime(
            Path(self.settings.scratch110k_checkpoint_path),
            Path(self.settings.scratch110k_vocab_path),
            self.settings.scratch110k_device,
        )
        runtime.load()
        self.runtime = runtime
        self.ready = True

    async def caption(self, frames: list[bytes], timestamps_ms: list[int]) -> tuple[str, float]:
        if not self.ready or self.runtime is None:
            raise ServiceError("MODEL_NOT_READY", "Scratch110k model is not available.", 503)
        try:
            return await asyncio.to_thread(self.runtime.generate, frames, timestamps_ms)
        except Exception as exc:
            raise ServiceError("INFERENCE_FAILED", "Scratch110k inference failed.", 503) from exc

    async def caption_person(
        self, frames: list[bytes], timestamps_ms: list[int],
        boxes: list[tuple[float, float, float, float]],
        peers: list[list[tuple[float, float, float, float]]],
    ) -> tuple[str, float]:
        if not self.ready or self.runtime is None:
            raise ServiceError("MODEL_NOT_READY", "Scratch110k model is not available.", 503)
        try:
            return await asyncio.to_thread(
                self.runtime.generate_person, frames, timestamps_ms, boxes, peers
            )
        except Exception as exc:
            raise ServiceError("INFERENCE_FAILED", "Scratch110k person inference failed.", 503) from exc

    def model_info(self) -> ModelInfoResponse:
        device = self.runtime.device if self.runtime is not None else self.settings.scratch110k_device
        return ModelInfoResponse(
            provider="scratch110k",
            provider_type="REAL",
            model_name="Scratch110k Conv3D Transformer",
            model_version=f"scratch110k:{device}",
            real_model_ready=self.ready,
            supported_modes=[SessionMode.LIVE] if self.ready else [],
        )


class CausalEdgeInferenceProvider(RealInferenceProvider):
    """One loaded upstream bundle with isolated state for each stream."""

    def load(self) -> None:
        import torch

        from app.inference.causal_edge_live import CausalEdgeLiveRuntime

        requested = self.settings.causal_edge_device.lower()
        if requested == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        elif requested in {"cpu", "mps", "cuda"}:
            device = requested
        else:
            raise ValueError("CAUSAL_EDGE_DEVICE must be auto, cpu, mps or cuda")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable on this host")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable on this host")
        runtime = CausalEdgeLiveRuntime(
            device,
            self.settings.causal_edge_max_tracks,
            use_sahi=self.settings.causal_edge_use_sahi,
            c1_ckpt=self.settings.causal_edge_c1_ckpt,
            c1_beams=self.settings.causal_edge_c1_beams,
            c1_no_repeat=self.settings.causal_edge_c1_no_repeat,
            summary_window_sec=self.settings.causal_edge_summary_window_sec,
        )
        runtime.load()
        self.runtime = runtime
        self.ready = True

    def initialize_session(self, session_id: str, mode: SessionMode, scenario_id: str | None) -> None:
        super().initialize_session(session_id, mode, scenario_id)
        self.runtime.initialize_session(session_id)

    def release_session(self, session_id: str) -> None:
        if self.runtime is not None:
            self.runtime.release_session(session_id)

    async def process_edge_frame(self, session_id: str, frame: bytes,
                                 frame_index: int, timestamp_ms: int) -> dict:
        if not self.ready or self.runtime is None:
            raise ServiceError("MODEL_NOT_READY", "Causal-edge pipeline is unavailable.", 503)
        try:
            return await asyncio.to_thread(
                self.runtime.process_frame, session_id, frame, frame_index, timestamp_ms
            )
        except Exception as exc:
            raise ServiceError("INFERENCE_FAILED", f"Causal-edge frame failed: {exc}", 503) from exc

    async def finalize_edge(self, session_id: str) -> list[dict]:
        if self.runtime is None:
            return []
        return await asyncio.to_thread(self.runtime.finalize, session_id)

    async def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()
        self.runtime = None
        self.ready = False

    def model_info(self) -> ModelInfoResponse:
        return ModelInfoResponse(
            provider="causal_edge_live", provider_type="REAL",
            model_name="Causal Edge Live", model_version="causal_edge_live",
            real_model_ready=self.ready,
            supported_modes=[SessionMode.LIVE] if self.ready else [],
        )



class OpenAIInferenceProvider(RealInferenceProvider):
    """OpenAI vision captioner for LIVE video snapshots."""

    scene_instruction = (
        "Review the frames in timestamp order. Return one concise English sentence describing "
        "only actions directly visible across the sequence. Do not infer identity, intent, "
        "emotion, or wrongdoing. If no distinct action is visible or the evidence is ambiguous, "
        "reply exactly UNKNOWN."
    )
    person_instruction = (
        "The image is a four-panel temporal summary. Each numbered panel shows the same instant "
        "as a full scene and a detail view; the cyan rectangle marks the same tracked person. "
        "Describe only actions directly visible for that person across the sequence. Do not "
        "infer identity, intent, emotion, or wrongdoing. If the person's action is unclear, "
        "reply exactly UNKNOWN. Return one concise English sentence."
    )

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.client = None

    def load(self) -> None:
        secret = self.settings.openai_api_key
        api_key = secret.get_secret_value().strip() if secret is not None else ""
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for INFERENCE_PROVIDER=openai.")
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError("Install the AI service dependencies with: python -m pip install -e .") from exc

        self.client = AsyncOpenAI(
            api_key=api_key,
            timeout=self.settings.openai_timeout_seconds,
            max_retries=2,
        )
        self.ready = True

    async def caption(self, frames: list[bytes], timestamps_ms: list[int]) -> tuple[str, float]:
        if len(frames) != 4 or len(timestamps_ms) != 4:
            raise ServiceError("INVALID_FRAME_WINDOW", "OpenAI captioning requires four frames.", 422)
        return await self._generate_caption(frames, timestamps_ms, self.scene_instruction)

    async def caption_person(
        self,
        frames: list[bytes],
        timestamps_ms: list[int],
        boxes: list[tuple[float, float, float, float]],
        peers: list[list[tuple[float, float, float, float]]],
    ) -> tuple[str, float]:
        if len(frames) != 4 or len(timestamps_ms) != 4:
            raise ServiceError("INVALID_FRAME_WINDOW", "OpenAI captioning requires four frames.", 422)
        try:
            import cv2
            import numpy as np

            from app.inference.personstream.person_target_detail import target_detail_grid

            images = [
                cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
                for frame in frames
            ]
            if any(image is None for image in images):
                raise ValueError("A person-caption frame could not be decoded.")
            grid, diagnostics = target_detail_grid(images, boxes, peers)
            if not diagnostics["allowed"]:
                return "UNKNOWN", 0.0
            encoded_ok, encoded = cv2.imencode(
                ".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            if not encoded_ok:
                raise ValueError("The target-detail image could not be encoded.")
            return await self._generate_caption(
                [encoded.tobytes()],
                [timestamps_ms[0]],
                self.person_instruction + " Panel times in seconds: "
                + ", ".join(f"{timestamp / 1000:.3f}" for timestamp in timestamps_ms) + ".",
            )
        except ServiceError:
            raise
        except Exception as exc:
            raise ServiceError("INFERENCE_FAILED", "OpenAI person inference failed.", 503) from exc

    async def summarize_segments(
        self, segments: dict[int, list[tuple[int, bytes]]],
    ) -> tuple[dict[int, str | None], float]:
        keys = {f"s{start_ms}": start_ms for start_ms in segments}
        content: list[dict[str, object]] = [{
            "type": "input_text",
            "text": (
                "Mỗi nhóm ảnh có một mã và các mốc thời gian. Hãy trả kết quả cho từng mã. "
                "Dùng các nhóm khác làm ngữ cảnh, nhưng chỉ mô tả diễn biến nhìn thấy "
                "trong chính nhóm được hỏi. Viết một câu tiếng Việt ngắn, theo thứ tự thời gian. "
                "Không suy đoán danh tính, ý định hoặc hành vi phạm pháp. "
                "Trả null nếu không thấy hành động rõ ràng."
            ),
        }]
        for key, start_ms in keys.items():
            content.append({"type": "input_text", "text": f"Nhóm {key}, bắt đầu tại {start_ms / 1000:.3f}s"})
            for timestamp_ms, frame in segments[start_ms]:
                content.append({"type": "input_text", "text": f"Ảnh tại {timestamp_ms / 1000:.3f}s"})
                content.append({"type": "input_image", "image_url": self._image_data_url(frame), "detail": "high"})

        output, elapsed = await self._request_caption(content, text={
            "format": {
                "type": "json_schema",
                "name": "segment_captions",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {key: {"type": ["string", "null"]} for key in keys},
                    "required": list(keys),
                    "additionalProperties": False,
                },
            },
        })
        try:
            parsed = json.loads(output)
            if not isinstance(parsed, dict) or parsed.keys() != keys.keys() or any(
                value is not None and not isinstance(value, str) for value in parsed.values()
            ):
                raise ValueError("Unexpected segment IDs or caption values.")
        except ValueError as exc:
            raise ServiceError("INVALID_SEGMENT_OUTPUT", "OpenAI returned invalid segment captions.", 503) from exc
        return {
            start_ms: self._normalize_caption(parsed[key] or "") or None
            for key, start_ms in keys.items()
        }, elapsed

    async def _generate_caption(
        self, frames: list[bytes], timestamps_ms: list[int], instruction: str
    ) -> tuple[str, float]:
        if len(frames) != len(timestamps_ms) or not frames:
            raise ServiceError("INVALID_FRAME_WINDOW", "Frame timestamps do not match the images.", 422)

        content: list[dict[str, object]] = [
            {
                "type": "input_text",
                "text": instruction + "\nFrame timestamps are shown in seconds.",
            }
        ]
        for index, (frame, timestamp_ms) in enumerate(zip(frames, timestamps_ms, strict=True), start=1):
            content.append(
                {"type": "input_text", "text": f"Frame {index}: {timestamp_ms / 1000:.3f}s"}
            )
            content.append(
                {
                    "type": "input_image",
                    "image_url": self._image_data_url(frame),
                    "detail": "high",
                }
            )

        output, elapsed = await self._request_caption(content)
        return self._normalize_caption(output), elapsed

    async def _request_caption(
        self, content: list[dict[str, object]], text: dict | None = None,
    ) -> tuple[str, float]:
        if not self.ready or self.client is None:
            raise ServiceError("MODEL_NOT_READY", "OpenAI inference is not available.", 503)
        params = {"text": text, "reasoning": {"effort": "low"}} if text is not None else {}
        started = perf_counter()
        try:
            async with asyncio.timeout(self.settings.openai_timeout_seconds):
                response = await self.client.responses.create(
                    model=self.settings.openai_model,
                    input=[{"role": "user", "content": content}],
                    max_output_tokens=1024 if text is not None else 512,
                    store=False,
                    **params,
                )
        except TimeoutError as exc:
            raise ServiceError("OPENAI_TIMEOUT", "OpenAI did not finish before the timeout.", 503) from exc
        except Exception as exc:
            raise ServiceError("INFERENCE_FAILED", "OpenAI visual inference failed.", 503) from exc

        if response.status != "completed":
            raise ServiceError("INFERENCE_INCOMPLETE", "OpenAI did not return a complete caption.", 503)
        return response.output_text, round((perf_counter() - started) * 1000, 3)

    @staticmethod
    def _normalize_caption(caption: str) -> str:
        caption = caption.strip()
        if caption.upper().rstrip(".! ") in {"UNKNOWN", "NO EVENT", "NO_EVENT"}:
            return ""
        return caption

    @staticmethod
    def _image_data_url(frame: bytes) -> str:
        if frame.startswith(b"\xff\xd8\xff"):
            mime_type = "image/jpeg"
        elif frame.startswith(b"\x89PNG\r\n\x1a\n"):
            mime_type = "image/png"
        elif frame.startswith((b"GIF87a", b"GIF89a")):
            mime_type = "image/gif"
        elif frame.startswith(b"RIFF") and frame[8:12] == b"WEBP":
            mime_type = "image/webp"
        else:
            raise ServiceError("INVALID_FRAME", "OpenAI vision requires JPEG, PNG, GIF, or WebP frames.", 422)
        encoded = base64.b64encode(frame).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None
        self.ready = False

    def model_info(self) -> ModelInfoResponse:
        return ModelInfoResponse(
            provider="openai",
            provider_type="REAL",
            model_name=self.settings.openai_model,
            model_version=f"openai:{self.settings.openai_model}",
            real_model_ready=self.ready,
            supported_modes=[SessionMode.LIVE] if self.ready else [],
        )


def build_provider(settings: Settings) -> InferenceProvider:
    if settings.inference_provider.lower() == "openai":
        return OpenAIInferenceProvider(settings)
    if settings.inference_provider.lower() == "real":
        return RealInferenceProvider(settings)
    if settings.inference_provider.lower() == "scratch110k":
        return Scratch110kInferenceProvider(settings)
    return MockInferenceProvider(settings)

