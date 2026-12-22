from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ai_host: str = Field(default="127.0.0.1", alias="AI_HOST")
    ai_port: int = Field(default=8001, alias="AI_PORT")
    inference_provider: str = Field(default="mock", alias="INFERENCE_PROVIDER")
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-6.1-sol", alias="OPENAI_MODEL")
    openai_timeout_seconds: float = Field(default=60, ge=1, le=300, alias="OPENAI_TIMEOUT_SECONDS")
    model_checkpoint_path: str | None = Field(default=None, alias="MODEL_CHECKPOINT_PATH")
    scratch110k_checkpoint_path: str | None = Field(
        default=None, alias="SCRATCH110K_CHECKPOINT_PATH"
    )
    scratch110k_vocab_path: str | None = Field(default=None, alias="SCRATCH110K_VOCAB_PATH")
    scratch110k_device: str = Field(default="auto", alias="SCRATCH110K_DEVICE")
    causal_edge_device: str = Field(default="auto", alias="CAUSAL_EDGE_DEVICE")
    causal_edge_max_tracks: int = Field(default=4, ge=1, le=8, alias="CAUSAL_EDGE_MAX_TRACKS")
    causal_edge_use_sahi: bool = Field(default=False, alias="CAUSAL_EDGE_USE_SAHI")
    causal_edge_c1_ckpt: str | None = Field(default=None, alias="CAUSAL_EDGE_C1_CKPT")
    causal_edge_c1_beams: int | None = Field(default=None, ge=1, le=8, alias="CAUSAL_EDGE_C1_BEAMS")
    causal_edge_c1_no_repeat: int = Field(default=3, ge=0, le=6, alias="CAUSAL_EDGE_C1_NO_REPEAT")
    causal_edge_summary_window_sec: float = Field(default=15.0, ge=5.0, le=120.0, alias="CAUSAL_EDGE_SUMMARY_WINDOW_SEC")
    scratch110k_window_ms: int = Field(default=4000, ge=1000, le=30000, alias="SCRATCH110K_WINDOW_MS")
    scratch110k_interval_ms: int = Field(
        default=4000, ge=250, le=30000, alias="SCRATCH110K_INTERVAL_MS"
    )
    person_detector_path: str | None = Field(default=None, alias="PERSON_DETECTOR_PATH")
    model_version: str = Field(default="mock-temporal-v1", alias="MODEL_VERSION")
    session_timeout_seconds: int = Field(default=1800, alias="SESSION_TIMEOUT_SECONDS")
    max_active_sessions: int = Field(default=32, alias="MAX_ACTIVE_SESSIONS")
    max_frame_size_mb: int = Field(default=5, alias="MAX_FRAME_SIZE_MB")
    memory_enabled: bool = Field(default=True, alias="MEMORY_ENABLED")
    memory_k: int = Field(default=2, ge=0, le=16, alias="MEMORY_K")
    sample_frames: int = Field(default=4, ge=1, le=32, alias="SAMPLE_FRAMES")
    mock_latency_ms: int = Field(default=0, ge=0, alias="MOCK_LATENCY_MS")
    mock_fail_after_frames: int | None = Field(default=None, ge=1, alias="MOCK_FAIL_AFTER_FRAMES")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


@lru_cache
def get_settings() -> Settings:
    return Settings()

