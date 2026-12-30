"""Stable model identifiers and capture profiles shared through the API."""

import json
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    sample_frames: int
    frame_interval_ms: int
    window_ms: int
    inference_interval_ms: int
    output_types: tuple[str, ...]
    required_paths: tuple[Path, ...]

    @property
    def available(self) -> bool:
        if not all(path.is_file() for path in self.required_paths):
            return False
        if self.model_id == "full075":
            try:
                manifest = json.loads(self.required_paths[1].read_text(encoding="utf-8"))
                return all((self.required_paths[1].parent / name).is_file()
                           for name in manifest["files"])
            except (OSError, ValueError, KeyError, TypeError):
                return False
        return True

    @property
    def training_evaluation(self) -> list[dict]:
        return []

    def as_dict(self, active_model_id: str | None) -> dict:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "available": self.available,
            "loaded": self.model_id == active_model_id,
            "sample_frames": self.sample_frames,
            "frame_interval_ms": self.frame_interval_ms,
            "window_ms": self.window_ms,
            "inference_interval_ms": self.inference_interval_ms,
            "output_types": list(self.output_types),
            "training_evaluation": self.training_evaluation,
        }


def model_catalog(settings: Settings) -> dict[str, ModelSpec]:
    from app.inference.causal_edge_live import REQUIRED_FILES, VENDOR_ROOT
    full = Path(settings.model_checkpoint_path) if settings.model_checkpoint_path else ROOT / "PBL6_Full075_Test_077" / "model075"
    scratch = Path(settings.scratch110k_checkpoint_path) if settings.scratch110k_checkpoint_path else ROOT / "models" / "scratch110k" / "cap_110k_best.pt"
    vocab = Path(settings.scratch110k_vocab_path) if settings.scratch110k_vocab_path else ROOT / "models" / "scratch110k" / "vocab_40k.json"
    specs = [
        ModelSpec("full075", "Full075 Qwen3-VL-2B", 4, 500, 1500, 3000, ("caption",), (full / "model.safetensors", full / "full-manifest.json")),
        ModelSpec("scratch110k", "Scratch110k Conv3D Transformer", 16, 250, settings.scratch110k_window_ms, settings.scratch110k_interval_ms, ("caption",), (scratch, vocab)),
        ModelSpec("causal_edge_live", "Causal Edge Live v2", 1, 250, 15000, 1000,
                  ("bbox", "person_caption", "scene_caption", "action_event"),
                  tuple(VENDOR_ROOT / name for name in REQUIRED_FILES)),
    ]
    return {spec.model_id: spec for spec in specs}
