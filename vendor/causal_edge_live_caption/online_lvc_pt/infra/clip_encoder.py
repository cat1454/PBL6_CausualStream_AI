"""Frozen CLIP ViT-L/14 image encoder, applied independently to every frame (hence causal by construction).

Outputs per frame:
  * `cls`  — the 1024-d CLS token after the final LayerNorm (`pooler_output`), the feature dense-captioning work
             on ActivityNet uses (Vid2Seq, CM2, Streaming DVC);
  * `proj` — the 768-d image embedding in CLIP's joint image-text space (`visual_projection(cls)`).

Pre-processing follows CLIP (short side to 224 with bicubic resize, centre crop 224, CLIP mean/std) but is done
in torch so feature extraction on Kaggle and the live demo share exactly one implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from online_lvc_pt.infra.provenance import ModelProvenance

CLIP_L14 = ModelProvenance(
    name="openai/clip-vit-large-patch14",
    source="https://huggingface.co/openai/clip-vit-large-patch14",
    revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
    license="MIT (https://github.com/openai/CLIP/blob/main/LICENSE)",
    weights_sha256="a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
    pretrain_data="OpenAI WIT-400M web image-text pairs (images, not ActivityNet video; overlap not audited)",
)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
INPUT_SIZE = 224


def preprocess_frames(frames_u8: np.ndarray, size: int = INPUT_SIZE, device: str | torch.device = "cpu"
                      ) -> torch.Tensor:
    """[N, H, W, 3] uint8 RGB -> [N, 3, size, size] float32 on `device`, CLIP-normalised."""
    resize_device = "cpu" if str(device).startswith("mps") else device
    x = torch.from_numpy(np.ascontiguousarray(frames_u8)).to(resize_device).permute(0, 3, 1, 2).float() / 255.0
    h, w = x.shape[-2:]
    scale = size / min(h, w)
    nh, nw = max(size, round(h * scale)), max(size, round(w * scale))
    x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    top, left = (nh - size) // 2, (nw - size) // 2
    x = x[:, :, top:top + size, left:left + size]
    x = x.to(device)
    mean = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class FrozenClipImageEncoder(nn.Module):
    """Wraps a CLIP vision tower and its projection; frozen, always in eval mode."""

    def __init__(self, vision: nn.Module, projection: nn.Module, provenance: ModelProvenance = CLIP_L14):
        super().__init__()
        self.vision = vision
        self.projection = projection
        self.provenance = provenance
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> FrozenClipImageEncoder:
        return super().train(False)

    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        p = next(self.parameters())
        cls = self.vision(pixel_values=pixel_values.to(device=p.device, dtype=p.dtype)).pooler_output
        return {"cls": cls, "proj": self.projection(cls)}

    @classmethod
    def from_pretrained(cls, provenance: ModelProvenance = CLIP_L14, device: str = "cuda",
                        dtype: torch.dtype = torch.float16, verify: bool = True) -> FrozenClipImageEncoder:
        from huggingface_hub import hf_hub_download
        from transformers import CLIPVisionModelWithProjection

        weights = hf_hub_download(provenance.name, "model.safetensors", revision=provenance.revision)
        if verify:
            provenance.verify(Path(weights))
        model = CLIPVisionModelWithProjection.from_pretrained(provenance.name, revision=provenance.revision)
        model = model.to(device=device, dtype=dtype)
        return cls(model.vision_model, model.visual_projection, provenance)

    def describe(self) -> dict[str, Any]:
        return {**self.provenance.as_record(), "outputs": {"cls": "pooler_output (post-LN CLS)",
                                                           "proj": "visual_projection(cls)"},
                "preprocess": f"short side {INPUT_SIZE} bicubic+antialias, centre crop, CLIP mean/std"}


class FrozenClipTextEncoder(nn.Module):
    """Wraps a CLIP text tower and its projection; frozen, always in eval mode."""

    def __init__(self, model: nn.Module, tokenizer: Any, provenance: ModelProvenance = CLIP_L14):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.provenance = provenance
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> FrozenClipTextEncoder:
        return super().train(False)

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 256) -> torch.Tensor:
        """Encode `texts` -> `[N, 768]` float32 `text_embeds` (projected, not L2-normalised)."""
        proj_dim = int(getattr(self.model.config, "projection_dim", 768))
        if not texts:
            return torch.empty((0, proj_dim), dtype=torch.float32)
        device = next(self.parameters()).device
        chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            emb = self.model(**enc).text_embeds
            chunks.append(emb.detach().float().cpu())
        return torch.cat(chunks, dim=0)

    @classmethod
    def from_pretrained(
        cls,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        verify: bool = True,
        provenance: ModelProvenance = CLIP_L14,
    ) -> FrozenClipTextEncoder:
        from huggingface_hub import hf_hub_download
        from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

        weights = hf_hub_download(
            provenance.name,
            "model.safetensors",
            revision=provenance.revision,
            local_files_only=True,
        )
        if verify:
            provenance.verify(Path(weights))
        tokenizer = CLIPTokenizerFast.from_pretrained(
            provenance.name,
            revision=provenance.revision,
            local_files_only=True,
        )
        model = CLIPTextModelWithProjection.from_pretrained(
            provenance.name,
            revision=provenance.revision,
            local_files_only=True,
        )
        model = model.to(device=device, dtype=dtype)
        return cls(model, tokenizer, provenance)

    def describe(self) -> dict[str, Any]:
        return {
            **self.provenance.as_record(),
            "outputs": {"text_embeds": "768-d projected text embedding (not L2-normalised)"},
            "max_length": 77,
        }


def load_clip_visual_projection(
    device: str | torch.device = "cpu",
    provenance: ModelProvenance = CLIP_L14,
    verify: bool = True,
) -> torch.Tensor:
    """Read only `visual_projection.weight` `[768, 1024]` from the cached CLIP safetensors."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    weights = hf_hub_download(
        provenance.name,
        "model.safetensors",
        revision=provenance.revision,
        local_files_only=True,
    )
    if verify:
        provenance.verify(Path(weights))
    with safe_open(weights, framework="pt", device="cpu") as fh:
        w = fh.get_tensor("visual_projection.weight").float()
    return w.to(device)
