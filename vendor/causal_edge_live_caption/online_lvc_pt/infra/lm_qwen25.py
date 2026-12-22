"""Pinned pretrained `Qwen/Qwen2.5-0.5B` (Apache-2.0, 494M) text-only LM decoder infrastructure (AGENTS.md §3b.1).

Strictly localized inside `online_lvc_pt/infra/` with pinned commit revision + SHA-256 verification.
Text-only causal language model (`0` vision/video pretraining, `0` VLM weights on live path, `Apache-2.0`).
Paired with our self-trained causal temporal visual prefix adapter (`C1PersonQwen25Adapter`) to eliminate
DistilGPT-2's 2019 template rigidity while fitting comfortably inside RTX 4060 8 GB VRAM (`~0.99 GB` FP16/BF16).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from online_lvc_pt.infra.provenance import ModelProvenance

QWEN25_05B_PROV = ModelProvenance(
    name="Qwen/Qwen2.5-0.5B",
    source="https://huggingface.co/Qwen/Qwen2.5-0.5B",
    revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
    license="Apache-2.0 (https://huggingface.co/Qwen/Qwen2.5-0.5B)",
    weights_sha256="88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
    pretrain_data="Qwen2.5 text-only multilingual corpus (text-only causal LM, zero video/image pretraining)",
)


def load_qwen25_05b_backbone(
    device: str = "cuda",
    dtype: torch.dtype | None = None,
    verify: bool = True,
    unfreeze_top_blocks: int = 4,
) -> tuple[Any, Any, ModelProvenance]:
    """Load pinned `Qwen/Qwen2.5-0.5B` text-only causal LM, freezing bottom transformer layers."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    weights_path = hf_hub_download(
        QWEN25_05B_PROV.name,
        "model.safetensors",
        revision=QWEN25_05B_PROV.revision,
    )
    if verify:
        QWEN25_05B_PROV.verify(Path(weights_path))

    tokenizer = AutoTokenizer.from_pretrained(QWEN25_05B_PROV.name, revision=QWEN25_05B_PROV.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_dt = dtype if dtype is not None else (torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32)
    lm = AutoModelForCausalLM.from_pretrained(
        QWEN25_05B_PROV.name,
        revision=QWEN25_05B_PROV.revision,
        dtype=load_dt,
    )
    for p in lm.parameters():
        p.requires_grad = False
    layers = lm.model.layers
    n_layers = len(layers)
    if unfreeze_top_blocks > 0:
        for blk in layers[max(0, n_layers - unfreeze_top_blocks) :]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in lm.model.norm.parameters():
            p.requires_grad = True

    lm = lm.to(device)
    return lm, tokenizer, QWEN25_05B_PROV
