"""Unified loader for C1-Person caption checkpoints (`A_gru`, `B_transformer`, `C_gpt2`, `qwen25_05b`, `legacy_v3`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Captioner, C1PersonGPT2Config
from online_lvc_pt.c1_person_model import COCO_OBJ_LIST
from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.c1_person_scratch import (
    BPECaptionTokenizer,
    GRUPersonCaptioner,
    TransformerPersonCaptioner,
)
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.lm_qwen25 import load_qwen25_05b_backbone


@dataclass
class LoadedC1Person:
    """Normalized representation of any loaded C1-Person checkpoint."""

    name: str
    arch: str
    model: nn.Module
    tokenizer: Any
    norm_stats: dict[str, torch.Tensor | None]
    pose_dim: int
    coco_dim: int
    use_ctx: bool
    is_scratch: bool
    supports_fast_beam: bool


def _to_stat_tensor(value: Any, device: str) -> torch.Tensor | None:
    if value is None:
        return None
    return torch.tensor(np.asarray(value, dtype=np.float32).reshape(1, 1, -1), device=device)


def load_c1_person_checkpoint(
    ckpt_path: Path | str,
    device: str = "cpu",
    *,
    verify_provenance: bool = True,
) -> LoadedC1Person:
    """Load any supported C1-Person checkpoint onto `device` in `eval()` mode."""
    path = Path(ckpt_path)
    ck = torch.load(path, map_location="cpu", weights_only=False)

    # 1. Stage-1 / refined scratch architectures (`A_gru`, `B_transformer`) or `C_gpt2_*`
    if "arch" in ck and "state_dict_trainable" in ck and "settings" in ck:
        arch = str(ck["arch"])
        mk = dict(ck["settings"]["model_kwargs"])
        st_src = ck["norm_stats"]
        pose_dim = int(mk.get("pose_dim", 93))
        coco_dim = int(mk.get("coco_dim", len(COCO_OBJ_LIST)))
        use_ctx = bool(mk.get("use_ctx", True))
        if arch in ("A_gru", "B_transformer"):
            tok: Any = BPECaptionTokenizer.from_dict(ck["tokenizer"])
            cls = GRUPersonCaptioner if arch == "A_gru" else TransformerPersonCaptioner
            model: nn.Module = cls(vocab_size=len(tok), **mk).to(device)
            model.load_state_dict(ck["state_dict_trainable"])
            model.eval()
            return LoadedC1Person(
                name=path.stem,
                arch=arch,
                model=model,
                tokenizer=tok,
                norm_stats={
                    "tight_mean": _to_stat_tensor(st_src["tight_mean"], device),
                    "tight_std": _to_stat_tensor(st_src["tight_std"], device),
                    "ctx_mean": _to_stat_tensor(st_src["ctx_mean"], device),
                    "ctx_std": _to_stat_tensor(st_src["ctx_std"], device),
                    "pose_mean": _to_stat_tensor(st_src.get("pose_mean"), device),
                    "pose_std": _to_stat_tensor(st_src.get("pose_std"), device),
                },
                pose_dim=pose_dim,
                coco_dim=coco_dim,
                use_ctx=use_ctx,
                is_scratch=True,
                supports_fast_beam=False,
            )
        if arch in ("C_gpt2_top2", "C_gpt2_all6"):
            unfreeze = 2 if arch == "C_gpt2_top2" else 6
            lm, tok, _ = load_distilgpt2_backbone(
                device=device, verify=verify_provenance, unfreeze_top_blocks=unfreeze
            )
            model = CausalPersonPrefixLM(lm, **mk).to(device)
            sd = model.state_dict()
            for k, v in ck["state_dict_trainable"].items():
                sd[k] = v.to(device)
            model.load_state_dict(sd)
            model.eval()
            return LoadedC1Person(
                name=path.stem,
                arch=arch,
                model=model,
                tokenizer=tok,
                norm_stats={
                    "tight_mean": _to_stat_tensor(st_src["tight_mean"], device),
                    "tight_std": _to_stat_tensor(st_src["tight_std"], device),
                    "ctx_mean": _to_stat_tensor(st_src["ctx_mean"], device),
                    "ctx_std": _to_stat_tensor(st_src["ctx_std"], device),
                    "pose_mean": _to_stat_tensor(st_src.get("pose_mean"), device),
                    "pose_std": _to_stat_tensor(st_src.get("pose_std"), device),
                },
                pose_dim=pose_dim,
                coco_dim=coco_dim,
                use_ctx=use_ctx,
                is_scratch=False,
                supports_fast_beam=True,
            )
        raise ValueError(f"Unsupported arch={arch!r} in {path}")

    # 2. v5/v6 DistilGPT-2 or Qwen2.5-0.5B (`backbone_tag` + `norm_stats`)
    if "backbone_tag" in ck and "norm_stats" in ck:
        btag = str(ck["backbone_tag"])
        if btag == "qwen25_05b":
            lm, tok, _ = load_qwen25_05b_backbone(
                device=device, verify=verify_provenance, unfreeze_top_blocks=4
            )
            supports_fast = False
        else:
            lm, tok, _ = load_distilgpt2_backbone(
                device=device, verify=verify_provenance, unfreeze_top_blocks=2
            )
            supports_fast = True
        mk = dict(ck.get("model_kwargs") or {})
        model = CausalPersonPrefixLM(lm, d_vis=384, n_heads=6, enc_layers=2, pose_dim=93, **mk).to(device)
        sd = model.state_dict()
        for k, v in ck["state_dict_trainable"].items():
            sd[k] = v.to(device)
        model.load_state_dict(sd)
        model.eval()
        st_src = ck["norm_stats"]
        return LoadedC1Person(
            name=path.stem,
            arch=btag,
            model=model,
            tokenizer=tok,
            norm_stats={
                "tight_mean": _to_stat_tensor(st_src["tight_mean"], device),
                "tight_std": _to_stat_tensor(st_src["tight_std"], device),
                "ctx_mean": _to_stat_tensor(st_src["ctx_mean"], device),
                "ctx_std": _to_stat_tensor(st_src["ctx_std"], device),
                "pose_mean": _to_stat_tensor(st_src.get("pose_mean"), device),
                "pose_std": _to_stat_tensor(st_src.get("pose_std"), device),
            },
            pose_dim=int(mk.get("pose_dim", 93)),
            coco_dim=len(COCO_OBJ_LIST),
            use_ctx=bool(getattr(model, "use_ctx", True)),
            is_scratch=False,
            supports_fast_beam=supports_fast,
        )

    # 3. Legacy v3 (`C1PersonGPT2Captioner`)
    c1_cfg = C1PersonGPT2Config(**ck["config"])
    lm, tok, _ = load_distilgpt2_backbone(
        device=device, verify=verify_provenance, unfreeze_top_blocks=c1_cfg.unfreeze_top_blocks
    )
    model = C1PersonGPT2Captioner(lm, c1_cfg).to(device)
    sd = model.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        sd[k] = v.to(device)
    model.load_state_dict(sd)
    model.eval()
    return LoadedC1Person(
        name=path.stem,
        arch="legacy_v3",
        model=model,
        tokenizer=tok,
        norm_stats={
            "tight_mean": _to_stat_tensor(ck["tight_mean"], device),
            "tight_std": _to_stat_tensor(ck["tight_std"], device),
            "ctx_mean": _to_stat_tensor(ck["ctx_mean"], device),
            "ctx_std": _to_stat_tensor(ck["ctx_std"], device),
            "pose_mean": _to_stat_tensor(ck.get("pose_mean"), device),
            "pose_std": _to_stat_tensor(ck.get("pose_std"), device),
        },
        pose_dim=int(c1_cfg.pose_dim),
        coco_dim=int(c1_cfg.coco_dim),
        use_ctx=True,
        is_scratch=False,
        supports_fast_beam=False,
    )
