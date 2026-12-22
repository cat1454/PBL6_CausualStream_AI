"""Strictly Causal Per-Person Captioner (`C1-Person-Qwen2.5-0.5B` & Unified Prefix LM Adapter).

Reuses our self-trained strictly causal RoPE temporal visual encoder (`tight CLIP + Δtight + ctx CLIP +
camera-invariant 93-d ViTPose+ Small + shift-invariant 12-d trajectory + nearby 15-d COCO`) + `Clarity Head`,
and projects visual memory into any Hugging Face text-only causal LM (`Qwen/Qwen2.5-0.5B` 896-d or
`distilgpt2` 768-d). Strictly causal (`max_causality_diff < 1e-5`), `0` VLM on live path, `0%` AGPL.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from online_lvc_pt.c1_person_model import CLARITY_LABELS, COCO_OBJ_LIST
from online_lvc_pt.r1_model import (
    TRAJ_FEAT_DIM,
    camera_invariant_trajectory,
    causal_frame_diff,
)
from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm


class CausalPersonPrefixLM(nn.Module):
    """Self-trained strictly causal visual encoder + prefix projector onto a text-only Causal LM backbone."""

    def __init__(
        self,
        lm_backbone: Any,
        *,
        clip_dim: int = 1024,
        traj_dim: int = TRAJ_FEAT_DIM,
        pose_dim: int = 93,
        coco_dim: int = len(COCO_OBJ_LIST),
        d_vis: int = 384,
        n_heads: int = 6,
        enc_layers: int = 2,
        dropout: float = 0.25,
        use_ctx: bool = True,
        use_scene: bool = False,
        scene_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.lm = lm_backbone
        self.lm_dim = int(lm_backbone.config.hidden_size)
        self.pose_dim = int(pose_dim)
        self.use_ctx = bool(use_ctx)
        vis_in = clip_dim * (3 if self.use_ctx else 2) + traj_dim + pose_dim

        self.vis_norm = nn.LayerNorm(vis_in)
        self.vis_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(vis_in, d_vis),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.enc_blocks = nn.ModuleList(
            CausalEncoderBlock(dim=d_vis, num_heads=n_heads, dropout=dropout, use_rope=True, max_seq_len=32)
            for _ in range(enc_layers)
        )
        self.enc_norm = RMSNorm(d_vis)
        self.coco_proj = nn.Sequential(
            nn.Linear(coco_dim, d_vis),
            nn.GELU(),
            nn.Linear(d_vis, d_vis),
            RMSNorm(d_vis),
        )
        self.to_lm = nn.Sequential(
            nn.Linear(d_vis, self.lm_dim),
            nn.GELU(),
            nn.Linear(self.lm_dim, self.lm_dim),
            nn.LayerNorm(self.lm_dim),
        )
        self.clarity_head = nn.Sequential(
            nn.Linear(d_vis, d_vis // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_vis // 2, len(CLARITY_LABELS)),
        )
        # built last, so the other weights start the same with and without the scene branch
        self.clip_dim, self.use_scene, self.scene_dropout = int(clip_dim), bool(use_scene), float(scene_dropout)
        if self.use_scene:
            self.scene_proj = nn.Sequential(
                nn.LayerNorm(clip_dim),
                nn.Dropout(dropout),
                nn.Linear(clip_dim, d_vis),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.scene_gate = nn.Parameter(torch.zeros(1))

    def scene_term(self, scene_cls: torch.Tensor) -> torch.Tensor:
        """Gated whole-frame input `[B, L, d_vis]`; zero where a step has no scene. Each step sees only its own frame."""
        seen = (scene_cls != 0).any(dim=-1, keepdim=True)
        if self.training and self.scene_dropout > 0:
            seen = seen & (torch.rand(scene_cls.shape[0], 1, 1, device=scene_cls.device) >= self.scene_dropout)
        return torch.tanh(self.scene_gate) * self.scene_proj(scene_cls) * seen

    def encode_prefix(
        self,
        tight_cls: torch.Tensor,
        ctx_cls: torch.Tensor,
        traj: torch.Tensor,
        coco_vec: torch.Tensor,
        pose_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal visual prefix `[B, L+1, lm_dim]` and clarity logits `[B, 3]`.

        With `use_scene`, `ctx_cls` may carry the whole-frame feature after the crop feature (`[B, L, 2 * clip_dim]`), so every
        caller that passes five arrays keeps working; a plain `[B, L, clip_dim]` means no scene.
        """
        scene_cls = None
        if self.use_scene and ctx_cls.shape[-1] == 2 * self.clip_dim:
            ctx_cls, scene_cls = ctx_cls.split(self.clip_dim, dim=-1)
        tr_inv = camera_invariant_trajectory(traj)
        parts = [tight_cls, causal_frame_diff(tight_cls)]
        if self.use_ctx:
            parts.append(ctx_cls)
        parts.append(tr_inv)
        if self.pose_dim > 0:
            if pose_feat is None:
                pose_feat = torch.zeros(
                    (tight_cls.shape[0], tight_cls.shape[1], self.pose_dim),
                    device=tight_cls.device,
                    dtype=tight_cls.dtype,
                )
            parts.append(pose_feat)
        h = self.vis_proj(self.vis_norm(torch.cat(parts, dim=-1)))
        if scene_cls is not None:
            h = h + self.scene_term(scene_cls)
        for blk in self.enc_blocks:
            h = blk(h, is_causal=True)
        h = self.enc_norm(h)
        clarity_logits = self.clarity_head(h[:, -1])
        coco_tok = self.coco_proj(coco_vec).unsqueeze(1)
        prefix = self.to_lm(torch.cat([h, coco_tok], dim=1))
        return prefix, clarity_logits

    def sequence_nll(
        self,
        prefix: torch.Tensor,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        label_smoothing: float = 0.05,
    ) -> torch.Tensor:
        """Per-sample caption NLL `[B]` conditioned on causal visual prefix embeddings."""
        bsz, plen, _ = prefix.shape
        tok_emb_layer = self.lm.get_input_embeddings()
        lm_dtype = tok_emb_layer.weight.dtype
        txt_emb = tok_emb_layer(input_ids)
        inp_emb = torch.cat([prefix.to(lm_dtype), txt_emb], dim=1)
        pref_mask = torch.ones((bsz, plen), device=input_ids.device, dtype=attn_mask.dtype)
        full_mask = torch.cat([pref_mask, attn_mask], dim=1)

        out = self.lm(inputs_embeds=inp_emb, attention_mask=full_mask, use_cache=False)
        # Predict token[0..T-1] from positions [plen-1 .. plen+T-2]
        logits = out.logits[:, plen - 1 : plen - 1 + input_ids.shape[1], :].float()
        nll = nn.functional.cross_entropy(
            logits.transpose(1, 2),
            input_ids,
            reduction="none",
            label_smoothing=label_smoothing,
        )
        m = attn_mask.float()
        return (nll * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    @torch.no_grad()
    def generate_captions(
        self,
        prefix: torch.Tensor,
        tokenizer: Any,
        *,
        num_beams: int = 2,
        max_new_tokens: int = 32,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 3,
    ) -> list[str]:
        """Strictly causal prefix-conditioned autoregressive generation with KV cache."""
        bsz, plen, _ = prefix.shape
        lm_dtype = self.lm.get_input_embeddings().weight.dtype
        pref_mask = torch.ones((bsz, plen), device=prefix.device, dtype=torch.long)
        gen_ids = self.lm.generate(
            inputs_embeds=prefix.to(lm_dtype),
            attention_mask=pref_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        outs: list[str] = []
        for row in gen_ids:
            txt = tokenizer.decode(row, skip_special_tokens=True).strip()
            txt = " ".join(txt.split())
            if "." in txt:
                txt = txt.split(".", 1)[0].strip() + "."
            outs.append(txt)
        return outs
