"""Stage 2 N4-v2: Strictly Causal `C1-Person-GPT2` (Self-Trained Causal Visual Prefix Adapter + `distilgpt2`).

Replaces the scratch-trained BPE decoder (which exhibited grammar defects like "liquid shirt" and
"holding a small" when trained from random init on 1,169 captions) with a ClipCap-style strictly
causal visual prefix adapter (`tight 13% + causal_diff + ctx 2.5x + shift-invariant traj + COCO nearby`)
feeding 9 soft visual prefix tokens directly into pinned `distilgpt2` (Apache-2.0, `infra/lm_distilgpt2.py`).

Strict causality (AGENTS.md §3b.3):
  - Visual encoder uses `CausalEncoderBlock(..., is_causal=True)` over `[tight, diff, ctx, traj]`.
  - GPT-2 uses strictly causal triangular attention over `[visual_prefix (9 tokens), text_tokens]`.
  - Zero VLM on live path; zero pretrained weights loaded directly in this file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from online_lvc_pt.c1_person_model import CLARITY_LABELS, COCO_OBJ_LIST
from online_lvc_pt.infra.pose_vitpose import camera_invariant_pose_features
from online_lvc_pt.r1_model import (
    TRAJ_FEAT_DIM,
    camera_invariant_trajectory,
    causal_frame_diff,
)
from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm


@dataclass(frozen=True)
class C1PersonGPT2Config:
    clip_dim: int = 1024
    traj_dim: int = TRAJ_FEAT_DIM
    pose_dim: int = 0
    coco_dim: int = len(COCO_OBJ_LIST)
    d_vis: int = 384
    n_heads: int = 6
    enc_layers: int = 2
    lm_dim: int = 768
    dropout: float = 0.25
    unfreeze_top_blocks: int = 2
    max_new_tokens: int = 28

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CausalVisualPrefixAdapter(nn.Module):
    """Self-trained strictly causal visual encoder projecting person tubes -> `[B, L+1, lm_dim]` GPT-2 prefix."""

    def __init__(self, cfg: C1PersonGPT2Config) -> None:
        super().__init__()
        self.cfg = cfg
        vis_in = cfg.clip_dim * 3 + cfg.traj_dim + cfg.pose_dim
        self.vis_norm = nn.LayerNorm(vis_in)
        self.vis_proj = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(vis_in, cfg.d_vis),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.enc_blocks = nn.ModuleList(
            CausalEncoderBlock(dim=cfg.d_vis, num_heads=cfg.n_heads, dropout=cfg.dropout, use_rope=True, max_seq_len=32)
            for _ in range(cfg.enc_layers)
        )
        self.enc_norm = RMSNorm(cfg.d_vis)
        self.to_lm = nn.Sequential(
            nn.Linear(cfg.d_vis, cfg.lm_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.lm_dim, cfg.lm_dim),
            nn.LayerNorm(cfg.lm_dim),
        )
        self.coco_to_lm = nn.Sequential(
            nn.Linear(cfg.coco_dim, cfg.d_vis),
            nn.GELU(),
            nn.Linear(cfg.d_vis, cfg.lm_dim),
            nn.LayerNorm(cfg.lm_dim),
        )
        self.clarity_head = nn.Sequential(
            nn.Linear(cfg.d_vis, cfg.d_vis // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_vis // 2, len(CLARITY_LABELS)),
        )

    def forward(
        self,
        tight_cls: torch.Tensor,
        ctx_cls: torch.Tensor,
        traj: torch.Tensor,
        coco_vec: torch.Tensor,
        pose_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(prefix_embeds [B, L+1, lm_dim], clarity_logits [B, 3])` strictly causally."""
        tr_inv = camera_invariant_trajectory(traj)
        parts = [tight_cls, causal_frame_diff(tight_cls), ctx_cls, tr_inv]
        if self.cfg.pose_dim > 0:
            if pose_seq is None:
                raise ValueError("pose_seq is required when cfg.pose_dim > 0")
            p_feat = camera_invariant_pose_features(pose_seq) if pose_seq.shape[-1] == 51 else pose_seq
            parts.append(p_feat)
        vis_in = torch.cat(parts, dim=-1)
        h = self.vis_proj(self.vis_norm(vis_in))
        for blk in self.enc_blocks:
            h = blk(h, is_causal=True)
        h = self.enc_norm(h)
        clarity_logits = self.clarity_head(h[:, -1])
        vis_pref = self.to_lm(h)  # [B, L, lm_dim]
        coco_tok = self.coco_to_lm(coco_vec).unsqueeze(1)  # [B, 1, lm_dim]
        return torch.cat([vis_pref, coco_tok], dim=1), clarity_logits


class C1PersonGPT2Captioner(nn.Module):
    """Strictly causal multimodal visual prefix adapter + pinned `distilgpt2` decoder."""

    def __init__(self, cfg: C1PersonGPT2Config, lm: nn.Module) -> None:
        super().__init__()
        self.cfg = cfg
        self.adapter = CausalVisualPrefixAdapter(cfg)
        self.lm = lm

    def encode_prefix(
        self,
        tight_cls: torch.Tensor,
        ctx_cls: torch.Tensor,
        traj: torch.Tensor,
        coco_vec: torch.Tensor,
        pose_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.adapter(tight_cls, ctx_cls, traj, coco_vec, pose_seq=pose_seq)

    def sequence_nll(
        self,
        prefix_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        """Compute length-normalized per-sequence caption NLL `[B]` conditioned on `prefix_embeds`.

        `input_ids` starts with `<eos>` (acting as BOS for GPT-2) followed by caption tokens and `<eos>` end.
        """
        bsz, p_len, _ = prefix_embeds.shape
        tok_embeds = self.lm.transformer.wte(input_ids)
        inputs_embeds = torch.cat([prefix_embeds, tok_embeds], dim=1)
        pref_mask = torch.ones((bsz, p_len), dtype=attn_mask.dtype, device=attn_mask.device)
        full_mask = torch.cat([pref_mask, attn_mask], dim=1)

        out = self.lm(inputs_embeds=inputs_embeds, attention_mask=full_mask)
        # Logits at position `p_len .. p_len + T - 2` predict `input_ids[:, 1:]`
        shift_logits = out.logits[:, p_len : p_len + input_ids.shape[1] - 1, :].float()
        targets = input_ids[:, 1:]
        tgt_mask = attn_mask[:, 1:].bool()
        nll = nn.functional.cross_entropy(
            shift_logits.transpose(1, 2),
            targets,
            reduction="none",
            label_smoothing=label_smoothing,
        )
        return (nll * tgt_mask).sum(dim=1) / tgt_mask.sum(dim=1).clamp(min=1)

    @torch.no_grad()
    def generate_captions(
        self,
        prefix_embeds: torch.Tensor,
        tokenizer: Any,
        num_beams: int = 4,
        no_repeat_ngram_size: int = 3,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        """Generate crisp grammatical English captions conditioned on `prefix_embeds` (`[B, P, 768]`)."""
        bsz = prefix_embeds.shape[0]
        device = prefix_embeds.device
        eos_id = int(tokenizer.eos_token_id)
        bos_ids = torch.full((bsz, 1), eos_id, dtype=torch.long, device=device)
        bos_emb = self.lm.transformer.wte(bos_ids)
        inputs_embeds = torch.cat([prefix_embeds, bos_emb], dim=1)
        attn_mask = torch.ones((bsz, inputs_embeds.shape[1]), dtype=torch.long, device=device)

        gen_ids = self.lm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens or self.cfg.max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=1.15,
            pad_token_id=eos_id,
            eos_token_id=eos_id,
        )
        raw = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        out: list[str] = []
        for s in raw:
            clean = " ".join(s.split()).strip()
            if clean and clean[-1] not in ".!?":
                # Trim incomplete trailing fragment only if sentence already has a period
                if "." in clean:
                    clean = clean[: clean.rfind(".") + 1].strip()
                else:
                    clean = clean + "."
            out.append(clean)
        return out
