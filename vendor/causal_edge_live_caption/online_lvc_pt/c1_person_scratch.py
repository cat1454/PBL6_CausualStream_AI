"""From-scratch per-person caption models A (GRU + Bahdanau attention) and B (RoPE encoder + Transformer decoder).

Zero pretrained weights. Exposes the exact `CausalPersonPrefixLM` interface (`encode_prefix`, `sequence_nll`,
`generate_captions`) so `_eval_split`, `_verify_causality`, and `generate` work unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from online_lvc_pt.c1_decoding import banned_ngram_tokens
from online_lvc_pt.c1_person_model import CLARITY_LABELS, COCO_OBJ_LIST
from online_lvc_pt.r1_model import (
    TRAJ_FEAT_DIM,
    camera_invariant_trajectory,
    causal_frame_diff,
)
from online_lvc_v2.bpe import BOS_ID, EOS_ID, PAD_ID, UNK_ID, PureBPETokenizer
from online_lvc_v2.layers import CausalEncoderBlock, RMSNorm

NEVER_GEN_IDS: tuple[int, ...] = (PAD_ID, BOS_ID, UNK_ID)
_HYPHEN_RE = re.compile(r"(?<=[a-z0-9])\s*-\s*(?=[a-z0-9])")
_APOS_RE = re.compile(r"(?<=[a-z0-9])\s*'\s*(?=(?:s|t|d|m|re|ve|ll|clock|n|roll)\b)")


class BPECaptionTokenizer:
    """Adapter around `PureBPETokenizer` with HF-like batch encoding and hyphen/apostrophe decode fixes."""

    def __init__(self, bpe: PureBPETokenizer) -> None:
        self.bpe = bpe
        self.pad_id = self.pad_token_id = PAD_ID
        self.bos_id = self.bos_token_id = BOS_ID
        self.eos_id = self.eos_token_id = EOS_ID
        self.unk_id = self.unk_token_id = UNK_ID

    @property
    def vocab_size(self) -> int:
        return self.bpe.size

    def __len__(self) -> int:
        return self.bpe.size

    @classmethod
    def fit(cls, captions: Iterable[str], vocab_size: int = 2048, min_pair_freq: int = 2) -> BPECaptionTokenizer:
        return cls(PureBPETokenizer.fit(captions, vocab_size=vocab_size, min_pair_freq=min_pair_freq))

    def encode_batch(self, captions: list[str], max_len: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode captions into `(ids, mask)` ending with EOS, WITHOUT BOS, right-padded with PAD."""
        cap_lim = max(0, int(max_len) - 1)
        seqs = [self.bpe.encode_raw(c)[:cap_lim] + [self.eos_id] for c in captions]
        width = max((len(s) for s in seqs), default=1)
        ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return ids, mask

    def decode(self, ids: Iterable[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        """Decode token ids and repair hyphen/apostrophe spacing introduced by `PureBPETokenizer`."""
        _ = skip_special_tokens
        seq = ids.tolist() if isinstance(ids, torch.Tensor) else ids
        text = _HYPHEN_RE.sub("-", self.bpe.decode(seq))
        return _APOS_RE.sub("'", text)

    def to_dict(self) -> dict[str, Any]:
        return self.bpe.to_dict()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BPECaptionTokenizer:
        return cls(PureBPETokenizer.from_dict(data))


@dataclass
class _BeamState:
    tokens: list[int]
    score: float
    slot: int


def _apply_step_penalties(
    logits: torch.Tensor, histories: list[list[int]], repetition_penalty: float, no_repeat_ngram_size: int
) -> torch.Tensor:
    """Hugging Face beam-search order: log-softmax first, then repetition penalty and bans, no renormalisation."""
    scores = F.log_softmax(logits.float(), dim=-1)
    for i, hist in enumerate(histories):
        if hist and repetition_penalty != 1.0:
            seen = torch.tensor(sorted(set(hist)), dtype=torch.long, device=scores.device)
            vals = scores[i, seen]
            scores[i, seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
        banned = banned_ngram_tokens(hist, no_repeat_ngram_size) if no_repeat_ngram_size > 0 else ()
        if banned:
            scores[i, list(banned)] = float("-inf")
    scores[:, list(NEVER_GEN_IDS)] = float("-inf")
    return scores


def _expand_row(
    beams: list[_BeamState], top_vals: list[list[float]], top_ids: list[list[int]], finished: list[tuple[list[int], float]],
    *, num_beams: int, eos_id: int, is_last_step: bool, base_slot: int, length_penalty: float = 1.0,
) -> list[_BeamState]:
    """One step for one row, as `transformers` 5.2.0 `_beam_search` (early_stopping=False).

    `finished` keeps the best `num_beams` hypotheses, best first; an empty result means the row is done.
    """
    cands = [
        (b.score + lp, bi, tid)
        for bi, b in enumerate(beams)
        for lp, tid in zip(top_vals[bi], top_ids[bi], strict=True)
        if lp != float("-inf")
    ]
    cands.sort(key=lambda x: x[0], reverse=True)
    gen_len = len(beams[0].tokens)  # generated tokens including the one added now (tokens[0] is bos)
    denom = gen_len if length_penalty == 1.0 else float(gen_len) ** float(length_penalty)
    nxt: list[_BeamState] = []
    for rank, (sc, bi, tid) in enumerate(cands[: 2 * num_beams]):
        tokens = beams[bi].tokens + [tid]
        if tid == eos_id or is_last_step:
            if rank < num_beams:  # lower-ranked stops are dropped, not kept as hypotheses
                finished.append((tokens, sc / denom))
        elif len(nxt) < num_beams:
            nxt.append(_BeamState(tokens, sc, base_slot + bi))
    finished.sort(key=lambda x: x[1], reverse=True)
    del finished[num_beams:]
    if len(finished) == num_beams and nxt and (num_beams == 1 or nxt[0].score / denom <= finished[-1][1]):
        return []
    return nxt


@torch.no_grad()
def batched_beam_search(
    model: _ScratchPersonBase,
    memory: torch.Tensor,
    *,
    num_beams: int = 2,
    max_steps: int = 48,
    repetition_penalty: float = 1.15,
    no_repeat_ngram_size: int = 3,
    length_penalty: float = 1.0,
    bos_id: int = BOS_ID,
    eos_id: int = EOS_ID,
) -> list[list[int]]:
    """Beam search with the same outputs as Hugging Face `generate`, for A (recurrent state) and B (prefix recompute).

    `num_beams=1` is greedy decoding on the same penalised log-probabilities.
    """
    if num_beams < 1:
        raise ValueError(f"num_beams must be >= 1, got {num_beams}")
    bsz, device = memory.shape[0], memory.device
    pool = model.init_decode_state(memory)
    active: list[list[_BeamState]] = [[_BeamState([bos_id], 0.0, r)] for r in range(bsz)]
    finished: list[list[tuple[list[int], float]]] = [[] for _ in range(bsz)]
    for step in range(max_steps):
        flat = [b for beams in active for b in beams]
        if not flat:
            break
        row_t = torch.tensor([r for r in range(bsz) for _ in active[r]], dtype=torch.long, device=device)
        tok_t = torch.tensor([b.tokens for b in flat], dtype=torch.long, device=device)
        slot_t = torch.tensor([b.slot for b in flat], dtype=torch.long, device=device)
        logits, pool = model.decode_step(tok_t, memory[row_t], model.select_decode_state(pool, slot_t))
        lp = _apply_step_penalties(logits, [b.tokens[1:] for b in flat], repetition_penalty, no_repeat_ngram_size)
        vals, ids = torch.topk(lp, k=min(lp.shape[-1], 2 * num_beams), dim=-1)
        vals_l, ids_l = vals.tolist(), ids.tolist()
        off = 0
        for r in range(bsz):
            cnt = len(active[r])
            if cnt:
                active[r] = _expand_row(
                    active[r], vals_l[off : off + cnt], ids_l[off : off + cnt], finished[r],
                    num_beams=num_beams, eos_id=eos_id, is_last_step=step == max_steps - 1, base_slot=off,
                    length_penalty=length_penalty,
                )
                off += cnt
    return [fin[0][0] if fin else [bos_id] for fin in finished]


def _postprocess_caption(text: str) -> str:
    txt = " ".join(text.strip().split())
    if "." in txt:
        txt = txt.split(".", 1)[0].strip() + "."
    return "a person." if not txt or txt == "." else txt


def _gru_float32(gru: nn.GRU, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a GRU in float32 outside autocast: cuDNN needs input, hidden state and weights in one dtype."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return gru(x.float(), None if h is None else h.float())


class _ScratchPersonBase(nn.Module):
    """Shared visual input projection, clarity head, sequence NLL, and batched beam generation."""

    def __init__(
        self, *, clip_dim: int = 1024, traj_dim: int = TRAJ_FEAT_DIM, pose_dim: int = 93,
        coco_dim: int = len(COCO_OBJ_LIST), d_vis: int = 384, mem_dim: int = 384, dropout: float = 0.25,
        word_dropout: float = 0.0, use_ctx: bool = True,
    ) -> None:
        super().__init__()
        self.clip_dim, self.pose_dim = int(clip_dim), int(pose_dim)
        self.d_vis, self.mem_dim = int(d_vis), int(mem_dim)
        self.word_dropout = float(word_dropout)
        self.use_ctx = bool(use_ctx)
        clip_mult = 3 if self.use_ctx else 2
        vis_in = self.clip_dim * clip_mult + int(traj_dim) + self.pose_dim
        self.vis_norm = nn.LayerNorm(vis_in)
        self.vis_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(vis_in, d_vis), nn.GELU(), nn.Dropout(dropout))
        self.coco_proj = nn.Sequential(nn.Linear(coco_dim, d_vis), nn.GELU(), nn.Linear(d_vis, mem_dim), RMSNorm(mem_dim))
        self.clarity_head = nn.Sequential(
            nn.Linear(mem_dim, mem_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(mem_dim // 2, len(CLARITY_LABELS))
        )

    def _project_visual(
        self, tight_cls: torch.Tensor, ctx_cls: torch.Tensor, traj: torch.Tensor, pose_feat: torch.Tensor | None
    ) -> torch.Tensor:
        parts = [tight_cls, causal_frame_diff(tight_cls)]
        if self.use_ctx:
            parts.append(ctx_cls)
        parts.append(camera_invariant_trajectory(traj))
        if self.pose_dim > 0:
            if pose_feat is None:
                pose_feat = torch.zeros(
                    (tight_cls.shape[0], tight_cls.shape[1], self.pose_dim), device=tight_cls.device, dtype=tight_cls.dtype
                )
            parts.append(pose_feat)
        return self.vis_proj(self.vis_norm(torch.cat(parts, dim=-1)))

    def decode_logits(self, dec_in: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def init_decode_state(self, memory: torch.Tensor) -> Any:
        return None

    def select_decode_state(self, state: Any, indices: torch.Tensor) -> Any:
        return None

    def decode_step(self, tokens: torch.Tensor, memory: torch.Tensor, state: Any) -> tuple[torch.Tensor, Any]:
        raise NotImplementedError

    def sequence_nll(
        self, memory: torch.Tensor, input_ids: torch.Tensor, attn_mask: torch.Tensor, label_smoothing: float = 0.05
    ) -> torch.Tensor:
        """Per-sample mean NLL `[B]` over real tokens; `input_ids` has no BOS and ends with EOS."""
        bos = torch.full((input_ids.shape[0], 1), BOS_ID, dtype=torch.long, device=input_ids.device)
        dec_in = torch.cat([bos, input_ids[:, :-1]], dim=1)
        if self.training and self.word_dropout > 0.0:
            drop = (torch.rand(dec_in.shape, device=dec_in.device) < self.word_dropout) & (dec_in != BOS_ID) & (dec_in != PAD_ID)
            dec_in = torch.where(drop, UNK_ID, dec_in)
        logits = self.decode_logits(dec_in, memory).float()
        nll = F.cross_entropy(logits.transpose(1, 2), input_ids, reduction="none", label_smoothing=label_smoothing)
        m = attn_mask.float()
        return (nll * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    @torch.no_grad()
    def generate_captions(
        self, memory: torch.Tensor, tokenizer: Any, *, num_beams: int = 2,
        max_new_tokens: int = 32, repetition_penalty: float = 1.15, no_repeat_ngram_size: int = 3,
        length_penalty: float = 1.0,
    ) -> list[str]:
        seqs = batched_beam_search(
            self, memory, num_beams=num_beams, max_steps=max(int(max_new_tokens), 48),
            repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            bos_id=int(getattr(tokenizer, "bos_token_id", BOS_ID)),
            eos_id=int(getattr(tokenizer, "eos_token_id", EOS_ID)),
        )
        return [_postprocess_caption(tokenizer.decode(seq, skip_special_tokens=True)) for seq in seqs]


class TransformerPersonCaptioner(_ScratchPersonBase):
    """Model B: 2-layer RoPE causal encoder + 4-layer pre-norm Transformer decoder with tied embeddings."""

    def __init__(
        self, *, vocab_size: int = 2048, clip_dim: int = 1024, traj_dim: int = TRAJ_FEAT_DIM,
        pose_dim: int = 93, coco_dim: int = len(COCO_OBJ_LIST), d_vis: int = 384, n_heads: int = 6,
        enc_layers: int = 2, dec_layers: int = 4, ffn_dim: int = 1536, dropout: float = 0.25,
        dec_dropout: float = 0.2, max_seq_len: int = 96, word_dropout: float = 0.0, use_ctx: bool = True,
    ) -> None:
        super().__init__(
            clip_dim=clip_dim, traj_dim=traj_dim, pose_dim=pose_dim,
            coco_dim=coco_dim, d_vis=d_vis, mem_dim=d_vis, dropout=dropout,
            word_dropout=word_dropout, use_ctx=use_ctx,
        )
        self.enc_blocks = nn.ModuleList(
            CausalEncoderBlock(dim=d_vis, num_heads=n_heads, dropout=dropout, use_rope=True, max_seq_len=32)
            for _ in range(enc_layers)
        )
        self.enc_norm = RMSNorm(d_vis)
        self.tok_emb = nn.Embedding(vocab_size, d_vis, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_seq_len, d_vis)
        layer = nn.TransformerDecoderLayer(d_vis, n_heads, ffn_dim, dec_dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, dec_layers)
        self.dec_norm = nn.LayerNorm(d_vis)
        self.lm_head = nn.Linear(d_vis, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, std=d_vis**-0.5)
        with torch.no_grad():
            self.tok_emb.weight[PAD_ID].zero_()

    def encode_prefix(
        self, tight_cls: torch.Tensor, ctx_cls: torch.Tensor, traj: torch.Tensor,
        coco_vec: torch.Tensor, pose_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._project_visual(tight_cls, ctx_cls, traj, pose_feat)
        for blk in self.enc_blocks:
            h = blk(h, is_causal=True)
        h = self.enc_norm(h)
        return torch.cat([h, self.coco_proj(coco_vec).unsqueeze(1)], dim=1), self.clarity_head(h[:, -1])

    def decode_logits(self, dec_in: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        n = dec_in.shape[1]
        x = self.tok_emb(dec_in) + self.pos_emb(torch.arange(n, device=dec_in.device))
        causal = torch.triu(torch.ones((n, n), dtype=torch.bool, device=dec_in.device), diagonal=1)
        return self.lm_head(self.dec_norm(self.decoder(x, memory, tgt_mask=causal)))

    def decode_step(self, tokens: torch.Tensor, memory: torch.Tensor, state: Any) -> tuple[torch.Tensor, Any]:
        _ = state
        return self.decode_logits(tokens, memory)[:, -1].float(), None


class GRUPersonCaptioner(_ScratchPersonBase):
    """Model A: 2-layer causal GRU encoder + 2-layer GRU decoder with Bahdanau attention fed to next step."""

    def __init__(
        self, *, vocab_size: int = 2048, clip_dim: int = 1024, traj_dim: int = TRAJ_FEAT_DIM,
        pose_dim: int = 93, coco_dim: int = len(COCO_OBJ_LIST), d_vis: int = 384, enc_hidden: int = 576,
        enc_layers: int = 2, dec_hidden: int = 768, dec_layers: int = 2, attn_dim: int = 384,
        dropout: float = 0.25, dec_dropout: float = 0.2, word_dropout: float = 0.0, use_ctx: bool = True,
    ) -> None:
        super().__init__(
            clip_dim=clip_dim, traj_dim=traj_dim, pose_dim=pose_dim,
            coco_dim=coco_dim, d_vis=d_vis, mem_dim=enc_hidden, dropout=dropout,
            word_dropout=word_dropout, use_ctx=use_ctx,
        )
        self.dec_hidden, self.dec_layers = int(dec_hidden), int(dec_layers)
        e_drop = dropout if enc_layers > 1 else 0.0
        self.enc_gru = nn.GRU(d_vis, enc_hidden, num_layers=enc_layers, batch_first=True, dropout=e_drop)
        self.enc_norm = RMSNorm(enc_hidden)
        self.tok_emb = nn.Embedding(vocab_size, d_vis, padding_idx=PAD_ID)
        self.dec_drop = nn.Dropout(dec_dropout)
        self.dec_init = nn.Linear(enc_hidden, dec_layers * dec_hidden)
        d_drop = dec_dropout if dec_layers > 1 else 0.0
        self.dec_gru = nn.GRU(d_vis + enc_hidden, dec_hidden, num_layers=dec_layers, batch_first=True, dropout=d_drop)
        self.attn_mem = nn.Linear(enc_hidden, attn_dim, bias=False)
        self.attn_q = nn.Linear(dec_hidden, attn_dim, bias=False)
        self.attn_v = nn.Linear(attn_dim, 1, bias=False)
        self.out_proj = nn.Linear(dec_hidden + enc_hidden, d_vis)
        self.dec_norm = nn.LayerNorm(d_vis)
        self.lm_head = nn.Linear(d_vis, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, std=d_vis**-0.5)
        with torch.no_grad():
            self.tok_emb.weight[PAD_ID].zero_()

    def encode_prefix(
        self, tight_cls: torch.Tensor, ctx_cls: torch.Tensor, traj: torch.Tensor,
        coco_vec: torch.Tensor, pose_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = _gru_float32(self.enc_gru, self._project_visual(tight_cls, ctx_cls, traj, pose_feat))
        h = self.enc_norm(h)
        return torch.cat([h, self.coco_proj(coco_vec).unsqueeze(1)], dim=1), self.clarity_head(h[:, -1])

    def init_decode_state(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = memory.shape[0]
        h0 = torch.tanh(self.dec_init(memory[:, -2])).view(bsz, self.dec_layers, self.dec_hidden).transpose(0, 1).contiguous()
        ctx0 = torch.zeros((bsz, self.mem_dim), device=memory.device, dtype=memory.dtype)
        return h0, ctx0, self.attn_mem(memory)

    def select_decode_state(self, state: Any, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, ctx, mem_proj = state
        return h[:, indices].contiguous(), ctx[indices], mem_proj[indices]

    def _step_one(
        self, tok_t: torch.Tensor, memory: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        h, prev_ctx, mem_proj = state
        step_in = torch.cat([self.dec_drop(self.tok_emb(tok_t)), prev_ctx], dim=-1).unsqueeze(1)
        out, h_new = _gru_float32(self.dec_gru, step_in, h)
        out = out.squeeze(1)
        energy = self.attn_v(torch.tanh(mem_proj + self.attn_q(out).unsqueeze(1))).squeeze(-1)
        ctx = torch.bmm(F.softmax(energy.float(), dim=-1).to(memory.dtype).unsqueeze(1), memory).squeeze(1)
        return self.lm_head(self.dec_norm(self.out_proj(torch.cat([out, ctx], dim=-1)))), (h_new, ctx, mem_proj)

    def decode_logits(self, dec_in: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        state = self.init_decode_state(memory)
        outs: list[torch.Tensor] = []
        for t in range(dec_in.shape[1]):
            lg, state = self._step_one(dec_in[:, t], memory, state)
            outs.append(lg)
        return torch.stack(outs, dim=1)

    def decode_step(self, tokens: torch.Tensor, memory: torch.Tensor, state: Any) -> tuple[torch.Tensor, Any]:
        lg, next_state = self._step_one(tokens[:, -1], memory, state)
        return lg.float(), next_state
