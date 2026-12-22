"""Fast CUDA-graph greedy decoder for GPT-2 / DistilGPT-2 prefix-conditioned captioning.

Captures a single cached autoregressive decode step per batch-size bucket in a `torch.cuda.CUDAGraph`
with preallocated static KV caches and static GPU input buffers, eliminating Python / Hugging Face
`generate()` kernel-launch overhead on Windows (no Triton / `torch.compile` required).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel


@dataclass
class _LayerWeights:
    ln_1_w: torch.Tensor
    ln_1_b: torch.Tensor
    c_attn_w: torch.Tensor
    c_attn_b: torch.Tensor
    c_proj_w: torch.Tensor
    c_proj_b: torch.Tensor
    ln_2_w: torch.Tensor
    ln_2_b: torch.Tensor
    mlp_fc_w: torch.Tensor
    mlp_fc_b: torch.Tensor
    mlp_proj_w: torch.Tensor
    mlp_proj_b: torch.Tensor


@dataclass
class _BucketState:
    batch_size: int
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    tok_ids: torch.Tensor
    pos: torch.Tensor
    logits_out: torch.Tensor
    graph: Any = None


def _conv1d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """HF GPT-2 Conv1D projection: `x @ weight + bias` with weight shape `[in, out]`."""
    out_shape = (*x.shape[:-1], bias.shape[0])
    return torch.addmm(bias, x.reshape(-1, x.shape[-1]), weight).view(out_shape)


def _apply_repetition_penalty(
    logits: torch.Tensor,
    past_ids: torch.Tensor,
    penalty: float,
) -> None:
    """In-place vectorised HF repetition penalty over generated token ids `[B, t]`."""
    if penalty == 1.0 or past_ids.shape[1] == 0:
        return
    gathered = torch.gather(logits, 1, past_ids)
    penalized = torch.where(gathered < 0, gathered * penalty, gathered / penalty)
    logits.scatter_(1, past_ids, penalized)


def _apply_no_repeat_ngram(
    logits: torch.Tensor,
    past_ids: torch.Tensor,
    ngram_size: int,
) -> None:
    """In-place vectorised HF no-repeat n-gram blocking over generated token ids `[B, t]`."""
    if ngram_size <= 0:
        return
    cur_len = past_ids.shape[1]
    if ngram_size == 1:
        if cur_len > 0:
            logits.scatter_(1, past_ids, float("-inf"))
        return
    if cur_len < ngram_size:
        return
    ngrams = past_ids.unfold(1, ngram_size, 1)  # [B, M, n]
    cur_prefix = past_ids[:, -(ngram_size - 1) :].unsqueeze(1)  # [B, 1, n - 1]
    match = (ngrams[:, :, :-1] == cur_prefix).all(dim=-1)  # [B, M]
    cand_toks = ngrams[:, :, -1]  # [B, M]
    ban_vals = torch.where(
        match,
        torch.full_like(cand_toks, float("-inf"), dtype=logits.dtype),
        torch.full_like(cand_toks, float("inf"), dtype=logits.dtype),
    )
    logits.scatter_reduce_(1, cand_toks, ban_vals, reduce="amin", include_self=True)


def _trim_at_eos(gen_rows: list[list[int]], eos_token_id: int) -> list[list[int]]:
    """Return each row up to and excluding its first `eos_token_id`."""
    trimmed: list[list[int]] = []
    for row in gen_rows:
        try:
            idx = row.index(eos_token_id)
            trimmed.append(row[:idx])
        except ValueError:
            trimmed.append(row)
    return trimmed


class FastGreedyGPT2Decoder:
    """Static-KV-cache, CUDA-graph-accelerated greedy decoder for `GPT2LMHeadModel`."""

    rows_per_item = 1  # cache rows used per input prefix (num_beams for beam search)

    def __init__(
        self,
        lm: GPT2LMHeadModel,
        *,
        max_prefix: int = 16,
        max_new_tokens: int = 32,
        batch_buckets: tuple[int, ...] = (4, 8, 16),
        dtype: torch.dtype = torch.float16,
        use_cuda_graph: bool = True,
    ) -> None:
        if max_prefix < 1:
            raise ValueError(f"max_prefix must be >= 1, got {max_prefix}")
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        buckets = tuple(sorted({int(b) for b in batch_buckets}))
        if not buckets or buckets[0] < 1:
            raise ValueError(f"batch_buckets must contain positive integers, got {batch_buckets!r}")

        cfg = lm.config
        tr = lm.transformer
        self.device = tr.wte.weight.device
        self.dtype = dtype
        self.n_layer = len(tr.h)
        self.n_head = int(cfg.n_head)
        self.n_embd = int(cfg.n_embd)
        self.head_dim = self.n_embd // self.n_head
        self.vocab_size = int(cfg.vocab_size)
        self.ln_eps = float(cfg.layer_norm_epsilon)
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.max_prefix = int(max_prefix)
        self.max_new_tokens = int(max_new_tokens)
        self.max_seq = self.max_prefix + self.max_new_tokens
        if self.max_seq > int(tr.wpe.weight.shape[0]):
            raise ValueError(
                f"max_prefix + max_new_tokens ({self.max_seq}) exceeds n_positions ({tr.wpe.weight.shape[0]})"
            )
        self.batch_buckets = buckets
        self.use_cuda_graph = bool(use_cuda_graph) and self.device.type == "cuda"

        self.wte = self._copy_tensor(tr.wte.weight)
        self.wpe = self._copy_tensor(tr.wpe.weight)
        self.ln_f_w = self._copy_tensor(tr.ln_f.weight)
        self.ln_f_b = self._copy_tensor(tr.ln_f.bias)
        self.layers = [self._extract_layer(blk) for blk in tr.h]

        self._arange_seq = torch.arange(self.max_seq, device=self.device, dtype=torch.long).view(1, 1, 1, self.max_seq)
        self._pos_table = torch.arange(self.max_seq, device=self.device, dtype=torch.long)
        self._prefill_causal = torch.tril(
            torch.ones((self.max_prefix, self.max_prefix), device=self.device, dtype=torch.bool)
        )

        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graph else None
        self._buckets: dict[int, _BucketState] = {}
        for b_sz in self.batch_buckets:
            self._buckets[b_sz] = self._init_bucket(b_sz)

    def _copy_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().to(device=self.device, dtype=self.dtype).clone()

    def _extract_layer(self, blk: Any) -> _LayerWeights:
        return _LayerWeights(
            ln_1_w=self._copy_tensor(blk.ln_1.weight),
            ln_1_b=self._copy_tensor(blk.ln_1.bias),
            c_attn_w=self._copy_tensor(blk.attn.c_attn.weight),
            c_attn_b=self._copy_tensor(blk.attn.c_attn.bias),
            c_proj_w=self._copy_tensor(blk.attn.c_proj.weight),
            c_proj_b=self._copy_tensor(blk.attn.c_proj.bias),
            ln_2_w=self._copy_tensor(blk.ln_2.weight),
            ln_2_b=self._copy_tensor(blk.ln_2.bias),
            mlp_fc_w=self._copy_tensor(blk.mlp.c_fc.weight),
            mlp_fc_b=self._copy_tensor(blk.mlp.c_fc.bias),
            mlp_proj_w=self._copy_tensor(blk.mlp.c_proj.weight),
            mlp_proj_b=self._copy_tensor(blk.mlp.c_proj.bias),
        )

    def _init_bucket(self, batch_size: int) -> _BucketState:
        state = _BucketState(
            batch_size=batch_size,
            k_cache=torch.zeros(
                (self.n_layer, batch_size, self.n_head, self.max_seq, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            ),
            v_cache=torch.zeros(
                (self.n_layer, batch_size, self.n_head, self.max_seq, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            ),
            tok_ids=torch.zeros((batch_size,), device=self.device, dtype=torch.long),
            pos=torch.zeros((), device=self.device, dtype=torch.long),
            logits_out=torch.empty((batch_size, self.vocab_size), device=self.device, dtype=self.dtype),
        )
        if self.use_cuda_graph:
            self._capture_bucket_graph(state)
        return state

    @torch.no_grad()
    def _capture_bucket_graph(self, state: _BucketState) -> None:
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.amp.autocast(device_type="cuda", enabled=False):
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._decode_step_eager(state)
            torch.cuda.current_stream(device=self.device).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._graph_pool):
                self._decode_step_eager(state)
        state.graph = graph

    def _block_step(
        self,
        h: torch.Tensor,
        layer_idx: int,
        state: _BucketState,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        lw = self.layers[layer_idx]
        b_sz = state.batch_size
        x = F.layer_norm(h, (self.n_embd,), lw.ln_1_w, lw.ln_1_b, self.ln_eps)
        qkv = torch.addmm(lw.c_attn_b, x, lw.c_attn_w)
        q, k, v = qkv.split(self.n_embd, dim=-1)
        q = q.view(b_sz, self.n_head, 1, self.head_dim)
        k = k.view(b_sz, self.n_head, 1, self.head_dim)
        v = v.view(b_sz, self.n_head, 1, self.head_dim)

        pos_1d = state.pos.view(1)
        state.k_cache[layer_idx].index_copy_(2, pos_1d, k)
        state.v_cache[layer_idx].index_copy_(2, pos_1d, v)

        scores = torch.matmul(q, state.k_cache[layer_idx].transpose(-2, -1)) * self.attn_scale
        scores = scores.masked_fill(~valid, float("-inf"))
        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        ctx = torch.matmul(attn, state.v_cache[layer_idx]).reshape(b_sz, self.n_embd)
        h = h + torch.addmm(lw.c_proj_b, ctx, lw.c_proj_w)

        x2 = F.layer_norm(h, (self.n_embd,), lw.ln_2_w, lw.ln_2_b, self.ln_eps)
        m = F.gelu(torch.addmm(lw.mlp_fc_b, x2, lw.mlp_fc_w), approximate="tanh")
        return h + torch.addmm(lw.mlp_proj_b, m, lw.mlp_proj_w)

    def _decode_step_eager(self, state: _BucketState) -> None:
        h = F.embedding(state.tok_ids, self.wte) + F.embedding(state.pos, self.wpe)
        valid = self._arange_seq <= state.pos
        for layer_idx in range(self.n_layer):
            h = self._block_step(h, layer_idx, state, valid)
        h = F.layer_norm(h, (self.n_embd,), self.ln_f_w, self.ln_f_b, self.ln_eps)
        state.logits_out.copy_(F.linear(h, self.wte))

    def _prefill(self, prefix_padded: torch.Tensor, state: _BucketState) -> torch.Tensor:
        b_sz, p_len, _ = prefix_padded.shape
        h = prefix_padded + self.wpe[:p_len].unsqueeze(0)
        causal = self._prefill_causal[:p_len, :p_len].view(1, 1, p_len, p_len)
        for layer_idx, lw in enumerate(self.layers):
            x = F.layer_norm(h, (self.n_embd,), lw.ln_1_w, lw.ln_1_b, self.ln_eps)
            qkv = _conv1d(x, lw.c_attn_w, lw.c_attn_b)
            q, k, v = qkv.split(self.n_embd, dim=-1)
            q = q.view(b_sz, p_len, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(b_sz, p_len, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(b_sz, p_len, self.n_head, self.head_dim).transpose(1, 2)
            state.k_cache[layer_idx, :, :, :p_len, :].copy_(k)
            state.v_cache[layer_idx, :, :, :p_len, :].copy_(v)

            scores = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale
            scores = scores.masked_fill(~causal, float("-inf"))
            attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b_sz, p_len, self.n_embd)
            h = h + _conv1d(ctx, lw.c_proj_w, lw.c_proj_b)

            x2 = F.layer_norm(h, (self.n_embd,), lw.ln_2_w, lw.ln_2_b, self.ln_eps)
            m = F.gelu(_conv1d(x2, lw.mlp_fc_w, lw.mlp_fc_b), approximate="tanh")
            h = h + _conv1d(m, lw.mlp_proj_w, lw.mlp_proj_b)

        last_h = F.layer_norm(h[:, p_len - 1, :], (self.n_embd,), self.ln_f_w, self.ln_f_b, self.ln_eps)
        return F.linear(last_h, self.wte)

    def _pick_bucket(self, batch_size: int) -> _BucketState:
        for b_sz in self.batch_buckets:
            if b_sz >= batch_size:
                return self._buckets[b_sz]
        return self._buckets[self.batch_buckets[-1]]

    def _decode_chunk(
        self,
        chunk: torch.Tensor,
        *,
        eos_token_id: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
    ) -> list[list[int]]:
        real_b, p_len, _ = chunk.shape
        state = self._pick_bucket(real_b)
        b_sz = state.batch_size

        prefix_in = chunk.to(device=self.device, dtype=self.dtype)
        if real_b < b_sz:
            padded = torch.zeros((b_sz, p_len, self.n_embd), device=self.device, dtype=self.dtype)
            padded[:real_b].copy_(prefix_in)
            prefix_in = padded

        pad_tok = eos_token_id if 0 <= eos_token_id < self.vocab_size else 0
        gen_ids = torch.full((b_sz, self.max_new_tokens), pad_tok, device=self.device, dtype=torch.long)
        finished = torch.zeros((b_sz,), device=self.device, dtype=torch.bool)
        if real_b < b_sz:
            finished[real_b:] = True
        eos_t = torch.tensor(eos_token_id, device=self.device, dtype=torch.long)
        pad_t = torch.tensor(pad_tok, device=self.device, dtype=torch.long)

        # Step 0: prefill over prefix [0..P-1] -> predict first generated token
        logits = self._prefill(prefix_in, state).float()
        next_tok = logits.argmax(dim=-1)
        next_tok = torch.where(finished, pad_t, next_tok)
        gen_ids[:, 0] = next_tok
        finished = finished | (next_tok == eos_t)

        steps_done = 1
        for step in range(1, self.max_new_tokens):
            if step % 4 == 0 and bool(finished.all().item()):
                break
            state.tok_ids.copy_(next_tok)
            state.pos.copy_(self._pos_table[p_len + step - 1])
            if state.graph is not None:
                state.graph.replay()
            else:
                self._decode_step_eager(state)

            logits = state.logits_out.float()
            past = gen_ids[:, :step]
            _apply_repetition_penalty(logits, past, repetition_penalty)
            _apply_no_repeat_ngram(logits, past, no_repeat_ngram_size)
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, pad_t, next_tok)
            gen_ids[:, step] = next_tok
            finished = finished | (next_tok == eos_t)
            steps_done = step + 1

        rows = gen_ids[:real_b, :steps_done].cpu().tolist()
        return _trim_at_eos(rows, eos_token_id)

    @torch.no_grad()
    def decode(
        self,
        prefix_embeds: torch.Tensor,
        *,
        eos_token_id: int,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 3,
    ) -> list[list[int]]:
        """Decode token rows (EOS excluded), matching HF `lm.generate(inputs_embeds=..., do_sample=False)`."""
        if prefix_embeds.ndim != 3 or prefix_embeds.shape[2] != self.n_embd:
            raise ValueError(
                f"prefix_embeds must have shape [B, P, {self.n_embd}], got {tuple(prefix_embeds.shape)}"
            )
        bsz, p_len, _ = prefix_embeds.shape
        if p_len < 1 or p_len > self.max_prefix:
            raise ValueError(f"Prefix length P={p_len} out of range [1, {self.max_prefix}]")
        if bsz == 0:
            return []

        max_bucket = self.batch_buckets[-1] // self.rows_per_item
        out: list[list[int]] = []
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            for start in range(0, bsz, max_bucket):
                chunk = prefix_embeds[start : start + max_bucket]
                out.extend(
                    self._decode_chunk(
                        chunk,
                        eos_token_id=int(eos_token_id),
                        repetition_penalty=float(repetition_penalty),
                        no_repeat_ngram_size=int(no_repeat_ngram_size),
                    )
                )
        return out

    @staticmethod
    def postprocess(tokenizer: Any, ids: list[int] | torch.Tensor) -> str:
        """Match `CausalPersonPrefixLM.generate_captions` text cleanup."""
        txt = tokenizer.decode(ids, skip_special_tokens=True).strip()
        txt = " ".join(txt.split())
        if "." in txt:
            txt = txt.split(".", 1)[0].strip() + "."
        return txt


NEG_SCORE = -1.0e9  # same sentinel as HF beam search


def _gather_beams(tensor: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Select beams `idx [B, K]` along dim 1 of `[B, N]` or `[B, N, T]`."""
    if tensor.ndim == 3:
        return tensor.gather(1, idx.unsqueeze(-1).expand(-1, -1, tensor.shape[2]))
    return tensor.gather(1, idx)


@dataclass
class _BeamState:
    live_seq: torch.Tensor  # [B, K, T] generated tokens of the running beams
    live_score: torch.Tensor  # [B, K] summed log-probabilities
    done_seq: torch.Tensor  # [B, K, T] best finished hypotheses
    done_score: torch.Tensor  # [B, K] length-normalised scores
    is_done: torch.Tensor  # [B, K] slot holds a finished hypothesis
    improvable: torch.Tensor  # [B, 1] running beams can still beat the finished ones
    flat_parent: torch.Tensor | None = None  # [B * K] cache row each running beam continues


class FastBeamGPT2Decoder(FastGreedyGPT2Decoder):
    """CUDA-graph beam search with HF semantics (`length_penalty=1.0`, `early_stopping=False`)."""

    def __init__(
        self,
        lm: GPT2LMHeadModel,
        *,
        num_beams: int = 2,
        batch_buckets: tuple[int, ...] = (4, 8, 16),
        **kwargs: Any,
    ) -> None:
        if num_beams < 2:
            raise ValueError(f"num_beams must be >= 2, got {num_beams}")
        self.num_beams = int(num_beams)
        self.rows_per_item = self.num_beams
        super().__init__(lm, batch_buckets=tuple(int(b) * self.num_beams for b in batch_buckets), **kwargs)

    def _init_beams(self, n_items: int, real_b: int, pad_tok: int) -> _BeamState:
        shape = (n_items, self.num_beams)
        seq = torch.full((*shape, self.max_new_tokens), pad_tok, device=self.device, dtype=torch.long)
        live_score = torch.zeros(shape, device=self.device)
        live_score[:, 1:] = NEG_SCORE  # first step expands beam 0 only
        improvable = torch.ones((n_items, 1), device=self.device, dtype=torch.bool)
        improvable[real_b:] = False
        return _BeamState(
            live_seq=seq,
            live_score=live_score,
            done_seq=seq.clone(),
            done_score=torch.full(shape, NEG_SCORE, device=self.device),
            is_done=torch.zeros(shape, device=self.device, dtype=torch.bool),
            improvable=improvable,
        )

    def _advance_beams(self, bs: _BeamState, log_probs: torch.Tensor, step: int, eos_token_id: int) -> None:
        """One HF `_beam_search` iteration: expand, split finished/running candidates, update the stop flag."""
        n_items, k = bs.live_score.shape
        total = (log_probs.view(n_items, k, -1) + bs.live_score.unsqueeze(-1)).view(n_items, -1)
        cand_score, cand_idx = torch.topk(total, k=2 * k)
        parent = cand_idx // self.vocab_size
        token = cand_idx % self.vocab_size
        cand_seq = _gather_beams(bs.live_seq, parent)
        cand_seq[:, :, step] = token

        is_last = step + 1 == self.max_new_tokens
        ends = torch.ones_like(token, dtype=torch.bool) if is_last else token == eos_token_id

        running = cand_score + ends.float() * NEG_SCORE
        bs.live_score, keep = torch.topk(running, k=k)
        bs.live_seq = _gather_beams(cand_seq, keep)
        row_offset = torch.arange(n_items, device=self.device).unsqueeze(1) * k
        bs.flat_parent = (_gather_beams(parent, keep) + row_offset).view(-1)

        just_done = ends.clone()
        just_done[:, k:] = False  # only the top `num_beams` candidates may finish
        done_score = cand_score / (step + 1) + (~bs.improvable).float() * NEG_SCORE + (~just_done).float() * NEG_SCORE
        bs.done_score, pick = torch.topk(torch.cat((bs.done_score, done_score), dim=1), k=k)
        bs.done_seq = _gather_beams(torch.cat((bs.done_seq, cand_seq), dim=1), pick)
        bs.is_done = _gather_beams(torch.cat((bs.is_done, just_done), dim=1), pick)

        best_live = bs.live_score[:, :1] / (step + 1)
        worst_done = torch.where(bs.is_done, bs.done_score.min(dim=1, keepdim=True)[0], NEG_SCORE)
        bs.improvable = bs.improvable & (best_live > worst_done).any(dim=-1, keepdim=True)

    def _reorder_cache(self, state: _BucketState, flat_parent: torch.Tensor, start: int, end: int) -> None:
        """Reorder only generated positions `[start, end)`; the prefix is identical across beams of one item."""
        if end <= start:
            return
        for cache in (state.k_cache, state.v_cache):
            view = cache[:, :, :, start:end]
            view.copy_(view.index_select(1, flat_parent))

    def _decode_chunk(
        self,
        chunk: torch.Tensor,
        *,
        eos_token_id: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
    ) -> list[list[int]]:
        real_b, p_len, _ = chunk.shape
        state = self._pick_bucket(real_b * self.num_beams)
        n_items = state.batch_size // self.num_beams
        prefix = torch.zeros((n_items, p_len, self.n_embd), device=self.device, dtype=self.dtype)
        prefix[:real_b].copy_(chunk)

        pad_tok = eos_token_id if 0 <= eos_token_id < self.vocab_size else 0
        bs = self._init_beams(n_items, real_b, pad_tok)
        logits = self._prefill(prefix.repeat_interleave(self.num_beams, dim=0), state)
        for step in range(self.max_new_tokens):
            if step > 0:
                if step % 4 == 0 and not bool(bs.improvable.any().item()):
                    break
                self._reorder_cache(state, bs.flat_parent, p_len, p_len + step - 1)
                state.tok_ids.copy_(bs.live_seq[:, :, step - 1].reshape(-1))
                state.pos.copy_(self._pos_table[p_len + step - 1])
                if state.graph is not None:
                    state.graph.replay()
                else:
                    self._decode_step_eager(state)
                logits = state.logits_out
            # HF beam search applies the processors to log-probabilities, not to raw logits.
            log_probs = F.log_softmax(logits.float(), dim=-1)
            past = bs.live_seq[:, :, :step].reshape(state.batch_size, step)
            _apply_repetition_penalty(log_probs, past, repetition_penalty)
            _apply_no_repeat_ngram(log_probs, past, no_repeat_ngram_size)
            self._advance_beams(bs, log_probs, step, eos_token_id)

        return _trim_at_eos(bs.done_seq[:real_b, 0].cpu().tolist(), eos_token_id)
