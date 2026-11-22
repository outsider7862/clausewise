"""Transformer building blocks written by hand (no nn.Transformer / nn.MultiheadAttention /
F.scaled_dot_product_attention).

Structure and conventions follow "Attention Is All You Need" (Vaswani et al., 2017), with
patterns informed by Harvard NLP's The Annotated Transformer and Karpathy's minGPT.

Notation used in every shape comment:
    B = batch size, S = source/memory length, T = target/query length,
    d = d_model, h = n_heads, dk = d / h

Mask convention: boolean tensors where True means "this key position MAY be attended to".
Masks broadcast against attention scores of shape (B, h, T, S):
    padding mask             (B, 1, 1, S)   hides [PAD] keys
    causal mask              (1, 1, T, T)   lower-triangular; position i sees j <= i
    decoder self-attn mask   (B, 1, T, T)   padding & causal
    cross-attention mask     (B, 1, 1, S)   padding mask of the *encoder* input
Masked positions get the most negative finite value of the score dtype *before* softmax, so
their weight becomes exactly 0 after normalisation (a mask applied after softmax would leave
rows that no longer sum to 1).
"""
from __future__ import annotations

import math

import torch
from torch import nn


# --------------------------------------------------------------------------- masks
def make_padding_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """(B, S) token ids -> (B, 1, 1, S) bool, True where the token is real (not PAD)."""
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(T: int, device: torch.device | None = None) -> torch.Tensor:
    """(1, 1, T, T) bool, True on and below the diagonal (query i may see keys j <= i)."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


def make_decoder_self_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """(B, T) target ids -> (B, 1, T, T): padding mask (B,1,1,T) AND causal mask (1,1,T,T)."""
    return make_padding_mask(ids, pad_id) & make_causal_mask(ids.size(1), ids.device)


# --------------------------------------------------------------- positional encoding
class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sin/cos position signal: PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(...).

    Why sinusoidal: it has no parameters, can be evaluated at positions longer than any seen in
    training, and every position is a fixed linear function of earlier ones (a rotation), which
    makes relative offsets easy to express. It is also simple to explain and verify.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]  # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)  # (max_len, d); not a parameter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d) -> (B, T, d); the (T, d) slice broadcasts over the batch
        return x + self.pe[: x.size(1)]


class TokenEmbedding(nn.Module):
    """Embedding scaled by sqrt(d) so its magnitude matches the positional signal."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.scale = math.sqrt(d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=d_model**-0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.emb(ids) * self.scale  # (B, T) -> (B, T, d)


# -------------------------------------------------------------------------- attention
class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention, used for BOTH self- and cross-attention.

    Self-attention : forward(x, x, mask)       queries, keys, values all come from x
    Cross-attention: forward(x, memory, mask)  queries from x (decoder), keys/values from memory (encoder)

        Attention(Q, K, V) = softmax(Q K^T / sqrt(dk)  masked)  V

    The 1/sqrt(dk) factor keeps score variance ~1 as dk grows; without it large dot products push
    softmax into saturation where gradients vanish.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dk = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.store_attn = False  # set True to keep the last attention weights for inspection
        self.last_attn: torch.Tensor | None = None

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        # (B, L, d) -> (B, L, h, dk) -> (B, h, L, dk)
        return x.view(B, L, self.h, self.dk).transpose(1, 2)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # q_in: (B, T, d)   kv_in: (B, S, d)   mask broadcastable to (B, h, T, S)
        q = self._split(self.w_q(q_in))  # (B, h, T, dk)
        k = self._split(self.w_k(kv_in))  # (B, h, S, dk)
        v = self._split(self.w_v(kv_in))  # (B, h, S, dk)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)  # (B, h, T, S)
        scores = scores.float()  # softmax in fp32 even under fp16 autocast
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)  # mask BEFORE softmax
        attn = torch.softmax(scores, dim=-1)  # (B, h, T, S), rows sum to 1
        if self.store_attn:
            self.last_attn = attn.detach()
        attn = self.drop(attn).to(v.dtype)

        out = attn @ v  # (B, h, T, dk)
        B, _, T, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.dk)  # (B, T, d) concat heads
        return self.w_o(out)  # (B, T, d)


class FeedForward(nn.Module):
    """Position-wise MLP: d -> d_ff -> d with GELU."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, T, d) -> (B, T, d)


# ---------------------------------------------------------------------------- blocks
class EncoderBlock(nn.Module):
    """Pre-LN encoder block: x + SelfAttn(LN(x)), then x + FFN(LN(x)).

    Pre-LN (LayerNorm before each sub-layer, residual path left clean) is used instead of the
    original post-LN because gradients flow through the identity path unchanged, so small models
    train stably with a short warmup and without careful learning-rate tuning.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, S, d), pad_mask: (B, 1, 1, S)
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, pad_mask))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class DecoderBlock(nn.Module):
    """Pre-LN decoder block: causal self-attention, optional cross-attention, FFN.

    With ``cross_attention=False`` it is a GPT-style block; with True it is a T5/BART-style
    decoder block that also attends over the encoder output ("memory").
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, cross_attention: bool = False):
        super().__init__()
        self.ln1, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attention = cross_attention
        if cross_attention:
            self.ln2 = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        self_mask: torch.Tensor,
        memory: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, T, d)  self_mask: (B, 1, T, T)  memory: (B, S, d)  memory_mask: (B, 1, 1, S)
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, self_mask))
        if self.cross_attention:
            assert memory is not None, "cross-attention block needs encoder memory"
            x = x + self.drop(self.cross_attn(self.ln2(x), memory, memory_mask))
        x = x + self.drop(self.ffn(self.ln3(x)))
        return x
