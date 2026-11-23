"""The three Transformer variants, all built from the blocks in modules.py.

    EncoderClassifier  BERT-style  [CLS] x1 x2 ... -> class logits      (bidirectional)
    DecoderLM          GPT-style   x1 x2 ... -> next-token logits        (causal, tied weights)
    Seq2Seq            T5/BART     src -> encoder -> memory; tgt -> decoder (+cross-attn) -> logits
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from phase1_transformers.modules import (
    DecoderBlock,
    EncoderBlock,
    SinusoidalPositionalEncoding,
    TokenEmbedding,
    make_decoder_self_mask,
    make_padding_mask,
)


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 768
    max_len: int = 192
    dropout: float = 0.1
    pad_id: int = 0
    n_classes: int = 4  # encoder classifier only

    def to_dict(self) -> dict:
        return asdict(self)


class _Embed(nn.Module):
    """token embedding + sinusoidal positions + dropout"""

    def __init__(self, c: ModelConfig, tok: TokenEmbedding | None = None):
        super().__init__()
        self.tok = tok or TokenEmbedding(c.vocab_size, c.d_model, c.pad_id)
        self.pos = SinusoidalPositionalEncoding(c.d_model, c.max_len)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.drop(self.pos(self.tok(ids)))  # (B, L) -> (B, L, d)


# ------------------------------------------------------------------------ encoder only
class EncoderClassifier(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.embed = _Embed(c)
        self.blocks = nn.ModuleList([EncoderBlock(c.d_model, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Sequential(nn.Dropout(c.dropout), nn.Linear(c.d_model, c.n_classes))

    def encode(self, ids: torch.Tensor) -> torch.Tensor:
        mask = make_padding_mask(ids, self.c.pad_id)  # (B, 1, 1, S)
        x = self.embed(ids)  # (B, S, d)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln_f(x)  # (B, S, d)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, S) starting with [CLS]. Returns class logits (B, n_classes) from the [CLS] state."""
        return self.head(self.encode(ids)[:, 0])


# ------------------------------------------------------------------------ decoder only
class DecoderLM(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.embed = _Embed(c)
        self.blocks = nn.ModuleList(
            [DecoderBlock(c.d_model, c.n_heads, c.d_ff, c.dropout, cross_attention=False) for _ in range(c.n_layers)]
        )
        self.ln_f = nn.LayerNorm(c.d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, T) -> logits (B, T, V). Output projection reuses the embedding matrix (weight tying)."""
        mask = make_decoder_self_mask(ids, self.c.pad_id)  # (B, 1, T, T)
        x = self.embed(ids)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        return x @ self.embed.tok.emb.weight.T  # (B, T, d) @ (d, V) -> (B, T, V)

    @torch.no_grad()
    def generate(
        self, prompt: list[int], max_new_tokens: int = 40, temperature: float = 1.0, top_k: int | None = 40, eos_id: int | None = None
    ) -> list[int]:
        """Autoregressive sampling. temperature -> 0 approaches greedy; top_k keeps only the k likeliest tokens."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        ids = torch.tensor([prompt], device=device)
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.c.max_len :])[0, -1]  # (V,)
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = int(torch.multinomial(torch.softmax(logits, -1), 1))
            ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
            if eos_id is not None and nxt == eos_id:
                break
        self.train(was_training)
        return ids[0].tolist()


# --------------------------------------------------------------------- encoder-decoder
class Seq2Seq(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        tok = TokenEmbedding(c.vocab_size, c.d_model, c.pad_id)  # shared by encoder, decoder and output
        self.src_embed = _Embed(c, tok)
        self.tgt_embed = _Embed(c, tok)
        self.enc_blocks = nn.ModuleList([EncoderBlock(c.d_model, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)])
        self.dec_blocks = nn.ModuleList(
            [DecoderBlock(c.d_model, c.n_heads, c.d_ff, c.dropout, cross_attention=True) for _ in range(c.n_layers)]
        )
        self.ln_enc, self.ln_dec = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_mask = make_padding_mask(src, self.c.pad_id)  # (B, 1, 1, S)
        x = self.src_embed(src)  # (B, S, d)
        for blk in self.enc_blocks:
            x = blk(x, src_mask)
        return self.ln_enc(x), src_mask

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        self_mask = make_decoder_self_mask(tgt_in, self.c.pad_id)  # (B, 1, T, T)
        x = self.tgt_embed(tgt_in)  # (B, T, d)
        for blk in self.dec_blocks:
            x = blk(x, self_mask, memory, src_mask)  # cross-attn mask hides source [PAD]
        x = self.ln_dec(x)
        return x @ self.tgt_embed.tok.emb.weight.T  # (B, T, V)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Teacher forcing. tgt_in is the target shifted right: [BOS] y1 y2 ...; labels are y1 y2 ... [EOS]."""
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 96, no_repeat_ngram: int = 0) -> list[list[int]]:
        """Greedy decoding. `no_repeat_ngram=n` (n>1) forbids any token that would repeat an n-gram already in the
        output, which stops the loops greedy decoding falls into ("... on the item ... on the item")."""
        was_training = self.training
        self.eval()
        memory, src_mask = self.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits = self.decode(ys, memory, src_mask)[:, -1]  # (B, V)
            if no_repeat_ngram > 1:
                logits = _ban_repeated_ngrams(logits, ys, no_repeat_ngram)
            nxt = logits.argmax(-1)  # (B,)
            nxt = nxt.masked_fill(done, self.c.pad_id)
            ys = torch.cat([ys, nxt[:, None]], dim=1)
            done |= nxt == eos_id
            if done.all():
                break
        self.train(was_training)
        out = []
        for row in ys[:, 1:].tolist():
            if eos_id in row:
                row = row[: row.index(eos_id)]
            out.append([t for t in row if t != self.c.pad_id])
        return out


def _ban_repeated_ngrams(logits: torch.Tensor, ys: torch.Tensor, n: int) -> torch.Tensor:
    """For each row, push down the logit of every token that would complete an n-gram already present in ys.
    logits (B, V), ys (B, t) generated so far (incl. BOS). Match the last n-1 tokens against every earlier window."""
    neg = torch.finfo(logits.dtype).min
    for b, seq in enumerate(ys.tolist()):
        if len(seq) < n:
            continue
        prefix = seq[-(n - 1):]
        for i in range(len(seq) - n + 1):
            if seq[i : i + n - 1] == prefix:
                logits[b, seq[i + n - 1]] = neg
    return logits


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
