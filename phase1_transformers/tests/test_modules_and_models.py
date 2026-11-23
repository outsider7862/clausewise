import pytest
import torch
import torch.nn.functional as F

from phase1_transformers.models import DecoderLM, EncoderClassifier, ModelConfig, Seq2Seq
from phase1_transformers.modules import (
    DecoderBlock,
    EncoderBlock,
    FeedForward,
    MultiHeadAttention,
    SinusoidalPositionalEncoding,
    make_causal_mask,
    make_decoder_self_mask,
    make_padding_mask,
)

CFG = ModelConfig(vocab_size=50, d_model=16, n_heads=2, n_layers=2, d_ff=32, max_len=32, dropout=0.0, n_classes=4)
PAD = 0


def rand_ids(B, T, lo=6):
    return torch.randint(lo, CFG.vocab_size, (B, T))


# ---------------------------------------------------------------- masks
def test_mask_shapes_and_values():
    ids = torch.tensor([[7, 8, 9, PAD], [7, PAD, PAD, PAD]])
    pm = make_padding_mask(ids)
    assert pm.shape == (2, 1, 1, 4) and pm.dtype == torch.bool
    assert pm[0, 0, 0].tolist() == [True, True, True, False]
    cm = make_causal_mask(4)
    assert cm.shape == (1, 1, 4, 4)
    assert cm[0, 0].tolist() == torch.tril(torch.ones(4, 4)).bool().tolist()
    dm = make_decoder_self_mask(ids)
    assert dm.shape == (2, 1, 4, 4)
    assert not dm[1, 0, 3, 1]  # padded key hidden even though causally visible
    assert dm[0, 0, 2, 0] and not dm[0, 0, 0, 2]  # causal


# ------------------------------------------------------------ module shapes
def test_positional_encoding_shape_and_no_params():
    pe = SinusoidalPositionalEncoding(16, 32)
    assert sum(p.numel() for p in pe.parameters()) == 0
    assert pe(torch.zeros(3, 10, 16)).shape == (3, 10, 16)


def test_mha_self_and_cross_shapes():
    mha = MultiHeadAttention(16, 2)
    x, mem = torch.randn(3, 5, 16), torch.randn(3, 7, 16)
    assert mha(x, x).shape == (3, 5, 16)
    assert mha(x, mem).shape == (3, 5, 16)  # q len 5, k/v len 7


def test_attention_rows_sum_to_one_and_masked_weights_zero():
    mha = MultiHeadAttention(16, 2)
    mha.store_attn = True
    x = torch.randn(2, 5, 16)
    mask = make_decoder_self_mask(torch.tensor([[7, 8, 9, 10, PAD], [7, 8, 9, 10, 11]]))
    mha(x, x, mask)
    a = mha.last_attn
    assert a.shape == (2, 2, 5, 5)
    assert torch.allclose(a.sum(-1), torch.ones(2, 2, 5), atol=1e-5)
    assert (a[0, :, :, 4] == 0).all()  # nobody attends to the PAD key
    assert (a.triu(1) == 0).all()  # no attention to the future


def test_blocks_and_ffn_shapes():
    x = torch.randn(2, 6, 16)
    assert FeedForward(16, 32)(x).shape == x.shape
    assert EncoderBlock(16, 2, 32)(x, torch.ones(2, 1, 1, 6, dtype=torch.bool)).shape == x.shape
    mem = torch.randn(2, 9, 16)
    blk = DecoderBlock(16, 2, 32, cross_attention=True)
    assert blk(x, make_causal_mask(6), mem, torch.ones(2, 1, 1, 9, dtype=torch.bool)).shape == x.shape


def test_model_output_shapes():
    ids = rand_ids(3, 10)
    assert EncoderClassifier(CFG)(ids).shape == (3, 4)
    assert DecoderLM(CFG)(ids).shape == (3, 10, 50)
    assert Seq2Seq(CFG)(ids, rand_ids(3, 6)).shape == (3, 6, 50)


def test_decoder_weight_tying():
    m = DecoderLM(CFG)
    # no separate (d, V) output matrix: the only V-sized parameter is the embedding itself
    assert [n for n, p in m.named_parameters() if CFG.vocab_size in p.shape] == ["embed.tok.emb.weight"]
    assert m(rand_ids(1, 4)).shape[-1] == CFG.vocab_size


# ------------------------------------------------- causal leakage (decoder, seq2seq)
def test_decoder_causal_no_leakage():
    torch.manual_seed(0)
    m = DecoderLM(CFG).eval()
    a = rand_ids(2, 10)
    b = a.clone()
    b[:, 6:] = rand_ids(2, 4)  # change only the future
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert torch.allclose(la[:, :6], lb[:, :6], atol=1e-5)
    assert not torch.allclose(la[:, 6:], lb[:, 6:], atol=1e-5)


def test_seq2seq_decoder_causal_no_leakage():
    torch.manual_seed(0)
    m = Seq2Seq(CFG).eval()
    src, t1 = rand_ids(2, 8), rand_ids(2, 7)
    t2 = t1.clone()
    t2[:, 4:] = rand_ids(2, 3)
    with torch.no_grad():
        assert torch.allclose(m(src, t1)[:, :4], m(src, t2)[:, :4], atol=1e-5)


# ---------------------------------------------------------- padding invariance
def _pad(ids, n):
    return torch.cat([ids, torch.full((ids.size(0), n), PAD)], dim=1)


def test_encoder_padding_invariance():
    torch.manual_seed(0)
    m = EncoderClassifier(CFG).eval()
    x = rand_ids(2, 6)
    with torch.no_grad():
        assert torch.allclose(m(x), m(_pad(x, 5)), atol=1e-5)


def test_decoder_padding_invariance():
    torch.manual_seed(0)
    m = DecoderLM(CFG).eval()
    x = rand_ids(2, 6)
    with torch.no_grad():
        assert torch.allclose(m(x), m(_pad(x, 4))[:, :6], atol=1e-5)


def test_seq2seq_source_padding_invariance():
    torch.manual_seed(0)
    m = Seq2Seq(CFG).eval()
    src, tgt = rand_ids(2, 6), rand_ids(2, 5)
    with torch.no_grad():
        assert torch.allclose(m(src, tgt), m(_pad(src, 4), tgt), atol=1e-5)  # cross-attn mask works


def test_attention_ignores_content_at_masked_positions():
    torch.manual_seed(0)
    mha = MultiHeadAttention(16, 2).eval()
    x = torch.randn(1, 5, 16)
    mask = torch.tensor([[True, True, True, False, False]])[:, None, None, :]
    y = x.clone()
    y[:, 3:] = torch.randn(1, 2, 16) * 10  # garbage at masked positions
    with torch.no_grad():
        assert torch.allclose(mha(x, x, mask)[:, :3], mha(y, y, mask)[:, :3], atol=1e-5)


# ------------------------------------------------------- overfit one batch
def _overfit(model, loss_fn, steps=300, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    first = None
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn()
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
    return first, loss.item()


def test_overfit_encoder():
    torch.manual_seed(0)
    m, x, y = EncoderClassifier(CFG), rand_ids(8, 10), torch.randint(0, 4, (8,))
    first, last = _overfit(m, lambda: F.cross_entropy(m(x), y), 150)
    assert last < 0.05 < first


def test_overfit_decoder():
    torch.manual_seed(0)
    m, x = DecoderLM(CFG), rand_ids(4, 12)
    loss = lambda: F.cross_entropy(m(x[:, :-1]).reshape(-1, 50), x[:, 1:].reshape(-1))
    first, last = _overfit(m, loss, 300)
    assert last < 0.1 < first


def test_overfit_seq2seq():
    torch.manual_seed(0)
    m, src, tgt = Seq2Seq(CFG), rand_ids(4, 8), rand_ids(4, 9)
    loss = lambda: F.cross_entropy(m(src, tgt[:, :-1]).reshape(-1, 50), tgt[:, 1:].reshape(-1))
    first, last = _overfit(m, loss, 300)
    assert last < 0.1 < first


def test_seq2seq_greedy_decode_recovers_memorised_target():
    torch.manual_seed(0)
    bos, eos = 2, 3
    m = Seq2Seq(CFG)
    src = rand_ids(2, 6)
    tgt = torch.cat([torch.full((2, 1), bos), rand_ids(2, 4), torch.full((2, 1), eos)], dim=1)
    _overfit(m, lambda: F.cross_entropy(m(src, tgt[:, :-1]).reshape(-1, 50), tgt[:, 1:].reshape(-1)), 300)
    out = m.greedy_decode(src, bos, eos, max_len=10)
    assert out == tgt[:, 1:-1].tolist()


def test_decoder_generate_runs():
    m = DecoderLM(CFG)
    out = m.generate([2, 7, 8], max_new_tokens=5, temperature=0.8, top_k=10)
    assert len(out) == 8


def test_no_repeat_ngram_removes_repeated_bigrams_in_greedy_decode():
    torch.manual_seed(0)
    c = ModelConfig(vocab_size=30, d_model=16, n_heads=2, n_layers=1, d_ff=32, max_len=24, dropout=0.0)
    m = Seq2Seq(c)
    src = torch.randint(5, 30, (6, 7))
    def has_repeat(seq, n):
        grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
        return len(grams) != len(set(grams))
    plain = m.greedy_decode(src, 2, 3, max_len=20)
    guarded = m.greedy_decode(src, 2, 3, max_len=20, no_repeat_ngram=2)
    assert any(has_repeat(s, 2) for s in plain)  # an untrained greedy decoder loops
    assert not any(has_repeat(s, 2) for s in guarded)
