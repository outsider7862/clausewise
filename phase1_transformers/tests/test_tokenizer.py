from phase1_transformers.tokenizer import BPETokenizer, SPECIALS, pretokenize

CORPUS = [
    "Items may be returned within 30 days of delivery for a full refund.",
    "Opened electronics cannot be returned unless they are defective.",
    "We may share your personal data with advertising partners.",
] * 30


def test_special_ids_fixed():
    tok = BPETokenizer.train(CORPUS, vocab_size=200)
    assert tok.vocab[:6] == SPECIALS
    assert (tok.pad_id, tok.unk_id, tok.bos_id, tok.eos_id, tok.cls_id, tok.sep_id) == (0, 1, 2, 3, 4, 5)


def test_roundtrip_and_merging():
    tok = BPETokenizer.train(CORPUS, vocab_size=200)
    text = "Items may be returned within 30 days."
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert len(ids) < len(text)  # merges actually compress


def test_unknown_char_maps_to_unk():
    tok = BPETokenizer.train(CORPUS, vocab_size=200)
    assert tok.unk_id in tok.encode("refund 中")


def test_save_load_identical(tmp_path):
    tok = BPETokenizer.train(CORPUS, vocab_size=200)
    tok.save(tmp_path / "t.json")
    tok2 = BPETokenizer.load(tmp_path / "t.json")
    s = "Opened electronics cannot be returned."
    assert tok.encode(s) == tok2.encode(s)


def test_special_wrapping_and_skip():
    tok = BPETokenizer.train(CORPUS, vocab_size=200)
    ids = tok.encode("refund", add_special=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids) == "refund"


def test_pretokenize():
    assert pretokenize("Refund within 30 days.") == ["Refund", "▁within", "▁30", "▁days", "."]
