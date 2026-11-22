import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from phase1_transformers.data import (
    IGNORE, LABELS, ClsDataset, LMDataset, Seq2SeqDataset, collate_cls, collate_lm, collate_s2s,
    split_of, split_records, synthetic_clauses, synthetic_pairs,
)
from phase1_transformers.models import DecoderLM, ModelConfig
from phase1_transformers.tokenizer import BPETokenizer
from phase1_transformers.trainer import TrainConfig, fit

ROWS = synthetic_clauses(200)
TOK = BPETokenizer.train([r["text"] for r in ROWS], vocab_size=250)


def test_split_is_by_document_and_deterministic():
    sp = split_records(ROWS, "text")
    docs = {k: {r["doc_id"] for r in v} for k, v in sp.items()}
    assert not (docs["train"] & docs["val"]) and not (docs["train"] & docs["test"]) and not (docs["val"] & docs["test"])
    assert split_of("syn-doc3") == split_of("syn-doc3")


def test_exact_duplicates_removed_before_split():
    rows = ROWS[:10] + [dict(ROWS[0], id="dup", doc_id="other-doc")]
    sp = split_records(rows, "text")
    assert sum(len(v) for v in sp.values()) == 10


def test_seq2seq_targets_are_shifted_right():
    ds = Seq2SeqDataset(synthetic_pairs(8), TOK, 48)
    b = collate_s2s([ds[0], ds[1]])
    s, tin, lab = ds[0]
    assert tin[0] == TOK.bos_id and lab[-1] == TOK.eos_id and tin[1:] == lab[:-1]
    assert b["tgt_in"].shape == b["labels"].shape
    assert (b["labels"] == IGNORE).any() or len(ds[0][1]) == len(ds[1][1])  # padded positions ignored in the loss


def test_lm_windows_shift_by_one():
    ds = LMDataset([r["text"] for r in ROWS], TOK, 16)
    b = collate_lm([ds[0], ds[1]])
    assert b["ids"].shape == (2, 16) and torch.equal(b["ids"][:, 1:], b["labels"][:, :-1])


def test_cls_collate_starts_with_cls_and_pads():
    ds = ClsDataset(ROWS[:6], TOK, 24)
    b = collate_cls([ds[i] for i in range(6)])
    assert (b["ids"][:, 0] == TOK.cls_id).all() and b["label"].max() < len(LABELS)


def test_checkpoint_resume_continues_step_count(tmp_path):
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=len(TOK), d_model=16, n_heads=2, n_layers=1, d_ff=32, max_len=16, dropout=0.0)
    ds = LMDataset([r["text"] for r in ROWS], TOK, 16)
    dl = DataLoader(ds, 8, collate_fn=collate_lm)
    loss = lambda m, b: (F.cross_entropy(m(b["ids"]).flatten(0, 1), b["labels"].flatten(), reduction="sum"), b["labels"].numel())
    dev = torch.device("cpu")
    h1 = fit(DecoderLM(cfg), dl, dl, loss, TrainConfig(epochs=1, eval_every=1000, log_every=1), tmp_path, dev)
    steps1 = h1["val"][-1][0]
    h2 = fit(DecoderLM(cfg), dl, dl, loss, TrainConfig(epochs=2, eval_every=1000, log_every=1), tmp_path, dev)
    assert h2["val"][-1][0] == 2 * steps1  # resumed from epoch 1, ran exactly one more
    assert (tmp_path / "best.pt").exists()


def test_relabel_selects_only_old_labels_of_requested_classes():
    import random
    from phase1_transformers.label_clauses import PROMPT_VERSION, select_todo
    mk = lambda i, lab, src, label_source=None, source="unfair_tos": {
        "id": str(i), "label": lab, "label_source": label_source, "source": source, "lm_only": False}
    rows = [
        mk(0, "Liability", "m"), mk(1, "Liability", "m", f"model|v{PROMPT_VERSION}"),  # already relabelled
        mk(2, "Refund", "m"), mk(3, None, "m"), mk(4, "Warranty", "m", "model", source="policy_page"),
        {**mk(5, "Liability", "m"), "lm_only": True},
    ]
    got = select_todo(rows, {"Liability", "Warranty"}, 100, random.Random(0))
    assert [r["id"] for r in got] == ["4", "0"]  # policy page first; v-current, other classes and lm_only excluded
    assert [r["id"] for r in select_todo(rows, set(), 100, random.Random(0))] == ["3"]  # default = unlabelled only
