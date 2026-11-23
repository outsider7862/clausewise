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


def test_early_stopping_halts_when_val_loss_stops_improving(tmp_path):
    cfg = ModelConfig(vocab_size=len(TOK), d_model=16, n_heads=2, n_layers=1, d_ff=32, max_len=16, dropout=0.0)
    dl = DataLoader(LMDataset([r["text"] for r in ROWS], TOK, 16), 8, collate_fn=collate_lm)
    loss = lambda m, b: (F.cross_entropy(m(b["ids"]).flatten(0, 1), b["labels"].flatten(), reduction="sum"), b["labels"].numel())
    # lr=0: the model never changes, so val loss never improves after the first validation
    tc = TrainConfig(epochs=20, lr=0.0, eval_every=10**6, log_every=1000, patience=2)
    h = fit(DecoderLM(cfg), dl, dl, loss, tc, tmp_path, torch.device("cpu"))
    assert len(h["val"]) == 3  # 1 baseline + 2 without improvement, then stop (not 20 epochs)


def test_fragment_filter_drops_chrome_but_keeps_clauses():
    from phase1_transformers.data import is_fragment
    drop = ["(or if you need service for a Samsung smartphone, tablet, or wearable device),",
            "AppleCare Protection Plan for Macs, iPods, Apple TV",
            "when we use your personal data to tailor advertising to your interests, or",
            "(b) When you create an account with us (as buyer or seller or otherwise);"]
    keep = ["Returns are accepted within 30 days of delivery.",
            "We do not accept items returned without a receipt from a third party vendor",  # ends in 'or' inside a word
            "use of the service is at your sole risk ."]
    assert all(is_fragment(t) for t in drop) and not any(is_fragment(t) for t in keep)


def test_class_weights_upweight_rare_classes_and_average_to_one():
    from phase1_transformers.train_encoder import class_weights
    labels = [0] * 8 + [1] * 2
    w = class_weights(labels, 3, power=1.0)
    assert abs(sum(w[y].item() for y in labels) / len(labels) - 1.0) < 1e-6  # mean sample weight = 1
    assert abs(w[1].item() / w[0].item() - 4.0) < 1e-5  # inverse frequency
    assert abs(class_weights(labels, 3, 0.5)[1].item() / class_weights(labels, 3, 0.5)[0].item() - 2.0) < 1e-5
    assert torch.allclose(class_weights(labels, 3, 0.0)[:2], torch.ones(2))  # power 0 = plain CE


def test_bootstrap_ci_brackets_point_estimate_and_widens_for_small_samples():
    from phase1_transformers.train_encoder import bootstrap_ci
    yt = [0, 1, 2] * 40
    yp = [0, 1, 2] * 30 + [1, 2, 0] * 10  # 75% correct
    (a_lo, a_hi), (f_lo, f_hi) = bootstrap_ci(yt, yp, [0, 1, 2], n_boot=300)
    assert a_lo < 0.75 < a_hi and f_lo < f_hi
    (s_lo, s_hi), _ = bootstrap_ci(yt[::10], yp[::10], [0, 1, 2], n_boot=300)  # 12 mixed examples
    assert (s_hi - s_lo) > (a_hi - a_lo)  # fewer examples -> wider interval


def test_denoise_dataset_targets_are_clean_and_sources_are_corrupted():
    from phase1_transformers.data import DenoiseDataset
    texts = [r["text"] for r in ROWS[:40]]
    ds = DenoiseDataset(texts, TOK, 48, mask_ratio=0.4, span_mean=2.0, seed=0)
    changed = 0
    for i in range(len(ds)):
        src, tin, lab = ds[i]
        clean = ds.clean[i]
        assert tin[0] == TOK.bos_id and tin[1:] == clean and lab == clean + [TOK.eos_id]  # target = original clause, shifted
        assert src and all(tid < len(TOK) for tid in src)
        changed += src != clean
    assert changed > 0.8 * len(ds)  # most examples are actually corrupted
    assert any(TOK.sep_id in ds[i][0] for i in range(len(ds)))  # the mask token appears
    a = DenoiseDataset(texts, TOK, 48, seed=3, static=True)
    b = DenoiseDataset(texts, TOK, 48, seed=3, static=True)
    assert a.cache == b.cache and a[0] == a[0]  # static noise is fixed across reads and reproducible from the seed


def test_summary_tables_are_built_from_result_files(tmp_path):
    import json
    from phase1_transformers.summarize import build_tables, label_agreement, to_latex, to_markdown
    labs = ["Refund", "Privacy", "Warranty", "Liability", "Other"]

    def put(rel, result):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"config": {}, "result": result}), encoding="utf-8")

    cls = {"n_test": 10, "accuracy": 0.7, "macro_f1": 0.5, "params": 5, "per_class_f1": {l: 0.5 for l in labs},
           "class_counts_train": {l: 3 for l in labs}, "test_support": {l: 2 for l in labs},
           "accuracy_ci95": [0.5, 0.9], "macro_f1_ci95": [0.4, 0.6]}
    put("encoder/metrics.json", cls)
    put("encoder_run1_baseline/metrics.json", {**cls, "n_test": 12})
    put("decoder/metrics.json", {"test_perplexity": 50.0, "uniform_baseline_perplexity": 8000, "params": 7})
    s2s = {"test_loss": 4.0, "test_perplexity": 54.6, "rouge_l_f1_vs_reference": 0.2, "rouge_l_f1_output_vs_source": 0.3,
           "rouge_l_f1_copy_baseline": 0.4, "finetune_best_val_loss": 4.5, "params": 9,
           "pretrain": {"enabled": True, "n_examples": 100, "steps": 50}}
    put("seq2seq/metrics.json", s2s)
    put("seq2seq_no_pretrain/metrics.json", {**s2s, "pretrain": {"enabled": False, "n_examples": 0, "steps": 0}})
    put("data_report.json", {"n_labelled": 20, "class_balance": {l: 4 for l in labs}})
    put("pairs_report.json", {"plain_english_pairs": 3, "synthetic_kept": 4, "synthetic_dropped": {"length_ratio": 1}})
    (tmp_path / "label_spotcheck_filled.csv").write_text(
        "id,text,teacher_label,label_source,my_label\n" + "\n".join(f"{i},t,Refund,m,{'Refund' if i < 3 else 'Other'}" for i in range(4)),
        encoding="utf-8")
    assert label_agreement(tmp_path / "label_spotcheck_filled.csv")[:2] == (3, 4)
    tables = build_tables(tmp_path)
    md, tex = to_markdown(tables), to_latex(tables)
    assert "75%" in md and "n=12" in md and "50.0" in md  # numbers come from the files
    assert r"\begin{tabular}" in tex and r"\%" in tex  # LaTeX escaping works
