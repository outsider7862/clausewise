"""Train the encoder-decoder to simplify legal clauses. `python -m phase1_transformers.train_seq2seq [--smoke]`"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.logging import save_json_with_config
from common.plotting import plot_loss_curves
from common.seed import set_seed
from phase1_transformers import runner
from phase1_transformers.data import IGNORE, Seq2SeqDataset, collate_s2s
from phase1_transformers.metrics import rouge_l_f1
from phase1_transformers.models import Seq2Seq, count_parameters
from phase1_transformers.sanity_checks import seq2seq_sanity
from phase1_transformers.trainer import evaluate_loss, fit


def make_loss_fn(smoothing: float = 0.0):
    def loss_fn(model, batch):
        logits = model(batch["src"], batch["tgt_in"])  # (B, T, V)
        labels = batch["labels"]
        s = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=IGNORE,
                            label_smoothing=smoothing, reduction="sum")
        return s, (labels != IGNORE).sum()
    return loss_fn


def main() -> None:
    args = runner.parse_args(__doc__)
    cfg = runner.load_config(args.smoke)
    set_seed(cfg["train"]["seed"])
    device = runner.get_device()
    clauses, pairs = runner.load_data(args.smoke)
    if pairs is None:
        raise SystemExit("DATA_ROOT/phase1/pairs.jsonl not found; build the simplification pairs first")
    tok = runner.get_tokenizer(cfg, clauses, pairs, args.smoke)
    mc = runner.model_config(cfg, tok, variant="seq2seq")
    tc = runner.train_config(cfg, "seq2seq", args.smoke)
    bs = cfg["seq2seq"]["batch_size"]

    ds = {k: Seq2SeqDataset(pairs[k], tok, mc.max_len) for k in ("train", "val", "test")}
    coll = lambda b: collate_s2s(b, mc.pad_id)
    loaders = {
        "train": DataLoader(ds["train"], bs, shuffle=True, collate_fn=coll),
        "val": DataLoader(ds["val"], bs, collate_fn=coll),
        "test": DataLoader(ds["test"], bs, collate_fn=coll),
    }
    scfg = cfg["seq2seq"]
    smoothing = 0.0 if args.smoke else scfg.get("label_smoothing", 0.0)
    no_repeat = 0 if args.smoke else scfg.get("no_repeat_ngram", 0)
    loss_fn = make_loss_fn(smoothing)  # used for training and early stopping
    model = Seq2Seq(mc)
    print(f"seq2seq params: {count_parameters(model):,}  sizes: " + str({k: len(v) for k, v in ds.items()}))

    ckpt = runner.work_dir("seq2seq", args.smoke) / "ckpt"
    hist = fit(model, loaders["train"], loaders["val"], loss_fn, tc, ckpt, device, resume=not (args.fresh or args.smoke))

    # greedy decoding on (up to) 200 test pairs -> ROUGE-L against the reference simplification
    test_rows = pairs["test"][:200]
    scores, copies, baseline = [], [], []
    for i in range(0, len(test_rows), 16):
        chunk = test_rows[i : i + 16]
        enc = [tok.encode(r["src"])[: mc.max_len] for r in chunk]
        L = max(map(len, enc))
        src = torch.tensor([e + [mc.pad_id] * (L - len(e)) for e in enc], device=device)
        for r, out in zip(chunk, model.greedy_decode(src, tok.bos_id, tok.eos_id, max_len=mc.max_len, no_repeat_ngram=no_repeat)):
            pred = tok.decode(out)
            scores.append(rouge_l_f1(pred, r["tgt"]))
            copies.append(rouge_l_f1(pred, r["src"]))  # how much of the output is just the input
            baseline.append(rouge_l_f1(r["src"], r["tgt"]))  # trivial baseline: output the clause unchanged

    test_loss = evaluate_loss(model, loaders["test"], make_loss_fn(0.0), device, use_amp=False)  # true NLL, no smoothing
    metrics = {
        "test_loss": test_loss,
        "test_perplexity": math.exp(test_loss),
        "rouge_l_f1_vs_reference": sum(scores) / max(len(scores), 1),
        "rouge_l_f1_copy_baseline": sum(baseline) / max(len(baseline), 1),  # clause output unchanged vs reference
        "rouge_l_f1_output_vs_source": sum(copies) / max(len(copies), 1),  # how close the output is to the clause
        "n_decoded": len(scores),
        "params": count_parameters(model),
        "wall_time_s": hist["wall_time_s"],
    }
    out = runner.out_dir("seq2seq", args.smoke)
    save_json_with_config(out / "metrics.json", metrics, {"model": mc.to_dict(), "train": tc.to_dict(), "data": "synthetic-smoke" if args.smoke else "real",
                                                       "label_smoothing": smoothing, "no_repeat_ngram": no_repeat})
    plot_loss_curves({"train": hist["train"], "val": hist["val"]}, out / "loss_curve.png", "Encoder-decoder")
    extra = [(r["src"], r["tgt"]) for r in pairs["test"][:2]]
    (out / "sanity_checks.md").write_text(seq2seq_sanity(model, tok, device, extra, no_repeat_ngram=no_repeat), encoding="utf-8")
    print(metrics, "->", out)


if __name__ == "__main__":
    main()
