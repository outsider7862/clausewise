"""Train the encoder-decoder to simplify legal clauses. `python -m phase1_transformers.train_seq2seq [--smoke]`"""
from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.logging import save_json_with_config
from common.plotting import plot_loss_curves
from common.seed import set_seed
from phase1_transformers import runner
from phase1_transformers.data import IGNORE, DenoiseDataset, Seq2SeqDataset, collate_s2s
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
    args = runner.parse_args(__doc__, extra_flags=("--no-pretrain",))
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

    pre = scfg.get("pretrain")
    use_pre = bool(pre) and not args.no_pretrain and clauses is not None
    name = "seq2seq" if use_pre else "seq2seq_no_pretrain"  # separate dirs so the two runs form a clean ablation
    resume = not (args.fresh or args.smoke)
    work = runner.work_dir(name, args.smoke)
    pre_hist, n_pre = None, 0
    if use_pre:
        pre_ds = {
            "train": DenoiseDataset([r["text"] for r in clauses["train"]], tok, mc.max_len, pre["mask_ratio"], pre["span_mean"], pre["delete_prob"], seed=cfg["train"]["seed"]),
            "val": DenoiseDataset([r["text"] for r in clauses["val"]], tok, mc.max_len, pre["mask_ratio"], pre["span_mean"], pre["delete_prob"], seed=1, static=True),
        }
        n_pre = len(pre_ds["train"])
        pre_loaders = {"train": DataLoader(pre_ds["train"], bs, shuffle=True, collate_fn=coll), "val": DataLoader(pre_ds["val"], bs, collate_fn=coll)}
        pre_tc = dataclasses.replace(tc, epochs=1 if args.smoke else pre["epochs"], lr=pre["lr"], patience=None if args.smoke else pre.get("patience"))
        print(f"pretraining on {n_pre} denoising examples (clauses, train split only)")
        pre_hist = fit(model, pre_loaders["train"], pre_loaders["val"], loss_fn, pre_tc, work / "ckpt_pretrain", device, resume=resume)
        tc = dataclasses.replace(tc, lr=pre.get("finetune_lr", tc.lr))  # fine-tune from the best pretrained weights

    hist = fit(model, loaders["train"], loaders["val"], loss_fn, tc, work / "ckpt", device, resume=resume)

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
        "pretrain": {"enabled": use_pre, "n_examples": n_pre,
                     "best_val_loss": pre_hist["best_val_loss"] if pre_hist else None,
                     "steps": pre_hist["val"][-1][0] if pre_hist else 0},
        "finetune_best_val_loss": hist["best_val_loss"],
    }
    out = runner.out_dir(name, args.smoke)
    save_json_with_config(out / "metrics.json", metrics, {"model": mc.to_dict(), "train": tc.to_dict(), "data": "synthetic-smoke" if args.smoke else "real",
                                                       "label_smoothing": smoothing, "no_repeat_ngram": no_repeat, "pretrain_cfg": pre if use_pre else None})
    plot_loss_curves({"train": hist["train"], "val": hist["val"]}, out / "loss_curve.png", "Encoder-decoder (fine-tuning)")
    if pre_hist:
        plot_loss_curves({"train": pre_hist["train"], "val": pre_hist["val"]}, out / "loss_curve_pretrain.png", "Encoder-decoder (denoising pretraining)")
    extra = [(r["src"], r["tgt"]) for r in pairs["test"][:2]]
    (out / "sanity_checks.md").write_text(seq2seq_sanity(model, tok, device, extra, no_repeat_ngram=no_repeat), encoding="utf-8")
    print(metrics, "->", out)


if __name__ == "__main__":
    main()
