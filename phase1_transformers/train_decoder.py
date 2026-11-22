"""Train the decoder-only language model on policy clauses. `python -m phase1_transformers.train_decoder [--smoke]`"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.logging import save_json_with_config
from common.plotting import plot_loss_curves
from common.seed import set_seed
from phase1_transformers import runner
from phase1_transformers.data import LMDataset, collate_lm
from phase1_transformers.models import DecoderLM, count_parameters
from phase1_transformers.sanity_checks import lm_sanity
from phase1_transformers.trainer import evaluate_loss, fit


def loss_fn(model, batch):
    logits = model(batch["ids"])  # (B, T, V)
    return F.cross_entropy(logits.float().flatten(0, 1), batch["labels"].flatten(), reduction="sum"), batch["labels"].numel()


def main() -> None:
    args = runner.parse_args(__doc__)
    cfg = runner.load_config(args.smoke)
    set_seed(cfg["train"]["seed"])
    device = runner.get_device()
    clauses, pairs = runner.load_data(args.smoke)
    if clauses is None:
        raise SystemExit("DATA_ROOT/phase1/clauses.jsonl not found; build the clause pool first")
    tok = runner.get_tokenizer(cfg, clauses, pairs, args.smoke)
    mc = runner.model_config(cfg, tok)
    tc = runner.train_config(cfg, "decoder", args.smoke)
    bs = cfg["decoder"]["batch_size"]

    ds = {k: LMDataset([r["text"] for r in clauses[k]], tok, mc.max_len) for k in ("train", "val", "test")}
    loaders = {
        "train": DataLoader(ds["train"], bs, shuffle=True, collate_fn=collate_lm),
        "val": DataLoader(ds["val"], bs, collate_fn=collate_lm),
        "test": DataLoader(ds["test"], bs, collate_fn=collate_lm),
    }
    model = DecoderLM(mc)
    print(f"decoder params: {count_parameters(model):,}  windows: " + str({k: len(v) for k, v in ds.items()}))

    ckpt = runner.work_dir("decoder", args.smoke) / "ckpt"
    hist = fit(model, loaders["train"], loaders["val"], loss_fn, tc, ckpt, device, resume=not (args.fresh or args.smoke))

    test_loss = evaluate_loss(model, loaders["test"], loss_fn, device, use_amp=False)
    metrics = {
        "test_loss": test_loss,
        "test_perplexity": math.exp(test_loss),
        "val_perplexity": math.exp(hist["best_val_loss"]),
        "uniform_baseline_perplexity": len(tok),
        "params": count_parameters(model),
        "wall_time_s": hist["wall_time_s"],
    }
    out = runner.out_dir("decoder", args.smoke)
    save_json_with_config(out / "metrics.json", metrics, {"model": mc.to_dict(), "train": tc.to_dict(), "data": "synthetic-smoke" if args.smoke else "real"})
    plot_loss_curves({"train": hist["train"], "val": hist["val"]}, out / "loss_curve.png", "Decoder LM")
    (out / "sanity_checks.md").write_text(lm_sanity(model, tok, device), encoding="utf-8")
    print(metrics, "->", out)


if __name__ == "__main__":
    main()
