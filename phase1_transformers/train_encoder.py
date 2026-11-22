"""Train the encoder-only clause-intent classifier. `python -m phase1_transformers.train_encoder [--smoke]`"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from common.logging import save_json_with_config
from common.plotting import plot_confusion_matrix, plot_loss_curves
from common.seed import set_seed
from phase1_transformers import runner
from phase1_transformers.data import LABELS, ClsDataset, collate_cls
from phase1_transformers.models import EncoderClassifier, count_parameters
from phase1_transformers.sanity_checks import classification_sanity
from phase1_transformers.trainer import fit


def class_weights(labels: list[int], n_classes: int, power: float) -> torch.Tensor:
    """(N / (K * n_c)) ** power, rescaled so the average weight over training samples is 1.
    power=0 -> plain CE, 1 -> fully balanced, 0.5 -> a compromise that avoids over-boosting tiny classes."""
    n = np.bincount(labels, minlength=n_classes).astype(float)
    w = np.where(n > 0, (len(labels) / (n_classes * np.maximum(n, 1))) ** power, 0.0)
    w = w / ((n * w).sum() / len(labels))
    return torch.tensor(w, dtype=torch.float32)


def make_loss_fn(weights: torch.Tensor, smoothing: float):
    def loss_fn(model, batch):
        logits = model(batch["ids"]).float()
        loss = F.cross_entropy(logits, batch["label"], weight=weights.to(logits.device),
                               label_smoothing=smoothing, reduction="sum")
        return loss, batch["label"].numel()
    return loss_fn


def main() -> None:
    args = runner.parse_args(__doc__)
    cfg = runner.load_config(args.smoke)
    set_seed(cfg["train"]["seed"])
    device = runner.get_device()
    clauses, pairs = runner.load_data(args.smoke)
    if clauses is None:
        raise SystemExit("DATA_ROOT/phase1/clauses.jsonl not found; build the clause pool first")
    tok = runner.get_tokenizer(cfg, clauses, pairs, args.smoke)
    mc = runner.model_config(cfg, tok, n_classes=len(LABELS), variant="encoder")
    tc = runner.train_config(cfg, "encoder", args.smoke)
    bs = cfg["encoder"]["batch_size"]

    ds = {k: ClsDataset(clauses[k], tok, mc.max_len) for k in ("train", "val", "test")}
    coll = lambda b: collate_cls(b, mc.pad_id)
    loaders = {
        "train": DataLoader(ds["train"], bs, shuffle=True, collate_fn=coll),
        "val": DataLoader(ds["val"], bs, collate_fn=coll),
        "test": DataLoader(ds["test"], bs, collate_fn=coll),
    }
    ecfg = cfg["encoder"]
    smoothing = 0.0 if args.smoke else ecfg.get("label_smoothing", 0.0)
    weights = class_weights([y for _, y in ds["train"].items], len(LABELS), 0.0 if args.smoke else ecfg.get("class_weight_power", 0.0))
    loss_fn = make_loss_fn(weights, smoothing)
    model = EncoderClassifier(mc)
    print(f"encoder params: {count_parameters(model):,}  sizes: " + str({k: len(v) for k, v in ds.items()}))

    ckpt = runner.work_dir("encoder", args.smoke) / "ckpt"
    hist = fit(model, loaders["train"], loaders["val"], loss_fn, tc, ckpt, device, resume=not (args.fresh or args.smoke))

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for b in loaders["test"]:
            y_pred += model(b["ids"].to(device)).argmax(-1).tolist()
            y_true += b["label"].tolist()
    ids = list(range(len(LABELS)))
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    metrics = {
        "n_test": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=ids, zero_division=0),
        "per_class_f1": dict(zip(LABELS, f1_score(y_true, y_pred, average=None, labels=ids, zero_division=0).tolist())),
        "class_counts_train": {l: sum(1 for _, y in ds["train"].items if y == i) for i, l in enumerate(LABELS)},
        "confusion_matrix": cm.tolist(),
        "labels": LABELS,
        "params": count_parameters(model),
        "best_val_loss": hist["best_val_loss"],
        "wall_time_s": hist["wall_time_s"],
    }
    out = runner.out_dir("encoder", args.smoke)
    save_json_with_config(out / "metrics.json", metrics, {"model": mc.to_dict(), "train": tc.to_dict(), "data": "synthetic-smoke" if args.smoke else "real",
                                                       "label_smoothing": smoothing, "class_weights": dict(zip(LABELS, weights.tolist()))})
    plot_loss_curves({"train": hist["train"], "val": hist["val"]}, out / "loss_curve.png", "Encoder classifier")
    plot_confusion_matrix(np.array(cm), LABELS, out / "confusion_matrix.png", "Encoder: clause intent (test)")
    (out / "sanity_checks.md").write_text(classification_sanity(model, tok, device), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("n_test", "accuracy", "macro_f1")}, indent=2), "->", out)


if __name__ == "__main__":
    main()
