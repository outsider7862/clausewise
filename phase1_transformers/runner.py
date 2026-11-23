"""Shared plumbing for the three Phase 1 training scripts: config, device, data, tokenizer."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from common.paths import REPO_ROOT, results_dir, subdir
from phase1_transformers.data import drop_fragments, load_jsonl, save_jsonl, split_records, synthetic_clauses, synthetic_pairs
from phase1_transformers.models import ModelConfig
from phase1_transformers.tokenizer import BPETokenizer
from phase1_transformers.trainer import TrainConfig


def parse_args(description: str, extra_flags: tuple[str, ...] = ()) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    for flag in extra_flags:  # e.g. "--no-pretrain"
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic run on CPU (<2 min); not a result")
    ap.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint")
    return ap.parse_args()


def load_config(smoke: bool) -> dict:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "phase1.yaml").read_text(encoding="utf-8"))
    if smoke:
        cfg["_smoke"] = True
        s = cfg["smoke"]
        cfg["tokenizer"]["vocab_size"] = s["vocab_size"]
        cfg["model"] = {**cfg["model"], **s["model"]}
        for k in ("encoder", "decoder", "seq2seq"):
            cfg[k] = {**cfg[k], "epochs": 1, "batch_size": s["batch_size"]}
    return cfg


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_config(cfg: dict, tok: BPETokenizer, n_classes: int = 5, variant: str | None = None) -> ModelConfig:
    """Shared model settings; a variant section may override dropout (the encoder overfits and uses more)."""
    m = dict(cfg["model"])
    if variant and "dropout" in cfg.get(variant, {}) and not cfg.get("_smoke"):
        m["dropout"] = cfg[variant]["dropout"]
    return ModelConfig(vocab_size=len(tok), n_classes=n_classes, **m)


def train_config(cfg: dict, variant: str, smoke: bool) -> TrainConfig:
    v, t = cfg[variant], cfg["train"]
    return TrainConfig(
        epochs=v["epochs"], lr=v["lr"], weight_decay=t["weight_decay"], warmup_frac=t["warmup_frac"],
        grad_clip=t["grad_clip"], eval_every=t["eval_every"], seed=t["seed"],
        max_steps=cfg["smoke"]["max_steps"] if smoke else None, patience=None if smoke else v.get("patience"), log_every=1 if smoke else 20,
    )


def work_dir(variant: str, smoke: bool) -> Path:
    """Checkpoints, tokenizer and (in smoke mode) outputs. Smoke never touches results/."""
    return subdir("smoke" if smoke else "phase1", variant)


def out_dir(variant: str, smoke: bool) -> Path:
    return (subdir("smoke", variant, "results") if smoke else results_dir("phase1", variant))


def load_data(smoke: bool, n_smoke: int = 120) -> tuple[dict, dict]:
    """Returns (clauses_by_split, pairs_by_split). Real data: DATA_ROOT/phase1/{clauses,pairs}.jsonl."""
    if smoke:
        return split_records(synthetic_clauses(n_smoke), "text"), split_records(synthetic_pairs(n_smoke), "src")
    root = subdir("phase1")
    clauses_p, pairs_p = root / "clauses.jsonl", root / "pairs.jsonl"
    clauses = split_records(drop_fragments(load_jsonl(clauses_p)), "text") if clauses_p.exists() else None
    pairs = split_records(load_jsonl(pairs_p), "src") if pairs_p.exists() else None
    return clauses, pairs


def get_tokenizer(cfg: dict, clauses: dict | None, pairs: dict | None, smoke: bool) -> BPETokenizer:
    """One tokenizer shared by all three models, trained on the TRAIN splits only (no test leakage)."""
    path = (subdir("smoke") if smoke else subdir("phase1")) / "tokenizer.json"
    if path.exists() and not smoke:
        return BPETokenizer.load(path)
    texts = [r["text"] for r in (clauses or {}).get("train", [])]
    for r in (pairs or {}).get("train", []):
        texts += [r["src"], r["tgt"]]
    tcfg = cfg["tokenizer"]
    tok = BPETokenizer.train(texts, tcfg["vocab_size"], tcfg["min_char_count"], tcfg.get("max_chars"))
    tok.save(path)
    return tok
