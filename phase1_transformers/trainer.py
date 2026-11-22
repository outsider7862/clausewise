"""Generic training loop shared by the three Phase 1 models.

AdamW, linear warmup + cosine decay, gradient clipping at 1.0, fp16 autocast with a GradScaler
on GPU (T4 has no bf16), best-checkpoint saving and resume (free Colab sessions disconnect).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

from common.logging import get_logger

log = get_logger("trainer")


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.1
    grad_clip: float = 1.0
    log_every: int = 20
    eval_every: int = 200  # steps; validation also runs at the end of every epoch
    max_steps: int | None = None  # hard cap (used by --smoke)
    patience: int | None = None  # early stopping: stop after this many validations without a new best val loss
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def _lr_lambda(total_steps: int, warmup: int, min_frac: float):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    return f


def _to_device(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader, loss_fn: Callable, device, use_amp: bool) -> float:
    """Token/sample-weighted mean validation loss. loss_fn returns (sum_loss, n_items)."""
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            s, k = loss_fn(model, _to_device(batch, device))
        total += float(s)
        n += int(k)
    model.train(was_training)
    return total / max(n, 1)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: Callable,  # (model, batch) -> (sum_loss_tensor, n_items)
    cfg: TrainConfig,
    ckpt_dir: str | Path,
    device: torch.device,
    resume: bool = True,
) -> dict:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda"
    model.to(device)

    steps_per_epoch = len(train_loader)
    total_steps = cfg.epochs * steps_per_epoch
    if cfg.max_steps:
        total_steps = min(total_steps, cfg.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(total_steps, max(1, int(cfg.warmup_frac * total_steps)), cfg.min_lr_frac)
    )
    scaler = torch.amp.GradScaler(enabled=use_amp)

    step, start_epoch = 0, 0
    history = {"train": [], "val": []}
    best, bad = float("inf"), 0  # bad = consecutive validations without improvement
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    if resume and last_path.exists():
        st = torch.load(last_path, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        step, start_epoch, history, best = st["step"], st["epoch"], st["history"], st["best"]
        bad = st.get("bad", 0)
        log.info("resumed from %s at step %d (epoch %d)", last_path, step, start_epoch)

    def save_last(epoch: int) -> None:
        torch.save(
            {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "scaler": scaler.state_dict(), "step": step, "epoch": epoch, "history": history, "best": best, "bad": bad},
            last_path,
        )

    def validate() -> None:
        nonlocal best, bad
        v = evaluate_loss(model, val_loader, loss_fn, device, use_amp)
        history["val"].append((step, v))
        if v < best:
            best, bad = v, 0
            torch.save({"model": model.state_dict()}, best_path)
        else:
            bad += 1
        log.info("step %d  val_loss %.4f  (best %.4f)", step, v, best)

    def should_stop() -> bool:
        return bool(cfg.patience) and bad >= cfg.patience

    t0, run, run_n = time.time(), 0.0, 0
    model.train()
    done = step >= total_steps or should_stop()
    for epoch in range(start_epoch, cfg.epochs):
        if done:
            break
        for batch in train_loader:
            batch = _to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                s, k = loss_fn(model, batch)
                loss = s / max(int(k), 1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run, run_n = run + loss.item(), run_n + 1
            if step % cfg.log_every == 0:
                history["train"].append((step, run / run_n))
                log.info("epoch %d step %d  train_loss %.4f  lr %.2e", epoch, step, run / run_n, sched.get_last_lr()[0])
                run, run_n = 0.0, 0
            if step % cfg.eval_every == 0:
                validate()
                if should_stop():
                    log.info("early stopping: no val improvement in %d validations (best %.4f)", cfg.patience, best)
                    done = True
                    break
            if step >= total_steps:
                done = True
                break
        if run_n:
            history["train"].append((step, run / run_n))
            run, run_n = 0.0, 0
        if not history["val"] or history["val"][-1][0] != step:  # don't validate twice at the same step
            validate()
        if should_stop() and not done:
            log.info("early stopping: no val improvement in %d validations (best %.4f)", cfg.patience, best)
            done = True
        save_last(epoch + 1)
    if not history["val"] or history["val"][-1][0] != step:
        validate()
        save_last(cfg.epochs)

    history["wall_time_s"] = time.time() - t0
    history["best_val_loss"] = best
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])  # leave model at its best
    return history
