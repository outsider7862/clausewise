"""QLoRA fine-tuning of the Phase 2 generator on the Phase 3 dataset.

What QLoRA is here: the 1.5B base model is frozen and stored in 4-bit NF4 (double quantization on), and only small LoRA
matrices are trained on top of it. For a frozen weight W the layer computes  W x + (alpha / r) * B(A x)  where A is
(r x d_in) and B is (d_out x r); B starts at zero so training begins exactly at the base model. Compute runs in fp16
(a T4 has no bf16) with LoRA weights kept in fp32 and a gradient scaler.

Loss is computed on the assistant tokens only: the system prompt, the retrieved excerpts and the question are masked
with -100, so the model is trained to produce the JSON answer, not to imitate the policy text.

Written as an explicit loop instead of a trainer class so every step is visible and the pieces we need (token-weighted
gradient accumulation, exact resume after a Colab disconnect, best-checkpoint saving) do not depend on a library API
that changes between versions. peft and bitsandbytes are used for what they are for: the adapter and the 4-bit weights.

Resume: every `save_every_steps` optimizer steps and at each epoch end the adapter, optimizer, scheduler, scaler and the
loss history are written; `--resume` continues from there. The data order of an epoch depends only on (seed, epoch), so a
resumed run sees exactly the batches an uninterrupted run would.

Outputs: adapters under DATA_ROOT/phase3/runs/<run>/ (adapter_best by validation loss, adapter_last), and
results/phase3/<run>/ (train_log.json with the config, trainable-parameter count, peak VRAM, wall time; loss_curve.png).

Run:  python -m phase3_peft.train_qlora [--run-name NAME] [--r 16 --alpha 32] [--resume] [--smoke]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import yaml

from common.logging import get_logger, save_json_with_config
from common.paths import REPO_ROOT, results_dir, subdir
from common.plotting import plot_loss_curves
from common.seed import set_seed

log = get_logger("train_qlora")
IGNORE = -100


# ------------------------------------------------------------------------------------------------ data
def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def encode_example(tok, messages: list[dict], max_len: int) -> dict | None:
    """Chat-template the conversation and mask everything except the assistant reply.

    prompt = system + user + the "assistant" header (what inference feeds the model); completion = the JSON reply plus
    the end-of-turn token. The two are tokenized separately and concatenated: the prompt ends on a clean token boundary,
    so this equals tokenizing the whole conversation. Returns None if it does not fit max_len (never truncated: cutting
    the end would cut the answer)."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template: prompt is not a prefix of the full conversation")
    completion = full[len(prompt):].rstrip("\n")  # "<json><|im_end|>"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(completion, add_special_tokens=False)["input_ids"]
    if len(p) + len(c) > max_len:
        return None
    return {"input_ids": p + c, "labels": [IGNORE] * len(p) + c}


def encode_all(tok, rows: list[dict], max_len: int) -> tuple[list[dict], int]:
    out = [e for r in rows if (e := encode_example(tok, r["messages"], max_len)) is not None]
    return out, len(rows) - len(out)


def collate(batch: list[dict], pad_id: int, device):
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        m = len(b["input_ids"])
        ids[i, :m], lab[i, :m], att[i, :m] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1  # right padding
    return ids.to(device), lab.to(device), att.to(device)


def masked_nll_sum(logits, labels):
    """Sum of token cross-entropies over unmasked (assistant) positions. logits (B,T,V), labels (B,T).
    Token t is predicted from position t-1, so shift: logits[:, :-1] against labels[:, 1:]."""
    import torch.nn.functional as F

    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=IGNORE, reduction="sum")


def n_loss_tokens(batch: list[dict]) -> int:
    return sum(sum(1 for x in b["labels"][1:] if x != IGNORE) for b in batch)


# ------------------------------------------------------------------------------------------------ model
def build_model(cfg: dict, tok, smoke: bool, device: str):
    """4-bit NF4 base + LoRA on all attention and MLP projections. Smoke: a tiny random Qwen2 on CPU, no quantization."""
    import torch
    from peft import LoraConfig, get_peft_model

    t, lo = cfg["training"], cfg["training"]["lora"]
    if smoke:
        from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config

        base = AutoModelForCausalLM.from_config(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                                            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096))
    else:
        from peft import prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        q = t["quant"]
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=q["type"], bnb_4bit_use_double_quant=q["double_quant"],
                                 bnb_4bit_compute_dtype=getattr(torch, q["compute_dtype"]))
        base = AutoModelForCausalLM.from_pretrained(t["model_id"], quantization_config=bnb, device_map={"": 0}, dtype=torch.float16)
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=t["gradient_checkpointing"],
                                               gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"], target_modules=lo["target_modules"],
                                            bias="none", task_type="CAUSAL_LM"))
    if device == "cpu":
        model.to("cpu")
    return model


def trainable_summary(model) -> dict:
    trainable, total = model.get_nb_trainable_parameters()  # peft corrects the 4-bit packed parameter count
    return {"trainable_params": int(trainable), "total_params": int(total), "trainable_percent": 100.0 * trainable / total}


def evaluate(model, batches: list[list[dict]], pad_id: int, device: str, amp: bool) -> float:
    import torch

    model.eval()
    nll, toks = 0.0, 0
    with torch.no_grad():
        for b in batches:
            ids, lab, att = collate(b, pad_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(input_ids=ids, attention_mask=att).logits
            nll += float(masked_nll_sum(logits, lab).detach())
            toks += n_loss_tokens(b)
    model.train()
    return nll / max(toks, 1)


# ------------------------------------------------------------------------------------------------ checkpoints
def save_adapter(model, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))


def load_adapter_weights(model, path: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(str(path / "adapter_model.safetensors")))


def save_state(run_dir: Path, state: dict) -> None:
    import torch

    tmp = run_dir / "state.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(run_dir / "state.pt")  # atomic: a disconnect mid-write cannot leave a corrupt state file


# ------------------------------------------------------------------------------------------------ training
def schedule_shape(n_train: int, batch_size: int, grad_accum: int, epochs: int) -> tuple[int, int]:
    """(optimizer steps per epoch, total optimizer steps). A group of `grad_accum` micro-batches is one optimizer step."""
    micro = math.ceil(n_train / batch_size)
    per_epoch = math.ceil(micro / grad_accum)
    return per_epoch, per_epoch * epochs


def epoch_groups(n_train: int, batch_size: int, grad_accum: int, seed: int, epoch: int) -> list[list[list[int]]]:
    """The batches of one epoch grouped into optimizer steps. Depends only on (seed, epoch), so a resumed run replays it exactly."""
    order = list(range(n_train))
    random.Random(seed * 1000 + epoch).shuffle(order)
    micro = [order[i:i + batch_size] for i in range(0, n_train, batch_size)]
    return [micro[i:i + grad_accum] for i in range(0, len(micro), grad_accum)]


def run_training(cfg: dict, train_rows: list[dict], val_rows: list[dict], tok, run_dir: Path, out_dir: Path, smoke: bool = False,
                 resume: bool = False, max_steps: int | None = None, eval_at_start: bool = True) -> dict:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    t = cfg["training"]
    set_seed(t["seed"])
    cuda = torch.cuda.is_available() and not smoke
    device = "cuda" if cuda else "cpu"
    run_dir.mkdir(parents=True, exist_ok=True)

    train, dropped_t = encode_all(tok, train_rows, t["max_seq_len"])
    val, dropped_v = encode_all(tok, val_rows, t["max_seq_len"])
    log.info("encoded %d train (%d over max_seq_len dropped) and %d val (%d dropped)", len(train), dropped_t, len(val), dropped_v)
    if not train:
        raise SystemExit("no training examples")
    val_batches = [val[i:i + t["batch_size"]] for i in range(0, len(val), t["batch_size"])]

    model = build_model(cfg, tok, smoke, device)
    model.train()
    summary = trainable_summary(model)
    log.info("trainable parameters: %s of %s (%.3f%%)", f"{summary['trainable_params']:,}", f"{summary['total_params']:,}", summary["trainable_percent"])

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    per_epoch, total_steps = schedule_shape(len(train), t["batch_size"], t["grad_accum"], t["epochs"])
    sched = get_cosine_schedule_with_warmup(opt, max(1, round(total_steps * t["warmup_ratio"])), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    state = {"step": 0, "history": {"train": [], "val": []}, "best_val": float("inf"), "elapsed": 0.0, "lr": []}
    if resume and (run_dir / "state.pt").exists():
        saved = torch.load(run_dir / "state.pt", map_location="cpu", weights_only=False)
        load_adapter_weights(model, run_dir / "adapter_last")
        opt.load_state_dict(saved["optimizer"]); sched.load_state_dict(saved["scheduler"]); scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        torch.set_rng_state(saved["rng"]["cpu"])
        if cuda and saved["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        log.info("resumed from step %d of %d", state["step"], total_steps)
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time() - state["elapsed"]

    def checkpoint() -> None:
        state["elapsed"] = time.time() - t0
        save_adapter(model, run_dir / "adapter_last")
        rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if cuda else None}  # dropout masks must continue the same stream
        save_state(run_dir, {"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "state": state, "rng": rng})

    def do_eval() -> None:
        v = evaluate(model, val_batches, tok.pad_token_id, device, cuda)
        state["history"]["val"].append((state["step"], v))
        log.info("step %d  val loss %.4f", state["step"], v)
        if v < state["best_val"]:
            state["best_val"] = v
            save_adapter(model, run_dir / "adapter_best")

    if eval_at_start and state["step"] == 0 and val_batches:
        do_eval()  # the untrained model's loss: the left end of the validation curve
    stop_at = min(total_steps, max_steps) if max_steps else total_steps
    while state["step"] < stop_at:
        epoch, j = divmod(state["step"], per_epoch)
        groups = epoch_groups(len(train), t["batch_size"], t["grad_accum"], t["seed"], epoch)
        group = groups[j]
        group_tokens = max(sum(n_loss_tokens([train[i] for i in mb]) for mb in group), 1)
        step_nll = 0.0
        for mb in group:  # gradient accumulation: every micro-batch loss is divided by the TOKEN count of the whole group
            ids, lab, att = collate([train[i] for i in mb], tok.pad_token_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
                logits = model(input_ids=ids, attention_mask=att).logits
            nll = masked_nll_sum(logits, lab)
            scaler.scale(nll / group_tokens).backward()
            step_nll += float(nll.detach())
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, t["grad_clip"]))
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        state["step"] += 1
        state["history"]["train"].append((state["step"], step_nll / group_tokens))
        state["lr"].append(sched.get_last_lr()[0])
        if state["step"] % 5 == 0 or state["step"] == 1:
            log.info("step %d/%d  epoch %d  loss %.4f  lr %.2e  grad_norm %.2f", state["step"], total_steps, epoch + 1, step_nll / group_tokens, state["lr"][-1], gnorm)
        epoch_end = (j == per_epoch - 1)
        if epoch_end and val_batches:
            do_eval()
        if epoch_end or state["step"] % t["save_every_steps"] == 0 or state["step"] == stop_at:
            checkpoint()

    state["elapsed"] = time.time() - t0
    result = {**summary, "steps": state["step"], "total_steps": total_steps, "steps_per_epoch": per_epoch, "n_train": len(train), "n_val": len(val),
              "dropped_over_length": {"train": dropped_t, "val": dropped_v}, "best_val_loss": state["best_val"], "wall_time_s": state["elapsed"],
              "peak_vram_gb": (torch.cuda.max_memory_allocated() / 2**30) if cuda else None, "final_train_loss": state["history"]["train"][-1][1],
              "history": state["history"], "lr": state["lr"], "device": device}
    save_json_with_config(out_dir / "train_log.json", result, {"training": t, "dataset": cfg["dataset"], "smoke": smoke})
    plot_loss_curves({"train (per optimizer step)": state["history"]["train"], "validation (per epoch)": state["history"]["val"]}, out_dir / "loss_curve.png",
                     f"QLoRA r={t['lora']['r']} alpha={t['lora']['alpha']}")
    log.info("done: %d steps, best val loss %.4f, %.0f s, peak VRAM %s GB", state["step"], state["best_val"], state["elapsed"],
             f"{result['peak_vram_gb']:.1f}" if result["peak_vram_gb"] else "n/a")
    return result


# ------------------------------------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "phase3.yaml"))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--r", type=int, default=None)
    ap.add_argument("--alpha", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-unverified", action="store_true", help="use val_unverified.jsonl when no hand-verified val.jsonl exists")
    ap.add_argument("--smoke", action="store_true", help="tiny random model on CPU, 2 optimizer steps; output goes to DATA_ROOT/smoke, never results/")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    t = cfg["training"]
    if args.r:
        t["lora"]["r"] = args.r
    if args.alpha:
        t["lora"]["alpha"] = args.alpha
    if args.epochs:
        t["epochs"] = args.epochs
    if args.smoke:
        t.update(epochs=1, grad_accum=2, max_seq_len=4096, save_every_steps=1)
        t["lora"].update(r=4, alpha=8)
    name = args.run_name or f"r{t['lora']['r']}_a{t['lora']['alpha']}"

    ds = subdir("smoke", "phase3", "dataset") if args.smoke else subdir("phase3", "dataset")
    val_path = ds / "val.jsonl"
    if not val_path.exists():
        if not (args.allow_unverified or args.smoke):
            raise SystemExit("val.jsonl (hand-verified) not found. Verify val_review.csv and run `build_dataset apply-review`, or pass --allow-unverified.")
        val_path = ds / "val_unverified.jsonl"
    train_rows, val_rows = read_jsonl(ds / "train.jsonl"), read_jsonl(val_path)
    if args.smoke:
        train_rows, val_rows = train_rows[:8], val_rows[:2]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(t["model_id"])
    run_dir = (subdir("smoke", "phase3", "runs") if args.smoke else subdir("phase3", "runs")) / name
    out_dir = (subdir("smoke", "phase3", "results") if args.smoke else results_dir("phase3")) / name
    run_training(cfg, train_rows, val_rows, tok, run_dir, out_dir, smoke=args.smoke, resume=args.resume, max_steps=2 if args.smoke else None)


if __name__ == "__main__":
    main()
