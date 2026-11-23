"""Datasets, splits and collate functions for the three Phase 1 tasks.

On-disk formats (JSONL, under DATA_ROOT/phase1/):
    clauses.jsonl  {"id", "doc_id", "text", "label", "label_source"}
                   label in LABELS or null (unlabelled clauses are still used by the language model)
    pairs.jsonl    {"id", "doc_id", "src", "tgt", "source"}   source: "plain_english" | "synthetic"

Leakage control: splits are assigned per *document* (hash of doc_id), never per clause, and exact
duplicate texts are collapsed before splitting, so a clause can not appear in train and test.
"""
from __future__ import annotations

import hashlib
import json
import re
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from phase1_transformers.tokenizer import BPETokenizer

LABELS = ["Refund", "Privacy", "Warranty", "Liability", "Other"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
IGNORE = -100


# ------------------------------------------------------------------------ io + splits
def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def split_of(group: str, fractions=(0.8, 0.1, 0.1), salt: str = "clausewise-p1") -> str:
    """Deterministic split for a group key (document id)."""
    h = int(hashlib.sha256(f"{salt}:{group}".encode()).hexdigest(), 16) % 10_000 / 10_000
    if h < fractions[0]:
        return "train"
    return "val" if h < fractions[0] + fractions[1] else "test"


_URL = re.compile(r"(https?://|www\.|\S+@\S+\.\S+|\b\w+\.(com|org|net|pk)/)", re.I)


def is_fragment(text: str) -> bool:
    """Heuristic for page chrome that is not a clause: dangling list items ("... , or"), bare headings,
    and link lists. Spot-checking showed these are unlabelable (5 of 14 teacher/human disagreements)."""
    t = text.strip()
    words = t.split()
    if t.endswith((",", ";")) or re.search(r"\b(or|and)$", t, re.I):
        return True
    if len(words) < 12 and not re.search(r"[.!?:)\"'`]$", t):  # short and no sentence ending = heading
        return True
    return len(_URL.findall(t)) >= 3  # link list


def drop_fragments(rows: list[dict], text_key: str = "text") -> list[dict]:
    kept = [r for r in rows if not is_fragment(r[text_key])]
    print(f"fragment filter: kept {len(kept)}/{len(rows)} rows ({len(rows) - len(kept)} dropped)")
    return kept


def split_records(rows: list[dict], text_key: str, group_key: str = "doc_id") -> dict[str, list[dict]]:
    """Drop exact-duplicate texts, then split by document."""
    seen, out = set(), {"train": [], "val": [], "test": []}
    for r in rows:
        k = _norm(r[text_key])
        if k in seen:
            continue
        seen.add(k)
        out[split_of(r.get(group_key) or k)].append(r)
    return out


# ----------------------------------------------------------------------------- tasks
class ClsDataset(Dataset):
    """[CLS] clause tokens -> label id."""

    def __init__(self, rows: list[dict], tok: BPETokenizer, max_len: int):
        self.items = []
        for r in rows:
            if r.get("label") not in LABEL2ID:
                continue
            ids = [tok.cls_id] + tok.encode(r["text"])[: max_len - 1]
            self.items.append((ids, LABEL2ID[r["label"]]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_cls(batch, pad_id: int = 0) -> dict:
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    for i, (x, _) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
    return {"ids": ids, "label": torch.tensor([y for _, y in batch])}


class LMDataset(Dataset):
    """Clauses packed into one token stream ([BOS] clause [EOS] ...) and cut into fixed windows.

    Each item is a window of max_len + 1 tokens: inputs = w[:-1], targets = w[1:].
    """

    def __init__(self, texts: list[str], tok: BPETokenizer, max_len: int):
        stream: list[int] = []
        for t in texts:
            stream += tok.encode(t, add_special=True)
        n = max_len + 1
        self.windows = [stream[i : i + n] for i in range(0, max(len(stream) - n, 0) + 1, max_len) if len(stream[i : i + n]) == n]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        return self.windows[i]


def collate_lm(batch) -> dict:
    w = torch.tensor(batch, dtype=torch.long)
    return {"ids": w[:, :-1], "labels": w[:, 1:]}


class Seq2SeqDataset(Dataset):
    """src clause -> plain-English target.  tgt_in = [BOS] y ;  labels = y [EOS]  (shifted right)."""

    def __init__(self, rows: list[dict], tok: BPETokenizer, max_len: int):
        self.items = []
        for r in rows:
            src = tok.encode(r["src"])[:max_len]
            tgt = tok.encode(r["tgt"])[: max_len - 1]
            if src and tgt:
                self.items.append((src, [tok.bos_id] + tgt, tgt + [tok.eos_id]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class DenoiseDataset(Dataset):
    """BART-style denoising pairs built from raw clauses: src = a corrupted clause, target = the original clause.

    Corruption (on token ids): text infilling (a span of ~span_mean tokens is replaced by ONE mask token) plus
    random token deletion. To rebuild the clause the model must read the corrupted source through cross-attention,
    which is what the simplification model failed to learn from ~1.9k pairs alone. The mask token is [SEP], unused
    elsewhere in seq2seq data (the tokenizer has no dedicated mask id and changing its vocab would invalidate
    every saved model). static=True fixes the noise once (used for validation so val loss is comparable)."""

    def __init__(self, texts: list[str], tok: BPETokenizer, max_len: int, mask_ratio: float = 0.3,
                 span_mean: float = 3.0, delete_prob: float = 0.05, seed: int = 0, static: bool = False):
        self.tok, self.mask_id = tok, tok.sep_id
        self.mask_ratio, self.span_mean, self.delete_prob = mask_ratio, span_mean, delete_prob
        self.rng = random.Random(seed)
        self.clean = [ids for ids in (tok.encode(t)[: max_len - 1] for t in texts) if len(ids) >= 4]
        self.cache = [self._make(ids) for ids in self.clean] if static else None

    def noise(self, ids: list[int]) -> list[int]:
        out, i, n = [], 0, len(ids)
        start_p = self.mask_ratio / self.span_mean  # chance a span starts at each position
        while i < n:
            r = self.rng.random()
            if r < start_p:
                out.append(self.mask_id)
                i += max(1, min(n - i, round(self.rng.expovariate(1.0 / self.span_mean))))
            elif r < start_p + self.delete_prob:
                i += 1
            else:
                out.append(ids[i])
                i += 1
        return out or [self.mask_id]

    def _make(self, ids: list[int]):
        return (self.noise(ids), [self.tok.bos_id] + ids, ids + [self.tok.eos_id])

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, i):
        return self.cache[i] if self.cache is not None else self._make(self.clean[i])


def collate_s2s(batch, pad_id: int = 0) -> dict:
    B = len(batch)
    S, T = max(len(s) for s, _, _ in batch), max(len(t) for _, t, _ in batch)
    src = torch.full((B, S), pad_id, dtype=torch.long)
    tin = torch.full((B, T), pad_id, dtype=torch.long)
    lab = torch.full((B, T), IGNORE, dtype=torch.long)
    for i, (s, t, y) in enumerate(batch):
        src[i, : len(s)], tin[i, : len(t)], lab[i, : len(y)] = torch.tensor(s), torch.tensor(t), torch.tensor(y)
    return {"src": src, "tgt_in": tin, "labels": lab}


# ------------------------------------------------------------- synthetic smoke data
# Template-generated toy data used ONLY by --smoke runs and unit tests. It never feeds a real result.
_T = {
    "Refund": ["You may return {x} within {n} days of delivery for a full refund.", "Refunds are issued to the original payment method within {n} days."],
    "Privacy": ["We collect your {x} and may share it with advertising partners.", "Your personal data is stored for {n} months and used to improve our services."],
    "Warranty": ["This product is covered against defects in {x} for {n} months from purchase.", "The limited warranty does not cover damage caused by misuse of {x}."],
    "Liability": ["We are not liable for any indirect damages arising from your use of {x}.", "Our total liability is limited to the amount you paid in the last {n} months."],
    "Other": ["These terms are governed by the laws of {x}.", "We may update these terms from time to time by posting a notice."],
}
_X = ["headphones", "the device", "your account", "location data", "the battery", "the screen", "orders", "the app"]


def synthetic_clauses(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        lab = LABELS[i % len(LABELS)]
        text = rng.choice(_T[lab]).format(x=rng.choice(_X), n=rng.choice([7, 14, 30, 60]))
        rows.append({"id": f"syn{i}", "doc_id": f"syn-doc{i // 4}", "text": text + f" Clause {i}.", "label": lab, "label_source": "synthetic"})
    return rows


def synthetic_pairs(n: int, seed: int = 0) -> list[dict]:
    rows = []
    for i, c in enumerate(synthetic_clauses(n, seed)):
        rows.append({"id": f"synp{i}", "doc_id": c["doc_id"], "src": c["text"], "tgt": "In plain words: " + c["text"].lower(), "source": "synthetic"})
    return rows
