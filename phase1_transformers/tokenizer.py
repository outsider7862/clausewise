"""Byte-pair-encoding tokenizer implemented from scratch (no HF tokenizers).

Algorithm: Sennrich et al. (2016) BPE with a SentencePiece-style word-start marker.

1. Normalise whitespace to single spaces, then split text into "pre-tokens": runs of letters,
   runs of digits, or runs of other symbols, each carrying its leading space as the marker "▁".
   Example: "Refunds within 30 days." -> ["Refunds", "▁within", "▁30", "▁days", "."]
2. Every pre-token starts as a sequence of single characters.
3. Repeatedly merge the most frequent adjacent symbol pair across the corpus until the vocabulary
   reaches the target size. The ordered merge list *is* the model.
4. Encoding applies the learned merges to a pre-token greedily by merge rank (lowest rank first).

Decoding is lossless up to whitespace normalisation: join the pieces and turn "▁" into a space.
Characters never seen in training map to [UNK].

Training uses an incremental pair-count index (only words containing the merged pair are
updated), which keeps pure-Python training practical on a few MB of text. For larger corpora,
``train`` accepts ``max_chars`` to subsample.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

WORD_START = "▁"
SPECIALS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[CLS]", "[SEP]"]  # PAD must be id 0
_PRETOKEN_RE = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\w\s]+| ?_+", re.UNICODE)


def pretokenize(text: str) -> list[str]:
    """Normalise whitespace and split into pre-tokens with the leading space as '▁'."""
    text = " ".join(text.split())
    return [p.replace(" ", WORD_START, 1) if p.startswith(" ") else p for p in _PRETOKEN_RE.findall(text)]


class BPETokenizer:
    def __init__(self, vocab: list[str] | None = None, merges: list[tuple[str, str]] | None = None):
        self.vocab: list[str] = vocab or list(SPECIALS)
        self.merges: list[tuple[str, str]] = merges or []
        self._refresh()

    def _refresh(self) -> None:
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.ranks = {pair: r for r, pair in enumerate(self.merges)}
        self._cache: dict[str, list[str]] = {}

    # -- special ids ----------------------------------------------------------------
    pad_id, unk_id, bos_id, eos_id, cls_id, sep_id = 0, 1, 2, 3, 4, 5

    def __len__(self) -> int:
        return len(self.vocab)

    # -- training -------------------------------------------------------------------
    @classmethod
    def train(
        cls, texts, vocab_size: int = 8000, min_char_count: int = 2, max_chars: int | None = None
    ) -> "BPETokenizer":
        word_freq: Counter[str] = Counter()
        seen = 0
        for t in texts:
            if max_chars is not None and seen >= max_chars:
                break
            seen += len(t)
            word_freq.update(pretokenize(t))

        char_freq: Counter[str] = Counter()
        for w, f in word_freq.items():
            for ch in w:
                char_freq[ch] += f
        alphabet = sorted(c for c, f in char_freq.items() if f >= min_char_count)
        keep = set(alphabet)

        words = [[ch for ch in w if ch in keep] for w in word_freq]
        freqs = list(word_freq.values())

        pair_counts: Counter[tuple[str, str]] = Counter()
        pair_words: dict[tuple[str, str], set[int]] = defaultdict(set)
        for i, syms in enumerate(words):
            for a, b in zip(syms, syms[1:]):
                pair_counts[(a, b)] += freqs[i]
                pair_words[(a, b)].add(i)

        vocab = list(SPECIALS) + alphabet
        merges: list[tuple[str, str]] = []
        while len(vocab) < vocab_size and pair_counts:
            (a, b), count = pair_counts.most_common(1)[0]
            if count < 2:
                break
            new_sym = a + b
            merges.append((a, b))
            vocab.append(new_sym)
            for i in list(pair_words[(a, b)]):
                syms = words[i]
                # remove this word's old pair contributions
                for p in zip(syms, syms[1:]):
                    pair_counts[p] -= freqs[i]
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                # apply the merge left to right
                out, j = [], 0
                while j < len(syms):
                    if j < len(syms) - 1 and syms[j] == a and syms[j + 1] == b:
                        out.append(new_sym)
                        j += 2
                    else:
                        out.append(syms[j])
                        j += 1
                words[i] = out
                for p in zip(out, out[1:]):
                    pair_counts[p] += freqs[i]
                    pair_words[p].add(i)
            pair_words.pop((a, b), None)
            pair_counts.pop((a, b), None)
        return cls(vocab, merges)

    # -- encode / decode ------------------------------------------------------------
    def _bpe(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        syms = [c for c in word]
        while len(syms) > 1:
            pairs = [(self.ranks.get(p, 1 << 30), i) for i, p in enumerate(zip(syms, syms[1:]))]
            rank, i = min(pairs)
            if rank == 1 << 30:
                break
            syms = syms[:i] + [syms[i] + syms[i + 1]] + syms[i + 2 :]
        self._cache[word] = syms
        return syms

    def encode(self, text: str, add_special: bool = False) -> list[int]:
        """Text -> ids. With add_special=True wraps as [BOS] ... [EOS]."""
        ids = [self.token_to_id.get(s, self.unk_id) for w in pretokenize(text) for s in self._bpe(w)]
        return [self.bos_id] + ids + [self.eos_id] if add_special else ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        pieces = []
        for i in ids:
            tok = self.vocab[i] if 0 <= i < len(self.vocab) else "[UNK]"
            if skip_special and tok in SPECIALS:
                continue
            pieces.append(tok)
        return "".join(pieces).replace(WORD_START, " ").strip()

    # -- persistence ----------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"vocab": self.vocab, "merges": self.merges}, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["vocab"], [tuple(m) for m in d["merges"]])
