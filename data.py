"""Corpus download, tokenization, vocabulary and batching utilities."""
from __future__ import annotations

import io
import random
import re
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

# Tatoeba English-French pairs (~135k), as packaged for the PyTorch NMT tutorial.
DATA_URL = "https://download.pytorch.org/tutorial/data.zip"
CORPUS_MEMBER = "data/eng-fra.txt"

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = (PAD, SOS, EOS, UNK)
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = range(4)

Pair = tuple[list[str], list[str]]


def tokenize(text: str) -> list[str]:
    """Lowercase, strip accents, and split punctuation into its own tokens."""
    text = unicodedata.normalize("NFD", text.lower().strip())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"([.!?,'])", r" \1 ", text)
    text = re.sub(r"[^a-z0-9.!?,']+", " ", text)
    return text.split()


def load_pairs(data_dir: Path, max_len: int, max_pairs: int, seed: int = 13) -> list[Pair]:
    """Download (once) and return tokenized (english, french) pairs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = data_dir / "eng-fra.txt"
    if not corpus_path.exists():
        print(f"Downloading corpus from {DATA_URL} ...")
        with urllib.request.urlopen(DATA_URL) as resp:
            archive = zipfile.ZipFile(io.BytesIO(resp.read()))
        corpus_path.write_bytes(archive.read(CORPUS_MEMBER))

    pairs: list[Pair] = []
    seen: set[str] = set()
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 2 or parts[0] in seen:
            continue
        src, tgt = tokenize(parts[0]), tokenize(parts[1])
        if 0 < len(src) <= max_len and 0 < len(tgt) <= max_len:
            seen.add(parts[0])
            pairs.append((src, tgt))

    random.Random(seed).shuffle(pairs)
    return pairs[:max_pairs]


class Vocab:
    """Bidirectional token <-> index mapping."""

    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {tok: i for i, tok in enumerate(itos)}

    @classmethod
    def build(cls, sentences: list[list[str]], min_freq: int) -> "Vocab":
        counts = Counter(tok for sent in sentences for tok in sent)
        words = sorted(w for w, c in counts.items() if c >= min_freq)
        return cls(list(SPECIALS) + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(tok, UNK_IDX) for tok in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.itos[i] for i in ids]


class PairDataset(Dataset):
    def __init__(self, pairs: list[Pair], src_vocab: Vocab, tgt_vocab: Vocab):
        self.items = [
            (
                torch.tensor(src_vocab.encode(src) + [EOS_IDX]),
                torch.tensor([SOS_IDX] + tgt_vocab.encode(tgt) + [EOS_IDX]),
            )
            for src, tgt in pairs
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate(batch):
    """Pad a batch; returns (src, src_lengths, tgt)."""
    srcs, tgts = zip(*batch)
    lengths = torch.tensor([len(s) for s in srcs])
    return (
        pad_sequence(srcs, batch_first=True, padding_value=PAD_IDX),
        lengths,
        pad_sequence(tgts, batch_first=True, padding_value=PAD_IDX),
    )
