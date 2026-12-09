"""Load a trained checkpoint and translate sentences with attention weights."""
from __future__ import annotations

from pathlib import Path

import torch

from data import EOS, EOS_IDX, Vocab, tokenize
from model import ModelConfig, Seq2Seq


class Translator:
    def __init__(self, checkpoint: Path, device: str = "cpu"):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
        self.device = torch.device(device)
        self.src_vocab = Vocab(ckpt["src_itos"])
        self.tgt_vocab = Vocab(ckpt["tgt_itos"])
        self.max_len = ckpt["max_len"]
        self.cfg = ModelConfig(**ckpt["config"])
        self.model = Seq2Seq(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def translate(self, sentence: str) -> dict:
        src_tokens = tokenize(sentence)[: self.max_len * 2]
        src_ids = self.src_vocab.encode(src_tokens) + [EOS_IDX]
        src = torch.tensor([src_ids], device=self.device)
        out_ids, attn = self.model.greedy_decode(src, max_len=self.max_len * 2)

        unknown = [t for t, i in zip(src_tokens, src_ids) if self.src_vocab.itos[i] == "<unk>"]
        return {
            "source_tokens": src_tokens + [EOS],
            "target_tokens": self.tgt_vocab.decode(out_ids),
            "attention": attn.permute(1, 0, 2).cpu().round(decimals=4).tolist(),
            "num_heads": self.cfg.num_heads,
            "unknown_tokens": unknown,
        }
