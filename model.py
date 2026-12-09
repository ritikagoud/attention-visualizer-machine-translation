"""GRU encoder-decoder with multi-head additive (Bahdanau-style) attention."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import EOS_IDX, PAD_IDX, SOS_IDX


@dataclass
class ModelConfig:
    src_vocab_size: int
    tgt_vocab_size: int
    emb_dim: int = 256
    hidden_dim: int = 256
    num_heads: int = 4
    head_dim: int = 64
    dropout: float = 0.2

    def to_dict(self) -> dict:
        return asdict(self)


class Encoder(nn.Module):
    """Bidirectional GRU; returns per-token states (2H) and an initial decoder state (H)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embedding = nn.Embedding(cfg.src_vocab_size, cfg.emb_dim, padding_idx=PAD_IDX)
        self.rnn = nn.GRU(cfg.emb_dim, cfg.hidden_dim, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * cfg.hidden_dim, cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, src: torch.Tensor, lengths: torch.Tensor):
        embedded = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, hidden = self.rnn(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src.size(1))
        # hidden: (2, B, H) -> concat directions -> (1, B, H)
        init = torch.tanh(self.bridge(torch.cat([hidden[0], hidden[1]], dim=-1))).unsqueeze(0)
        return outputs, init


class MultiHeadAdditiveAttention(nn.Module):
    """
    Each head h scores source position s with  v_h . tanh(W_q^h q + W_k^h k_s).
    Heads attend independently over the encoder states; their contexts are
    concatenated and projected back to the decoder size.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.num_heads, self.head_dim = cfg.num_heads, cfg.head_dim
        proj = cfg.num_heads * cfg.head_dim
        self.query_proj = nn.Linear(cfg.hidden_dim, proj, bias=False)
        self.key_proj = nn.Linear(2 * cfg.hidden_dim, proj)
        self.score_vec = nn.Parameter(torch.randn(cfg.num_heads, cfg.head_dim) * cfg.head_dim**-0.5)
        self.out_proj = nn.Linear(cfg.num_heads * 2 * cfg.hidden_dim, cfg.hidden_dim)

    def project_keys(self, enc_out: torch.Tensor) -> torch.Tensor:
        """Precompute key projections once per sentence: (B, S, heads, d)."""
        b, s, _ = enc_out.shape
        return self.key_proj(enc_out).view(b, s, self.num_heads, self.head_dim)

    def forward(self, query, keys, enc_out, mask):
        """
        query (B, H), keys (B, S, heads, d), enc_out (B, S, 2H), mask (B, S) True = real token.
        Returns context (B, H) and weights (B, heads, S).
        """
        b = query.size(0)
        q = self.query_proj(query).view(b, 1, self.num_heads, self.head_dim)
        scores = (torch.tanh(q + keys) * self.score_vec).sum(-1)          # (B, S, heads)
        scores = scores.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        weights = F.softmax(scores, dim=1).transpose(1, 2)                # (B, heads, S)
        context = torch.bmm(weights, enc_out).reshape(b, -1)              # (B, heads*2H)
        return self.out_proj(context), weights


class Decoder(nn.Module):
    """GRU decoder with input feeding: the previous attentional context is fed back in."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embedding = nn.Embedding(cfg.tgt_vocab_size, cfg.emb_dim, padding_idx=PAD_IDX)
        self.rnn = nn.GRU(cfg.emb_dim + cfg.hidden_dim, cfg.hidden_dim, batch_first=True)
        self.attention = MultiHeadAdditiveAttention(cfg)
        self.combine = nn.Linear(2 * cfg.hidden_dim, cfg.hidden_dim)
        self.out = nn.Linear(cfg.hidden_dim, cfg.tgt_vocab_size)
        self.dropout = nn.Dropout(cfg.dropout)

    def step(self, token, hidden, prev_attn_vec, keys, enc_out, mask):
        embedded = self.dropout(self.embedding(token))                    # (B, E)
        rnn_in = torch.cat([embedded, prev_attn_vec], dim=-1).unsqueeze(1)
        output, hidden = self.rnn(rnn_in, hidden)
        output = output.squeeze(1)
        context, weights = self.attention(output, keys, enc_out, mask)
        attn_vec = torch.tanh(self.combine(torch.cat([output, context], dim=-1)))
        logits = self.out(self.dropout(attn_vec))
        return logits, hidden, attn_vec, weights


class Seq2Seq(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

    def _encode(self, src, lengths):
        enc_out, hidden = self.encoder(src, lengths)
        keys = self.decoder.attention.project_keys(enc_out)
        mask = src != PAD_IDX
        attn_vec = enc_out.new_zeros(src.size(0), self.cfg.hidden_dim)
        return enc_out, keys, mask, hidden, attn_vec

    def forward(self, src, lengths, tgt_in):
        """Teacher-forced decoding. Returns logits (B, T, V)."""
        enc_out, keys, mask, hidden, attn_vec = self._encode(src, lengths)
        logits = []
        for t in range(tgt_in.size(1)):
            step_logits, hidden, attn_vec, _ = self.decoder.step(
                tgt_in[:, t], hidden, attn_vec, keys, enc_out, mask
            )
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, max_len: int = 30):
        """Decode one sentence (src: (1, S)). Returns token ids and attention (T, heads, S)."""
        lengths = torch.tensor([src.size(1)])
        enc_out, keys, mask, hidden, attn_vec = self._encode(src, lengths)
        token = torch.tensor([SOS_IDX], device=src.device)
        ids, attentions = [], []
        for _ in range(max_len):
            logits, hidden, attn_vec, weights = self.decoder.step(
                token, hidden, attn_vec, keys, enc_out, mask
            )
            token = logits.argmax(-1)
            ids.append(token.item())
            attentions.append(weights[0])
            if token.item() == EOS_IDX:
                break
        return ids, torch.stack(attentions)
