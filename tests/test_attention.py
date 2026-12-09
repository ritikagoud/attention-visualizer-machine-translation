import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import EOS_IDX, SOS_IDX, Vocab, collate, tokenize
from model import ModelConfig, Seq2Seq


def test_tokenize_and_vocabulary():
    words = tokenize('Bonjour, Ça va?')
    assert words == ['bonjour', ',', 'ca', 'va', '?']
    vocab = Vocab.build([words], 1)
    assert vocab.decode(vocab.encode(words)) == words


def test_forward_and_attention_mask():
    torch.manual_seed(7)
    cfg = ModelConfig(src_vocab_size=15, tgt_vocab_size=17,
                      emb_dim=12, hidden_dim=16, num_heads=2, head_dim=8, dropout=0)
    model = Seq2Seq(cfg)
    model.eval()
    src = torch.tensor([[4, 5, EOS_IDX, 0], [6, 7, 8, EOS_IDX]])
    lengths = torch.tensor([3, 4])
    tgt = torch.tensor([[SOS_IDX, 4, 5], [SOS_IDX, 6, 7]])
    logits = model(src, lengths, tgt)
    assert logits.shape == (2, 3, 17)
    enc, keys, mask, hidden, _ = model._encode(src, lengths)
    query = hidden[0]
    _, weights = model.decoder.attention(query, keys, enc, mask)
    assert weights.shape == (2, 2, 4)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2))
    assert torch.all(weights[0, :, -1] == 0)


def test_greedy_decode_attention_alignment():
    torch.manual_seed(8)
    cfg = ModelConfig(src_vocab_size=10, tgt_vocab_size=12,
                      emb_dim=8, hidden_dim=12, num_heads=3, head_dim=6, dropout=0)
    model = Seq2Seq(cfg).eval()
    sentence = torch.tensor([[4, 5, EOS_IDX]])
    ids, weights = model.greedy_decode(sentence, max_len=4)
    assert 1 <= len(ids) <= 4
    assert weights.shape == (len(ids), 3, 3)
    torch.testing.assert_close(weights.sum(-1), torch.ones(len(ids), 3))
