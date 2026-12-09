"""Train the attention NMT model on English->French Tatoeba pairs."""
from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import sacrebleu
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import EOS_IDX, PAD_IDX, PairDataset, Vocab, collate, load_pairs
from model import ModelConfig, Seq2Seq


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("checkpoints/nmt.pt"))
    p.add_argument("--max-pairs", type=int, default=60_000)
    p.add_argument("--max-len", type=int, default=14)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None, clip=1.0) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for src, lengths, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, lengths, tgt[:, :-1])
            gold = tgt[:, 1:]
            loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            n_tokens = (gold != PAD_IDX).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    return total_loss / total_tokens


def corpus_bleu(model, pairs, src_vocab, tgt_vocab, device) -> float:
    model.eval()
    hyps, refs = [], []
    for src, tgt in pairs:
        ids = torch.tensor([src_vocab.encode(src) + [EOS_IDX]], device=device)
        out, _ = model.greedy_decode(ids)
        hyps.append(" ".join(tgt_vocab.decode([i for i in out if i != EOS_IDX])))
        refs.append(" ".join(tgt))
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize="none").score


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = load_pairs(args.data_dir, args.max_len, args.max_pairs, args.seed)
    n_val = n_test = max(500, len(pairs) // 20)
    test, val, train = pairs[:n_test], pairs[n_test : n_test + n_val], pairs[n_test + n_val :]
    print(f"pairs: train={len(train)} val={len(val)} test={len(test)}")

    src_vocab = Vocab.build([s for s, _ in train], args.min_freq)
    tgt_vocab = Vocab.build([t for _, t in train], args.min_freq)
    print(f"vocab: en={len(src_vocab)} fr={len(tgt_vocab)}")

    def make_loader(items, shuffle):
        return DataLoader(PairDataset(items, src_vocab, tgt_vocab),
                          args.batch_size, shuffle=shuffle, collate_fn=collate)
    train_loader, val_loader = make_loader(train, True), make_loader(val, False)

    cfg = ModelConfig(len(src_vocab), len(tgt_vocab), hidden_dim=args.hidden, num_heads=args.heads)
    model = Seq2Seq(cfg).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_val = math.inf
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer, args.clip)
        val_loss = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        print(f"epoch {epoch:2d} | train {train_loss:.3f} | val {val_loss:.3f} "
              f"(ppl {math.exp(val_loss):.1f}) | {time.time() - start:.0f}s")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"config": cfg.to_dict(), "state_dict": model.state_dict(),
                 "src_itos": src_vocab.itos, "tgt_itos": tgt_vocab.itos,
                 "max_len": args.max_len},
                args.out,
            )

    model.load_state_dict(torch.load(args.out, map_location=device, weights_only=True)["state_dict"])
    print(f"test BLEU (greedy): {corpus_bleu(model, test, src_vocab, tgt_vocab, device):.2f}")


if __name__ == "__main__":
    main()
