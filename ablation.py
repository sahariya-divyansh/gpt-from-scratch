"""
ablation.py - retrain every intermediate model from the lecture and record its validation loss.

The lecture adds one idea at a time to the bigram model and watches the validation
loss drop. This script rebuilds each of those stages with the same small settings
(n_embd=32, block_size=8, batch_size=32, 5000 steps) so the effect of every piece
can be measured on your own machine instead of taken on faith.

Usage:
    python ablation.py                 # all stages, writes results/ablation.json
    python ablation.py --max_iters 1000
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
from torch.nn import functional as F

from gpt import CharTokenizer, Config, FeedForward, Head, MultiHeadAttention


class ConcatHeads(nn.Module):
    """Multi-head attention as first introduced: heads concatenated, no output projection yet."""

    def __init__(self, cfg):
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.heads = nn.ModuleList([Head(cfg, head_size) for _ in range(cfg.n_head)])

    def forward(self, x):
        return torch.cat([h(x) for h in self.heads], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, cfg, layernorm):
        super().__init__()
        self.sa = MultiHeadAttention(cfg)
        self.ffwd = FeedForward(cfg)
        self.ln1 = nn.LayerNorm(cfg.n_embd) if layernorm else nn.Identity()
        self.ln2 = nn.LayerNorm(cfg.n_embd) if layernorm else nn.Identity()

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class StageModel(nn.Module):
    def __init__(self, stage, cfg):
        super().__init__()
        self.stage = stage
        self.block_size = cfg.block_size
        if stage == "bigram":
            self.table = nn.Embedding(cfg.vocab_size, cfg.vocab_size)
            return

        self.tok = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos = nn.Embedding(cfg.block_size, cfg.n_embd)
        if stage == "single_head":
            body = Head(cfg, cfg.n_embd)
        elif stage == "multi_head":
            body = ConcatHeads(cfg)
        elif stage == "feed_forward":
            body = nn.Sequential(ConcatHeads(cfg), nn.Linear(cfg.n_embd, cfg.n_embd), nn.ReLU())
        elif stage == "residual_blocks":
            body = nn.Sequential(*[ResidualBlock(cfg, layernorm=False) for _ in range(cfg.n_layer)])
        elif stage == "layernorm":
            body = nn.Sequential(*[ResidualBlock(cfg, layernorm=True) for _ in range(cfg.n_layer)],
                                 nn.LayerNorm(cfg.n_embd))
        else:
            raise ValueError(stage)
        self.body = body
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)

    def forward(self, idx, targets):
        if self.stage == "bigram":
            logits = self.table(idx)
        else:
            T = idx.shape[1]
            x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
            logits = self.lm_head(self.body(x))
        B, T, C = logits.shape
        return F.cross_entropy(logits.view(B * T, C), targets.view(B * T))


# name, description, learning rate. Attention doesn't tolerate the bigram's high learning rate.
STAGES = [
    ("bigram", "bigram lookup table", 1e-2),
    ("single_head", "+ embeddings, positions, one self-attention head", 1e-3),
    ("multi_head", "multi-head attention (4 heads x 8 dims)", 1e-3),
    ("feed_forward", "+ feed-forward layer", 1e-3),
    ("residual_blocks", "3 blocks + residual connections + projections", 1e-3),
    ("layernorm", "+ LayerNorm (pre-norm)", 1e-3),
]


def run_stage(stage, lr, train_data, val_data, vocab_size, args, device):
    torch.manual_seed(1337)
    cfg = Config(block_size=8, n_embd=32, n_head=4, n_layer=3, dropout=0.0, vocab_size=vocab_size)
    model = StageModel(stage, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    def get_batch(d):
        ix = torch.randint(len(d) - cfg.block_size, (args.batch_size,))
        x = torch.stack([d[i:i + cfg.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + cfg.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate(d):
        model.eval()
        loss = sum(model(*get_batch(d)).item() for _ in range(args.eval_iters)) / args.eval_iters
        model.train()
        return loss

    curve = []
    for it in range(args.max_iters + 1):
        if it % args.eval_interval == 0:
            curve.append({"iter": it, "train": estimate(train_data), "val": estimate(val_data)})
        if it == args.max_iters:
            break
        loss = model(*get_batch(train_data))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    params = sum(p.numel() for p in model.parameters())
    return curve, params


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--out", default="results/ablation.json")
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--eval_iters", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    text = open(args.data, encoding="utf-8").read()
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    results = []
    for stage, desc, lr in STAGES:
        t0 = time.time()
        curve, params = run_stage(stage, lr, train_data, val_data, tok.vocab_size, args, args.device)
        final = curve[-1]
        results.append({"stage": stage, "description": desc, "learning_rate": lr, "params": params,
                        "train_loss": round(final["train"], 4), "val_loss": round(final["val"], 4),
                        "seconds": round(time.time() - t0, 1), "curve": curve})
        print(f"{desc:<50} params {params:>7,}  train {final['train']:.4f}  val {final['val']:.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"settings": vars(args), "results": results}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
