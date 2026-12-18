"""
gpt.py - a decoder-only Transformer trained character by character on Tiny Shakespeare.

This is the model built step by step in Andrej Karpathy's lecture
"Let's build GPT: from scratch, in code, spelled out". Everything below the
imports is written out by hand: tokenizer, batching, self-attention,
multi-head attention, feed-forward, residual blocks, layer norm and sampling.

Usage:
    python gpt.py                       # small model, trains on a CPU
    python gpt.py --preset lecture      # the full 10.8M parameter model (use a GPU)
    python gpt.py --preset cpu --max_iters 2000 --n_layer 2
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# configuration

@dataclass
class Config:
    # data / batching
    batch_size: int = 32        # independent sequences processed in parallel
    block_size: int = 128       # maximum context length for predictions
    # optimisation
    max_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 200
    learning_rate: float = 1e-3
    # model size
    n_embd: int = 192
    n_head: int = 6
    n_layer: int = 4
    dropout: float = 0.1
    # vocabulary size is filled in from the data
    vocab_size: int = 65


PRESETS = {
    # The configuration from the end of the lecture. ~10.8M parameters,
    # reaches a validation loss of about 1.48. Meant for a GPU.
    "lecture": dict(batch_size=64, block_size=256, max_iters=5000, eval_interval=500,
                    learning_rate=3e-4, n_embd=384, n_head=6, n_layer=6, dropout=0.2),
    # Scaled down so it trains on a 4-core CPU in about 35 minutes (val loss ~1.50).
    "cpu": dict(batch_size=32, block_size=128, max_iters=5000, eval_interval=250, eval_iters=100,
                learning_rate=1e-3, n_embd=192, n_head=6, n_layer=4, dropout=0.1),
    # Runs in seconds. Useful to check that everything is wired up.
    "tiny": dict(batch_size=16, block_size=32, max_iters=200, eval_interval=50, eval_iters=20,
                 learning_rate=1e-3, n_embd=64, n_head=4, n_layer=2, dropout=0.0),
}


# ---------------------------------------------------------------------------
# tokenizer: every unique character in the text is one token

class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


# ---------------------------------------------------------------------------
# model

class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, cfg, head_size):
        super().__init__()
        self.key = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.query = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.value = nn.Linear(cfg.n_embd, head_size, bias=False)
        # lower-triangular mask; a buffer, not a parameter
        self.register_buffer("tril", torch.tril(torch.ones(cfg.block_size, cfg.block_size)))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, hs)  what each token contains
        q = self.query(x)  # (B, T, hs)  what each token is looking for
        # attention scores ("affinities"). Scaling by 1/sqrt(head_size) keeps the
        # variance near 1 so softmax doesn't saturate into one-hot vectors at init.
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5           # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # no peeking at the future
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)  # (B, T, hs)  what each token communicates if attended to
        return wei @ v     # (B, T, hs)


class MultiHeadAttention(nn.Module):
    """Several heads of self-attention running in parallel, concatenated."""

    def __init__(self, cfg):
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.heads = nn.ModuleList([Head(cfg, head_size) for _ in range(cfg.n_head)])
        self.proj = nn.Linear(head_size * cfg.n_head, cfg.n_embd)  # back into the residual stream
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Per-token MLP: after tokens have communicated, each one thinks on its own."""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),  # inner layer is 4x wider, as in the paper
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) followed by computation (MLP)."""

    def __init__(self, cfg):
        super().__init__()
        self.sa = MultiHeadAttention(cfg)
        self.ffwd = FeedForward(cfg)
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)

    def forward(self, x):
        # pre-norm residual connections: x is a "residual stream" that each
        # sub-layer reads from and adds back into
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                                   # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = tok_emb + pos_emb                                                        # (B, T, C)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                                     # (B, T, vocab)

        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        # idx is (B, T): the context so far
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]  # positions only go up to block_size
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # only the last time step matters
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# helpers

def pick_device(requested=None):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    cfg = Config(**ckpt["config"])
    model = GPTLanguageModel(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, CharTokenizer(ckpt["chars"]), ckpt


# ---------------------------------------------------------------------------
# training

def train(cfg, data_path, out_dir, device, seed=1337):
    torch.manual_seed(seed)

    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    tok = CharTokenizer.from_text(text)
    cfg.vocab_size = tok.vocab_size

    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))  # first 90% for training, the rest for validation
    train_data, val_data = data[:n], data[n:]

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - cfg.block_size, (cfg.batch_size,))
        x = torch.stack([d[i:i + cfg.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + cfg.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    model = GPTLanguageModel(cfg).to(device)

    @torch.no_grad()
    def estimate_loss():
        # average over many batches so the reported number isn't noisy
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(cfg.eval_iters)
            for k in range(cfg.eval_iters):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    print(f"device: {device}")
    print(f"vocab size: {tok.vocab_size}, train tokens: {len(train_data):,}, val tokens: {len(val_data):,}")
    print(f"model: {model.num_params() / 1e6:.2f}M parameters")
    print(json.dumps(asdict(cfg)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    history = []
    t0 = time.time()

    for it in range(cfg.max_iters + 1):
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            losses = estimate_loss()
            elapsed = time.time() - t0
            history.append({"iter": it, "train": losses["train"], "val": losses["val"], "time_s": round(elapsed, 1)})
            print(f"step {it:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}  ({elapsed:.0f}s)")
        if it == cfg.max_iters:
            break

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    os.makedirs(out_dir, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "chars": tok.chars,
                "history": history}, os.path.join(out_dir, "ckpt.pt"))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump({"config": asdict(cfg), "params": model.num_params(), "device": device,
                   "history": history}, f, indent=2)
    print(f"saved checkpoint to {out_dir}/ckpt.pt")
    return model, tok


def main():
    p = argparse.ArgumentParser(description="Train a character-level GPT on Tiny Shakespeare.")
    p.add_argument("--preset", choices=PRESETS, default="cpu")
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--out_dir", default="out")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--sample_chars", type=int, default=500, help="characters to generate after training")
    for field, default in asdict(Config()).items():
        if field != "vocab_size":
            p.add_argument(f"--{field}", type=type(default), default=None)
    args = p.parse_args()

    settings = dict(PRESETS[args.preset])
    settings.update({k: v for k, v in vars(args).items() if k in Config.__dataclass_fields__ and v is not None})
    cfg = Config(**settings)
    device = pick_device(args.device)

    model, tok = train(cfg, args.data, args.out_dir, device, args.seed)

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)  # token 0 is '\n'
    print("-" * 60)
    print(tok.decode(model.generate(context, max_new_tokens=args.sample_chars)[0].tolist()))


if __name__ == "__main__":
    main()
