"""
sample.py - generate text from a trained checkpoint.

Usage:
    python sample.py                                  # 500 characters from out/ckpt.pt
    python sample.py --prompt "ROMEO:" --chars 1000
    python sample.py --temperature 0.8 --out samples/more.txt --chars 10000
"""

import argparse

import torch

from gpt import load_checkpoint, pick_device


def main():
    p = argparse.ArgumentParser(description="Sample from a trained character-level GPT.")
    p.add_argument("--ckpt", default="out/ckpt.pt")
    p.add_argument("--prompt", default="\n", help="text to start from (every character must be in the vocabulary)")
    p.add_argument("--chars", type=int, default=500, help="number of characters to generate")
    p.add_argument("--temperature", type=float, default=1.0, help="<1.0 is more conservative, >1.0 more random")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None, help="also write the result to this file")
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = pick_device(args.device)
    model, tok, _ = load_checkpoint(args.ckpt, device)

    unknown = sorted(set(args.prompt) - set(tok.chars))
    if unknown:
        raise SystemExit(f"prompt contains characters the model has never seen: {unknown}")

    context = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    out = tok.decode(model.generate(context, args.chars, temperature=args.temperature)[0].tolist())
    print(out)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out)


if __name__ == "__main__":
    main()
