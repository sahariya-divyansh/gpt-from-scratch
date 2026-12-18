import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt import CharTokenizer, Config, GPTLanguageModel, Head  # noqa: E402


@pytest.fixture
def cfg():
    return Config(batch_size=4, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0, vocab_size=20)


def test_tokenizer_round_trip():
    text = "First Citizen:\nBefore we proceed any further, hear me speak."
    tok = CharTokenizer.from_text(text)
    assert tok.decode(tok.encode(text)) == text
    assert tok.vocab_size == len(set(text))


def test_forward_shapes(cfg):
    model = GPTLanguageModel(cfg)
    idx = torch.randint(cfg.vocab_size, (3, 10))
    logits, loss = model(idx)
    assert logits.shape == (3, 10, cfg.vocab_size)
    assert loss is None

    _, loss = model(idx, idx)
    assert loss.dim() == 0


def test_initial_loss_is_near_uniform(cfg):
    # with small init the model should start close to guessing uniformly: -ln(1/vocab)
    torch.manual_seed(0)
    model = GPTLanguageModel(cfg)
    idx = torch.randint(cfg.vocab_size, (8, cfg.block_size))
    _, loss = model(idx, torch.randint(cfg.vocab_size, (8, cfg.block_size)))
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.2


def test_attention_is_causal(cfg):
    # changing a token must not change the predictions at any earlier position
    torch.manual_seed(0)
    model = GPTLanguageModel(cfg).eval()
    idx = torch.randint(cfg.vocab_size, (1, cfg.block_size))
    logits_a, _ = model(idx)

    t = 9
    idx2 = idx.clone()
    idx2[0, t] = (idx2[0, t] + 1) % cfg.vocab_size
    logits_b, _ = model(idx2)

    assert torch.allclose(logits_a[:, :t], logits_b[:, :t], atol=1e-6)
    assert not torch.allclose(logits_a[:, t:], logits_b[:, t:])


def test_head_rows_sum_to_one(cfg):
    # each row of the attention matrix is a probability distribution over the past
    torch.manual_seed(0)
    head = Head(cfg, head_size=8).eval()
    x = torch.randn(2, cfg.block_size, cfg.n_embd)
    k, q = head.key(x), head.query(x)
    wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
    wei = wei.masked_fill(head.tril == 0, float("-inf")).softmax(-1)
    assert torch.allclose(wei.sum(-1), torch.ones(2, cfg.block_size))
    assert torch.all(wei.triu(diagonal=1) == 0)


def test_generate_past_block_size(cfg):
    torch.manual_seed(0)
    model = GPTLanguageModel(cfg).eval()
    out = model.generate(torch.zeros((2, 1), dtype=torch.long), max_new_tokens=cfg.block_size + 5)
    assert out.shape == (2, cfg.block_size + 6)
    assert out.max() < cfg.vocab_size


def test_can_overfit_a_single_batch(cfg):
    # a sanity check from the lecture: if it can't memorise one batch, something is broken
    torch.manual_seed(0)
    model = GPTLanguageModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(cfg.vocab_size, (4, cfg.block_size))
    y = torch.randint(cfg.vocab_size, (4, cfg.block_size))
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
