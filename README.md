# GPT from scratch

A character-level GPT (a decoder-only Transformer) written in PyTorch starting from an empty file,
following Andrej Karpathy's lecture
[**Let's build GPT: from scratch, in code, spelled out**](https://www.youtube.com/watch?v=kCc8FmEb1nY).
It reads the complete works of Shakespeare one character at a time and learns to write more of it.

This is what my 1.8M-parameter model writes after 35 minutes of training on 4 CPU cores
(an unedited excerpt from [`samples/cpu_t0.8.txt`](samples/cpu_t0.8.txt)):

```
GLOUCESTER:
My can sun make the study Warwick suffer'd;
For one will plant the day gentle day,
And thou that brights I before I can fire,
And so any some life that knew chequest.
Therefore thou shalt to be son, thy slaughter's knave,
And first of a sightly corious grave;

DUKE OF AUMERLE:
My lord, away to me in my soul!
```

It doesn't mean anything, but it has learned spelling, line lengths, character names in capitals
followed by a colon, verse-like rhythm and archaic words ("thou", "shalt", "suffer'd"), all from raw
characters and nothing else.

## Contents

| file | what it is |
|---|---|
| [`notebooks/gpt_dev.ipynb`](notebooks/gpt_dev.ipynb) | the development notebook: data, tokenizer, batching, the bigram model, the "mathematical trick" behind self-attention (three versions), self-attention, scaled attention, LayerNorm. Executed, outputs included. |
| [`bigram.py`](bigram.py) | the bigram language model, the starting point of the lecture |
| [`gpt.py`](gpt.py) | the full model and training loop, with presets and command-line flags |
| [`sample.py`](sample.py) | generate text from a trained checkpoint, with a prompt and a temperature |
| [`ablation.py`](ablation.py) | retrains every intermediate model from the lecture and measures what each idea is worth |
| [`plot.py`](plot.py) | draws the figures below from `results/` |
| [`tests/`](tests/test_model.py) | sanity checks on the model (causality, loss at init, shapes, can it overfit...) |
| `results/`, `samples/`, `logs/` | the outputs of my own runs, committed so the numbers here can be checked |

## Results

### Training the `cpu` preset

![training and validation loss](assets/loss_curve.png)

| | lecture (`--preset lecture`) | mine (`--preset cpu`) |
|---|---:|---:|
| parameters | 10.79M | 1.83M |
| layers × embedding size × heads | 6 × 384 × 6 | 4 × 192 × 6 |
| context length | 256 | 128 |
| hardware | GPU (A100) | 4 CPU cores, ~35 min |
| final validation loss | ~1.48 | **1.52** (best 1.50 at step 4750) |

I don't have a GPU, so I scaled the model down until it trained on a CPU in about half an hour. It ends
up 0.04 nats behind the lecture's model, which has 6× more parameters. The lecture preset is in
`gpt.py` exactly as in the video (`python gpt.py --preset lecture`). I haven't run it myself, so the
1.48 is the lecture's number, not mine.

From about step 3750 on, the validation loss stays flat around 1.50–1.52 while the training loss keeps
falling. That gap is the model starting to memorise the training text. More dropout, or more data,
would be the next thing to try.

Full log: [`logs/train_cpu.log`](logs/train_cpu.log). Loss history: [`results/train_cpu.json`](results/train_cpu.json).

### From noise to Shakespeare

The same 65-character vocabulary at three stages (all real outputs, from the notebook and `samples/`):

**Untrained bigram model** (loss 4.88; guessing uniformly over 65 characters would give −ln(1/65) = 4.17):
```
SKIcLT;AcELMoTbvZv C?nq-QE33:CJqkOKH-q;:la!oiywkHjgChzbQ?u!3bLIgwevmyFJGUGp
```

**Trained bigram model** (loss ≈ 2.4: each character only looks at the one before it):
```
RIfans picspeserer hee tha,
TOFonk? me ain ckntoty ded. bo'llll st ta d:
ELIS me hurf lal y, ma dus pe athouo
```

**GPT, `cpu` preset** (loss 1.52, prompted with `ROMEO:`, temperature 0.8):
```
ROMEO:
I have a happy children sorrow woe!

MERCUTIO:
Companion, I'll royal respect. She say.
```

### What each piece of the Transformer is worth

The lecture builds the model one idea at a time and watches the validation loss after each step.
[`ablation.py`](ablation.py) re-runs every one of those intermediate models with the same small
settings (embedding size 32, context 8, batch 32, 5000 steps) so the comparison is fair:

![validation loss per stage](assets/ablation.png)

| stage | parameters | val loss (mine) | val loss (lecture) |
|---|---:|---:|---:|
| bigram lookup table | 4,225 | 2.49 | ~2.49 |
| + token and position embeddings, one self-attention head | 7,553 | 2.41 | ~2.40 |
| multi-head attention (4 heads × 8 dims instead of 1 × 32) | 7,553 | 2.28 | ~2.28 |
| + feed-forward layer | 8,609 | 2.25 | ~2.24 |
| 3 blocks + residual connections + projections | 41,921 | 2.07 | ~2.08 |
| + LayerNorm (pre-norm) | 42,369 | 2.06 | ~2.06 |

My numbers land within 0.01 of the lecture's at every stage. Some things I found interesting:

- **Multi-head attention is free.** Four heads of size 8 have exactly the same number of parameters as
  one head of size 32, yet the loss drops from 2.41 to 2.28. Several narrow, independent
  communication channels beat one wide one.
- **Depth is the biggest single step** (2.25 → 2.07). Like the lecture, I added the blocks, the
  residual connections and the projections together, so this doesn't separate their effects. The
  lecture's explanation is that without the residual path, gradients struggle to get back through a
  deep stack.
- **LayerNorm barely matters at 3 layers** (2.07 → 2.06). It matters for training *deep* networks,
  and this one isn't deep yet. The lecture shows the same.

Raw numbers and loss curves for every stage: [`results/ablation.json`](results/ablation.json).

## How it works

```mermaid
flowchart TB
    A["text: 'First Citizen:'"] --> B["character ids<br/>(65-symbol vocabulary)"]
    B --> C["token embedding + position embedding"]
    C --> D
    subgraph D ["Transformer block × n_layer"]
        direction TB
        D1["LayerNorm"] --> D2["masked multi-head self-attention<br/>(tokens talk to earlier tokens)"]
        D2 --> D3(("+ residual"))
        D3 --> D4["LayerNorm"] --> D5["feed-forward MLP<br/>(each token thinks on its own)"]
        D5 --> D6(("+ residual"))
    end
    D --> E["final LayerNorm"] --> F["linear layer: logits over 65 characters"]
    F --> G["softmax → sample the next character"]
```

**Tokens.** Every distinct character in the text is a token: 65 in total (letters, digits, punctuation,
space and newline). Encoding is a lookup table, decoding is the reverse.

**Training data.** Random chunks of `block_size + 1` characters. A chunk of 9 characters holds 8 training
examples at once: predict character 2 from 1, character 3 from 1–2, and so on. So the model learns to
predict from any context length up to `block_size`.

**Self-attention.** Each token produces a query ("what am I looking for?"), a key ("what do I contain?")
and a value ("what I'll pass on"). The attention weights are

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

where $M$ is $-\infty$ above the diagonal so a token can never look at the future. The notebook builds
up to this in three steps: averaging the past with a loop, then with a lower-triangular matrix
multiply, then with a masked softmax. The last one is self-attention with the weights fixed at zero.
Self-attention just makes those weights depend on the data.

**Why divide by √d_k.** Without it the dot products grow with the head size. In the notebook the
unscaled scores have variance 17.5, and the scaled ones 1.09. With large scores the softmax turns
almost one-hot at initialisation, and each token listens to only one other token.

**The block.** Attention is the *communication* step, the feed-forward MLP is the *computation* step,
and each sits on a residual connection (`x = x + sublayer(layernorm(x))`). I used pre-norm, as in the
lecture and in GPT-2, rather than the original paper's post-norm.

**Generation.** Feed the context, take the logits for the last position, divide by a temperature,
softmax, sample a character, append it, repeat. Only the last `block_size` characters are fed back in,
because the position embedding only goes that far.

## Run it

```bash
git clone https://github.com/sahariya-divyansh/gpt-from-scratch.git
cd gpt-from-scratch
pip install -r requirements.txt      # torch; matplotlib/jupyter/pytest are optional

python bigram.py                      # the lecture's first model, ~10 seconds
python gpt.py                         # cpu preset: 1.8M params, ~35 min on 4 cores
python gpt.py --preset lecture        # the full 10.8M model from the video (use a GPU)
python gpt.py --preset tiny           # seconds; just checks everything runs

python sample.py --prompt "ROMEO:" --chars 1000 --temperature 0.8
python ablation.py                    # all six lecture stages, ~3 minutes
python plot.py                        # redraw the figures
pytest                                # 7 tests
```

Any setting can be overridden from the command line, e.g.
`python gpt.py --preset cpu --n_layer 2 --max_iters 2000 --dropout 0.0`. The device is picked
automatically (CUDA, then Apple's MPS, then CPU), or set it with `--device`.

Training writes `out/ckpt.pt` (weights, config and vocabulary) and `out/history.json` (loss curve).
Checkpoints are not committed because they're large. Run `python gpt.py` to make your own.

| preset | params | batch | context | n_embd | heads | layers | dropout | lr | steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lecture` | 10.79M | 64 | 256 | 384 | 6 | 6 | 0.2 | 3e-4 | 5000 |
| `cpu` | 1.83M | 32 | 128 | 192 | 6 | 4 | 0.1 | 1e-3 | 5000 |
| `tiny` | 0.11M | 16 | 32 | 64 | 4 | 2 | 0.0 | 1e-3 | 200 |

## Tests

[`tests/test_model.py`](tests/test_model.py) checks the things that are easy to get silently wrong:

- encode → decode gives back the original text
- output shapes, and that the loss at initialisation is close to −ln(1/65) ≈ 4.17
- **causality**: changing a future character never changes the predictions for earlier positions
- each attention row is a probability distribution (sums to 1)
- generation keeps working past `block_size` characters
- the model can overfit a single batch (if it can't, something is broken)

## What I changed from the lecture

The model itself is the lecture's. Around it I added:

- presets and command-line flags, so the same file trains on a GPU or a CPU
- checkpoints, a separate `sample.py`, a prompt, and a temperature for sampling
- `ablation.py`, to measure every step of the lecture rather than just watch it
- the tests, the plots, and committed logs of my own runs

## Where to go next

- **Tokens.** Characters make the sequence long and the model's job hard. GPT-2 uses byte-pair
  encoding with a 50k vocabulary (Karpathy's follow-up lecture builds a BPE tokenizer).
- **Speed.** `torch.nn.functional.scaled_dot_product_attention` fuses the attention steps, and one
  batched matrix multiply for all heads is much faster than a Python loop over heads.
- **Scale.** [nanoGPT](https://github.com/karpathy/nanoGPT) is this same model grown up enough to
  reproduce GPT-2 (124M).

## Credits

- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out*
  ([video](https://www.youtube.com/watch?v=kCc8FmEb1nY), [code](https://github.com/karpathy/ng-video-lecture)).
  The structure, the variable names and the presets follow the lecture.
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017).
- Tiny Shakespeare, from Karpathy's [char-rnn](https://github.com/karpathy/char-rnn).

## License

MIT
