# Byte Diffusion

A small, readable PyTorch implementation of a diffusion model for raw bytes, in one [181-line file](byte_diffusion.py).

**The idea:** learn to fill in missing parts of a byte string. Hide some bytes during training. At generation time, start with holes and fill them in, one at a time or in parallel. Any visible byte, on either side of a hole, can help predict it.

## The smallest example

Imagine our training data consists entirely of `AA` and `BB`, equally often. There are three things the model should learn:

| Visible input | What should happen |
| --- | --- |
| `A?` | Fill with `A`. |
| `?B` | Fill with `B`. |
| `??` | Choose either `AA` or `BB`, with equal probability. |

The last row explains why an iterative generator is useful. With both bytes hidden, each individual byte is equally likely to be A or B. Sampling both independently would produce `AB` or `BA` half the time. As soon as one byte is revealed, the other becomes predictable.

![With an ideal denoiser, sequential sampling produces AA or BB; independent parallel samples also produce AB and BA.](figures/reveal-dependency.png)

Try it with the actual model. Install with `python -m pip install -e .` and run the following Python code:

```python
import torch
from byte_diffusion import ByteDiffusion, Config, MASK, corrupt, diffusion_loss, sample

torch.set_num_threads(2)
torch.manual_seed(42)
clean = torch.tensor([list(b"AA"), list(b"BB")] * 16)
model = ByteDiffusion(Config(context=2, patch_size=2, byte_dim=8,
                             width=16, layers=1, heads=2))
opt = torch.optim.AdamW(model.parameters(), lr=0.01)

for _ in range(200):
    noisy = corrupt(clean)
    loss = diffusion_loss(model, clean, noisy)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

model.eval()
initial = torch.tensor([[65, MASK], [MASK, 66]])
print([bytes(row.tolist()) for row in sample(model, initial, temperature=0.5)])
# [b'AA', b'BB']
```

Here `A` is the integer 65, `B` is 66, and `MASK` is 256. The model accepts any of the 256 byte values plus that extra input symbol. Its outputs are 256-way categorical predictions, one for each position.

## 1. Train a denoiser

Take a sequence of $T$ bytes, choose a number $k$ uniformly from 1 through $T$, then select $k$ distinct positions uniformly and replace them with `MASK`. Keep the original bytes as the training targets.

![Four bytes, a randomly chosen pair of masks, a categorical loss, and successive random-order reveals.](figures/training-and-sampling.png)

The denoiser is a function `[batch, bytes] -> [batch, bytes, 256]`. The 256 logits at a position determine the probability of every possible byte there. Compute cross-entropy only at missing positions:

```math
\mathcal L(x)=\mathbb E_{k,M}\left[-\frac{1}{k}\sum_{i\in M}\log p_\theta(x_i\mid z_M)\right].
```

Here $x$ is the original string, $M$ is the chosen set of hidden positions, and $z_M$ is the input with those positions masked. Each example receives equal weight. This is implemented in [`corrupt()` and `diffusion_loss()`](byte_diffusion.py).

**Why uniform mask counts?** In absorbing-mask diffusion, bytes are independently hidden with probability $t$. Integrating the continuous-time loss over $t$ gives exactly the objective above, with a uniform nonempty mask count. A time-independent denoiser is valid because, once the actual mask pattern is given, the time variable contributes no further information about the clean bytes. The [theory guide](docs/byte-diffusion-theory.pdf) derives the identity.

## 2. Generate in any order

Start with a byte string containing as many masks as you want to fill. Choose a random permutation of the missing positions. At each step evaluate the denoiser, sample one byte, write it back, and repeat. Previously supplied or revealed bytes stay visible.

Here is the single-string version of the default sampler, with temperature 1:

```python
# z is a one-dimensional tensor of byte IDs and MASKs
with torch.no_grad():
    for i in torch.randperm(len(z)):
        if z[i] == MASK:
            p = model(z[None])[0, i].softmax(-1)
            z[i] = torch.multinomial(p, 1)[0]
```

The actual [`sample()`](byte_diffusion.py) handles batches, temperature and optional parallel reveal rounds. A random reveal order defines a normalized sequence distribution by the chain rule. The training objective in Section 1 is its expected negative log-likelihood per byte, averaged over orders.

Try the difference with the two-byte model above:

```python
initial = torch.full((12, 2), MASK)
for rounds in (None, 1):  # one byte per pass, then both bytes in one pass
    output = sample(model, initial, steps=rounds)
    valid = sum(bytes(row.tolist()) in (b"AA", b"BB") for row in output)
    print(f"{valid}/12 valid pairs")
# 12/12 valid pairs
# 7/12 valid pairs
```

This is a small stochastic example. Sequential draws can use previously revealed values; simultaneous draws approximate the joint conditional distribution by multiplying the marginal predictions. More rounds allow more dependencies to be resolved.

This trade-off motivates alternative decoders. [LLaDA](https://arxiv.org/abs/2502.09992) trains a large masked language model from scratch. [TiDAR](https://arxiv.org/abs/2511.08923) and [ZAYA1.5-8B-Diffusion](https://www.zyphra.com/our-work/zaya1.5-8b-diffusion) use masked diffusion for parallel drafting and a causal generation path for verification. [DiffusionGemma](https://arxiv.org/abs/2608.00146) fine-tunes an autoregressive model to refine blocks of discrete tokens through uniform diffusion, with continuous self-conditioning and entropy-based scheduling.

## 3. Make the denoiser multiscale

So far the objective and sampling algorithm have required only a categorical predictor. The simplest implementation could be a bidirectional transformer over every byte. Byte sequences get long, so the included predictor does most of its global computation on a shorter sequence of patch vectors.

[![The entire training, hierarchical denoising, and generation algorithm.](figures/algorithm-teaser.png)](figures/algorithm-teaser.pdf)

Take eight corrupted bytes and divide them into two patches of four. Suppose the first patch gives a clue to missing bytes in the second patch, as in `FOX=???;`. The network must let information travel between the two patches and then issue predictions at the individual missing positions.

```text
                 FOX= | ???;              8 byte IDs
                     ↓
                 h0 h1 h2 h3 | h4 h5 h6 h7     [8, 32]
                    ↘ ↙  ↘ ↙    ↘ ↙  ↘ ↙
                     a0    a1  | a2    a3       [4, 32]
                       ↘  ↙      ↘  ↙
                         r0  ↔  r1              [2, 128]
                       ↙  ↘      ↙  ↘
                     u0    u1  | u2    u3       [4, 32]
                    ↙ ↘  ↙ ↘    ↙ ↘  ↙ ↘
                 v0 v1 v2 v3 | v4 v5 v6 v7     [8, 32]
                     ↓
               one 256-way prediction per byte [8, 256]
```

Tensor shapes for one example, using the default feature widths (32 local, 128 global):

| Step | Shape | What it does |
| --- | --- | --- |
| Embed + local attention | `8 × 32` | Embed the byte IDs and positions. Process each adjacent pair with a small attention block. Save these features as `h`. |
| Merge adjacent pairs | `4 × 32` | Concatenate two 32-vectors, apply a learned `64 → 32` linear layer and GELU. Save as `a`. |
| Pack patches | `2 × 128` | Concatenate the two pair vectors in each patch, apply `64 → 128`, and add patch positions. |
| Mix patches | `2 × 128` | Exchange information between patch vectors using attention or a bidirectional GRU. |
| Unpack | `4 × 32` | Normalize each patch vector, expand to two 32-vectors, and add the saved `a` features. |
| Expand | `8 × 32` | Apply `32 → 64`, GELU, split into two vectors, add the saved `h` features. |
| Decode + output | `8 × 256` | Local pair attention, layer normalization and a linear projection to byte logits. |

The skip connections are just additions. For example, the decoder's first reconstructed pair vector is `u0 = a0 + delta0`, where `delta0` comes from unpacking the mixed patch. The saved features come exclusively from the corrupted input, including the MASK embeddings.

For patch size $P=2^L$, the same pairwise operation repeats across $L$ scales. The expensive mixer sees only $\lceil T/P\rceil$ vectors, reducing its attention cost by about $P^2$ relative to full byte attention. All local and global weights are learned together by the single masked loss.

`Config(mixer="recurrent")` swaps the global attention stack for a bidirectional GRU. `Config(aggregation="flat")` directly packs a patch without the intermediate dyadic levels. `patch_size=1` is the single-scale case. See the [implementation blueprint](figures/architecture-blueprint.pdf) for the exact operators and the [latent mixer example](figures/latent-mixer.png) for the two choices.

## Train on a byte file

The [training driver](run.py) takes any raw byte file, reserves its last 10% for validation, and samples contiguous fixed-length windows. For a small demonstration on the bundled [workshop corpus](data/workshop.txt):

```sh
python run.py train --device cpu --context 64 --patch-size 4 --width 64 \
    --layers 2 --steps 1200 --lr 0.001 --out runs/workshop.pt
python run.py sample runs/workshop.pt --device cpu --prefix 'the fox weave' \
    --suffix ' a red reed.' --new-bytes 1 --temperature 0.5
# the fox weaves a red reed.
```

In a reproduced CPU run (PyTorch 2.13, seed 42), the 155,904-parameter dyadic model reduced the validation masked loss from 8.343 to 2.701 bits per byte on this tiny repetitive corpus. These loss-estimator values serve as a learning-loop check on the tiny corpus.

Use `--data path/to/file` for another corpus. Prefix and suffix lengths are UTF-8 byte counts. `--new-bytes` selects the size of the missing region, bounded by the model's context. `--steps 32` chooses parallel reveal rounds. `--out` saves the generated bytes exactly.

## What to explore next

The uniform byte interface makes arbitrary mixtures of observed and missing information possible. A few small experiments have already shown useful effects:

- Conditioning an image on a caption, or the reverse, works better when each segment gets its own mask count.
- Fixed patch boundaries can make copying across offsets difficult.
- Guided conditional predictions can be distilled into the weights. Retention examples are needed to protect previously learned behaviors during adaptation.
- A continuous distribution over the 256 byte values could carry uncertainty between denoising passes. [Simplex Diffusion Models](https://arxiv.org/abs/2609.35553) provide a principled way to train and sample such states. [DiffusionGemma](https://arxiv.org/abs/2608.00146) suggests an intermediate experiment using expected byte embeddings as self-conditioning while preserving discrete noisy states.
- A prospective application is pairing nucleotide sequences with quantized geometry. The same model could inpaint either segment. Structure prediction quality remains to be established.

Detailed results and caveats are in [small experiments](docs/experiments.md) and the [Diffuse Dream byte lab](https://thenthfool.github.io/diffuse-dream/bytes.html).

## Read the implementation

- [byte_diffusion.py](byte_diffusion.py) &ndash; corruption, loss, sampler and neural network.
- [run.py](run.py) &ndash; train on a byte file and sample a checkpoint.
- [Tests](tests/test_byte_diffusion.py) &ndash; `python -m unittest discover -s tests -v`.
- [Byte Diffusion from First Principles (PDF)](docs/byte-diffusion-theory.pdf) &ndash; illustrated derivation, actual tensor operations, experiments, and extensions. [LaTeX source](docs/byte-diffusion-theory.tex).
- [Implementation blueprint](figures/architecture-blueprint.pdf) and [worked examples](figures/worked-examples.pdf) &ndash; precise diagrams for reimplementation.
- [Annotated bibliography](docs/references.md) &ndash; masked diffusion, multiscale byte models, molecular modeling and continual learning.

The central mathematical references are [Autoregressive Diffusion Models](https://arxiv.org/abs/2110.02037), [RADD](https://arxiv.org/abs/2406.03736) and [MDLM](https://arxiv.org/abs/2406.07524). The patch architecture draws on [MEGABYTE](https://arxiv.org/abs/2305.07185) and [Byte Latent Transformer](https://arxiv.org/abs/2412.09871). [Fast BLT](https://arxiv.org/abs/2605.08044) and [The Efficiency Gap in Byte Modeling](https://arxiv.org/abs/2605.12928) investigate the intersection of byte models and discrete diffusion at larger scale.

The reference combines established ideas. The uniform-mask-count loss and sequential reveal sampler correspond to Algorithms 1 and 2 of RADD, normalized per byte. Lee et al. have trained masked diffusion directly on raw bytes using full-resolution attention. [Yeoubi](https://github.com/Fury7425/Yeoubi) is close experimental code with a four-byte encoder, bidirectional recurrent-depth stack and byte decoder. [Autoregressive U-Nets](https://arxiv.org/abs/2506.14761) develops a multiscale byte hierarchy under a causal objective. Our particular combination uses fixed dyadic merges and matching additive skips with a time-independent denoiser and supplies a small teaching implementation.

For a continuous-valued extension that retains uncertainty at each byte, see [Soft-Masked Diffusion Language Models](https://arxiv.org/abs/2510.17206) and [Simplex Diffusion Models](https://arxiv.org/abs/2609.35553). The coding and mathematical distinction between continuous time and continuous state is discussed in the [research notes](docs/experiments.md#continuous-valued-byte-beliefs).
