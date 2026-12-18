# Byte Diffusion

A reference implementation of masked diffusion over raw bytes.

The model is a function from a partially observed byte string to a probability distribution at each position. Train it by hiding bytes and predicting them. Generate by revealing unknown bytes in an order of your choosing. The only vocabulary is the 256 byte values and an absorbing mask symbol.

Everything essential is in [byte_diffusion.py](byte_diffusion.py). The diffusion algorithm accepts any denoiser with the same input and output shapes. The included model learns a hierarchy of byte patches and can use attention or recurrence at the latent level.

## The library

```sh
python -m pip install -e .
```

```python
import torch
from byte_diffusion import ByteDiffusion, MASK, corrupt, diffusion_loss, sample

model = ByteDiffusion()
optimizer = torch.optim.AdamW(model.parameters())
clean = torch.tensor([list(b"the fox weaves a reed.")])

noisy = corrupt(clean)
loss = diffusion_loss(model, clean, noisy)
loss.backward()
optimizer.step()

initial = torch.tensor([list(b"the fox ") + [MASK] * 12 + list(b" reed.")])
completed = sample(model.eval(), initial)
print(bytes(completed[0].tolist()))
```

The training example performs a single optimizer step. A trained checkpoint is needed for meaningful generation. See the end-to-end example below.

## 1. Hide a uniformly chosen number of bytes

Let $x \in \{0,\ldots,255\}^T$ be a clean sequence of $T$ bytes. Let $M$ be a set of missing positions and $z_M$ the sequence obtained by replacing those positions with the extra symbol `MASK = 256`.

Training has two random choices. Draw $k$ uniformly from $\{1,\ldots,T\}$, then choose a uniformly random set $M$ of $k$ positions. Predict every missing byte and average its cross-entropy.

$$\mathcal L_\theta(x) = \mathbb E_{k,M}\left[\frac{1}{k}\sum_{i\in M}-\log p_\theta(x_i\mid z_M)\right].$$

This is what `corrupt()` and `diffusion_loss()` implement. Each training example has equal weight regardless of how many of its bytes are hidden.

### Why this is diffusion

In the continuous-time absorbing-mask process, each byte is replaced by `MASK` independently with probability $t\in[0,1]$. The state begins clean at $t=0$ and becomes fully masked at $t=1$. The time-independent masked-diffusion negative ELBO per byte is

$$\mathbb E_{t,M}\left[\frac{1}{Tt}\sum_{i\in M}-\log p_\theta(x_i\mid z_M)\right],\quad t\sim\mathrm{Uniform}(0,1).$$

A denoiser can omit time conditioning. Given any particular corrupted string, all compatible clean strings have the same corruption likelihood $t^k(1-t)^{T-k}$. This factor cancels when computing the conditional distribution of the missing bytes.

For a particular nonempty mask set of size $k$, integrate its probability times the loss weight:

$$\int_0^1 t^{k-1}(1-t)^{T-k}\,dt = \frac{(k-1)!(T-k)!}{T!} = \frac{1}{k\binom{T}{k}}.$$

Substitution gives exactly the first objective. The continuous noise level and its reciprocal weight disappear from the implementation. This derivation is closely related to [Autoregressive Diffusion Models](https://arxiv.org/abs/2110.02037), [RADD](https://arxiv.org/abs/2406.03736), and [MDLM](https://arxiv.org/abs/2406.07524).

## 2. Reveal bytes in a random order

Start with a string of unknown bytes, optionally fixing any subset of positions. `sample()` chooses a random permutation of positions, reveals one missing byte at a time, and conditions each prediction on everything already visible. The supplied bytes remain fixed.

This gives a normalized sequence distribution through the chain rule. For a generation order $\pi$, its probability is

$$p_\theta^\pi(x) = \prod_{j=1}^T p_\theta(x_{\pi_j}\mid x_{\pi_{<j}}).$$

A uniformly random generation order has expected negative log-likelihood per byte equal to $\mathcal L_\theta(x)$. At each stage, the remaining mask set is uniform given its size, and the next byte is uniform within that set. Thus the mask loss averages over the possible next positions. Jensen's inequality also makes this expected loss an upper bound on the negative log-likelihood per byte of the mixture over orders.

### Parallel sampling

With `sample(model, initial, steps=32)`, assign every missing position a uniformly random reveal round from 32 possibilities. This has the same reveal-time law as the absorbing reverse process: with $r$ rounds remaining, each still-hidden byte has probability $1/r$ of being revealed now. The selected values are drawn from the model's conditional marginals in parallel.

Consider a distribution with equal probability of `AA` and `BB`. Each byte marginal assigns equal probability to A and B. Drawing both independently produces a valid pair only half the time. Revealing either one first determines the other. The [tests](tests/test_byte_diffusion.py) exercise this example and verify the loss identity by summing over every reveal order of a three-byte sequence.

The number of reveal rounds controls the trade-off between parallelism and representing dependencies. At the default temperature of 1, sequential sampling exactly follows the learned conditionals for the chosen order. Parallel sampling uses a factorized approximation when a round reveals several bytes together.

## 3. One network, two spatial scales

Individual bytes are cheap to embed, but global attention across a long byte sequence is expensive. Group contiguous bytes into fixed-size patches. Use a small local encoder, one latent vector per patch, a bidirectional latent network, and a local decoder.

```text
corrupted bytes   a ? c d | ? f ? h | i j ? ?    [B, T]
                          │
                  local encoder + pack
                          │
patch latents       [ p0 ]   [ p1 ]   [ p2 ]     [B, ceil(T/P), H]
                          │
                     latent mixer
                          │
contextual latents  [ h0 ]   [ h1 ]   [ h2 ]
                          │
                  unpack + local decoder
                          │
byte logits        [B, T, 256]
```

Each patch holds $P$ bytes. The local encoder processes patches with shared weights, using positional embeddings within the patch. A linear layer packs its ordered byte representations into one latent. After mixing across patches, a second linear layer unpacks each contextual latent and adds the local representations. The decoder produces a categorical distribution over 256 bytes at each position.

The patch boundaries are fixed, so the encoder and decoder can operate entirely on the corrupted sequence. An incomplete final patch is padded with masks and cropped before returning predictions. The model accepts any positive sequence length up to its configured context length.

For a fixed model width, the two attention scales have sequence-length costs of $O(TP)$ locally and $O((T/P)^2)$ globally per denoising pass. `Config(mixer="recurrent")` instead uses a bidirectional GRU across the patches, giving linear sequence-length cost for fixed patch size. It recomputes both sweeps from the visible bytes on each pass.

The architecture draws inspiration from the learned byte patches of [BLT](https://arxiv.org/abs/2412.09871). [BLT-D](https://arxiv.org/abs/2605.08044) uses masked diffusion in its local byte decoder with a causal latent model. Here the entire hierarchy is bidirectional and shares the same masked objective. The experiments in [The Efficiency Gap in Byte Modeling](https://arxiv.org/abs/2605.12928) give a concrete reason to study the interaction between local representations and diffusion over byte sequences.

## Train on a byte stream

The repository includes an original miniature corpus and [run.py](run.py), a small trainer and sampler. Use Python 3.10 or newer, with PyTorch 2.2 or newer.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python run.py train --context 64 --width 64 --layers 2 --steps 400 \
    --out runs/workshop.pt
python run.py sample runs/workshop.pt --prefix 'the fox ' --new-bytes 32
```

Use `--data path/to/corpus.txt` to train on your own raw byte stream. The final 10% is reserved for validation. Set `--mixer recurrent` to try a recurrent latent network, or `--patch-size 1` to study a denoiser without spatial compression. The driver selects CUDA, Apple MPS, or CPU automatically. Use `--device cpu` for an explicit CPU run.

A sample can have both a prefix and a suffix. `--new-bytes` gives the exact number of unknown bytes between them. If omitted, the unknown span fills the remaining context. `--steps 32` selects parallel reveal rounds. `--out sample.bin` writes the generated bytes verbatim, while the terminal escapes invalid UTF-8.

### A reproduced miniature experiment

CPU, Python 3.12, PyTorch 2.13, seed 42, 64-byte contexts, 4-byte patches, width 64, two latent layers, batch size 16.

| Latent mixer | Parameters | Steps | Initial loss (bits/byte) | Final loss (bits/byte) |
| --- | ---: | ---: | ---: | ---: |
| Attention | 159,968 | 400 | 8.068 | 3.840 |
| Bidirectional GRU | 97,632 | 400 | 8.317 | 3.880 |
| Attention, learning rate 0.001 | 159,968 | 1,200 | 8.068 | 2.533 |

The loss is estimated on the 338-byte validation tail of the bundled corpus, in nats divided by $\log 2$. These learning-loop checks use one seed, a repetitive corpus, and different parameter counts across the mixers. A scaling comparison would require matched parameter and compute budgets and larger held-out datasets.

The longer run can reproduce a three-byte infill with fixed left and right context:

```sh
python run.py train --device cpu --context 64 --width 64 --layers 2 \
    --steps 1200 --lr 0.001 --out runs/rank-long.pt
python run.py sample runs/rank-long.pt --device cpu --prefix 'the fox wea' \
    --suffix ' a red reed.' --new-bytes 3 --temperature 0.5
# the fox weaves a red reed.
```

Longer generations with this miniature model can contain misspellings and invalid UTF-8. The short infill demonstrates learned conditional byte prediction.

## Verify the implementation

```sh
python -m unittest discover -s tests -v
```

The tests cover corruption, the loss identity, visible-byte preservation, exact sequential sampling, parallel reveal times, and gradients through both hierarchical mixers.

For the literature beyond the mathematical foundations and byte architectures already linked, see [Block Diffusion](https://arxiv.org/abs/2503.09573) for variable lengths and blockwise generation, and [CLA-1](https://constructoragi.com/cla-1) for continual learning with recurrent representations. This implementation provides a small fixed-context denoiser and a generative objective that can also be used to study persistent parameter updates from experience.
