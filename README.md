# Byte Diffusion

A reference implementation of masked diffusion over raw bytes.

The model is a function from a partially observed byte string to a probability distribution at each position. Train it by hiding bytes and predicting them. Generate by revealing unknown bytes in an order of your choosing. The only vocabulary is the 256 byte values and an absorbing mask symbol.

Everything essential is in [byte_diffusion.py](byte_diffusion.py). The diffusion algorithm accepts any denoiser with the same input and output shapes. The included model learns a hierarchy of byte patches and can use attention or recurrence at the latent level.

[**Byte Diffusion from First Principles (PDF)**](docs/byte-diffusion-theory.pdf) derives the training objective, explains sampling with worked examples, and writes out the encoder, mixers, and decoder mathematically. [Editable LaTeX source](docs/byte-diffusion-theory.tex).

[**Implementation blueprint (PDF)**](figures/architecture-blueprint.pdf) has two sheets. Tensor flow and skip connections are on the first, exact mixer equations and training/sampling algorithms on the second. [Architecture PNG](figures/architecture-blueprint.png) · [Operators PNG](figures/architecture-operators.png) · [Editable TikZ source](figures/architecture-blueprint.tex).

![Byte Diffusion combines a dyadic encoder and skip-connected decoder with masked training and random-order generation.](figures/byte-diffusion.png)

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

```math
\mathcal{L}_\theta(x) = \mathbb{E}_{k,M}\left[\frac{1}{k}\sum_{i\in M}-\log p_\theta(x_i\mid z_M)\right].
```

This is what `corrupt()` and `diffusion_loss()` implement. Each training example has equal weight regardless of how many of its bytes are hidden.

### Why this is diffusion

In the continuous-time absorbing-mask process, each byte is replaced by `MASK` independently with probability $t\in[0,1]$. The state begins clean at $t=0$ and becomes fully masked at $t=1$. The time-independent masked-diffusion negative ELBO per byte is

```math
\mathbb{E}_{t,M}\left[\frac{1}{Tt}\sum_{i\in M}-\log p_\theta(x_i\mid z_M)\right],\qquad t\sim\mathrm{Uniform}(0,1).
```

A denoiser can omit time conditioning. Given any particular corrupted string, all compatible clean strings have the same corruption likelihood $t^k(1-t)^{T-k}$. This factor cancels when computing the conditional distribution of the missing bytes.

For a particular nonempty mask set of size $k$, integrate its probability times the loss weight:

```math
\int_0^1 t^{k-1}(1-t)^{T-k}\,dt = \frac{(k-1)!(T-k)!}{T!} = \frac{1}{k\binom{T}{k}}.
```

Substitution gives exactly the first objective. The continuous noise level and its reciprocal weight disappear from the implementation. This derivation is closely related to [Autoregressive Diffusion Models](https://arxiv.org/abs/2110.02037), [RADD](https://arxiv.org/abs/2406.03736), and [MDLM](https://arxiv.org/abs/2406.07524).

## 2. Reveal bytes in a random order

Start with a string of unknown bytes, optionally fixing any subset of positions. `sample()` chooses a random permutation of positions, reveals one missing byte at a time, and conditions each prediction on everything already visible. The supplied bytes remain fixed.

This gives a normalized sequence distribution through the chain rule. For a generation order $\pi$, its probability is

```math
p_\theta^\pi(x) = \prod_{j=1}^T p_\theta(x_{\pi_j}\mid x_{\pi_1},\ldots,x_{\pi_{j-1}}).
```

A uniformly random generation order has expected negative log-likelihood per byte equal to $\mathcal{L}_\theta(x)$. At each stage, the remaining mask set is uniform given its size, and the next byte is uniform within that set. Thus the mask loss averages over the possible next positions. Jensen's inequality also makes this expected loss an upper bound on the negative log-likelihood per byte of the mixture over orders.

### Parallel sampling

With `sample(model, initial, steps=32)`, assign every missing position a uniformly random reveal round from 32 possibilities. This has the same reveal-time law as the absorbing reverse process: with $r$ rounds remaining, each still-hidden byte has probability $1/r$ of being revealed now. The selected values are drawn from the model's conditional marginals in parallel.

Consider a distribution with equal probability of `AA` and `BB`. Each byte marginal assigns equal probability to A and B. Drawing both independently produces a valid pair only half the time. Revealing either one first determines the other. The [tests](tests/test_byte_diffusion.py) exercise this example and verify the loss identity by summing over every reveal order of a three-byte sequence.

The number of reveal rounds controls the trade-off between parallelism and representing dependencies. At the default temperature of 1, sequential sampling exactly follows the learned conditionals for the chosen order. Parallel sampling uses a factorized approximation when a round reveals several bytes together.

## 3. One network, many spatial scales

Individual bytes are cheap to embed. Aggregate adjacent representations in pairs until they reach the desired coarse resolution, then mix the coarse latents. The decoder walks down the same binary tree with a skip connection from the corresponding encoder level.

```text
                         encoder                decoder
                         ───────                ───────
 1 byte per node      a ? c d ? f ? h  ────skip───  · · · · · · · ·
                          │                              ▲
 2 bytes per node      [u0][u1][u2][u3] ────skip─── [  ][  ][  ][  ]
                          │                              ▲
 4 bytes per node        [v0]  [v1]    ────skip───    [  ]  [  ]
                          │                              ▲
 8 bytes per node           [w0]     ──coarse context──  [h0]
                                 mix with other patches
```

For a patch size $P=2^L$, a representation at level $\ell$ summarizes an aligned contiguous group of $2^\ell$ bytes. An intermediate merge concatenates its two children and applies a learned linear map and GELU. The final merge projects to the global latent width. After mixing across patches, a learned expansion creates two child representations from each parent, adding the encoder features at that level. Each scale has its own parameters shared across all positions.

Let $h_i^{(0)}$ be the local byte representations computed from the corrupted input. An intermediate merge is

```math
h_i^{(\ell+1)}=\mathrm{GELU}\left(W^\uparrow_\ell[h_{2i}^{(\ell)};h_{2i+1}^{(\ell)}]+b^\uparrow_\ell\right).
```

The final linear merge produces one latent vector $r_j$ per patch. The **latent mixer** maps this sequence of coarse vectors to contextual vectors $c_j$, allowing information to travel between patches.

### Mixing across patches

![An earlier patch contains CODE=FOX and a later patch contains CODE followed by three masks. Attention retrieves information directly from the first patch, while a GRU passes it through successive states. The decoder uses the contextual vector to predict the three hidden bytes.](figures/latent-mixer.png)

Imagine a sequence in which a code appears twice, and its second occurrence is masked. The encoder produces a vector for each eight-byte patch. The mixer helps the vector at patch 3 recover information about `FOX` from patch 1. The attention path can access that distant patch directly. The recurrent path carries information through a sequence of learned states. The contextual vector returns to the local byte decoder, which predicts the missing bytes together with the fine-scale encoder features. The attention weights and completion in the figure are illustrative.

The attention version uses pre-normalized transformer blocks. If $X$ is the normalized sequence of coarse latents, learned projections form queries $Q=XW_Q$, keys $K=XW_K$, and values $V=XW_V$ (with affine biases). For one attention head,

```math
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}\right)V.
```

Each query compares with every key. The row-wise softmax converts these scores into weights that sum to one, and the output is the corresponding weighted sum of value vectors. The implementation combines multiple heads with residual connections and a feed-forward network. The recurrent version computes forward and backward GRU sweeps,

```math
g_j^\rightarrow=\mathrm{GRU}_\rightarrow(r_j,g_{j-1}^\rightarrow),\qquad g_j^\leftarrow=\mathrm{GRU}_\leftarrow(r_j,g_{j+1}^\leftarrow).
```

The forward state carries information from patches to the left, and the backward state carries information from the right. Each direction has half the coarse latent width. For stacked GRUs, subsequent layers consume the concatenated directional states of the previous layer. The final recurrent mixer output is $c_j=r_j+[g_j^\rightarrow;g_j^\leftarrow]$, using the top-layer states.

### Returning to bytes

The coarse contextual vector is normalized and linearly expanded into its children, adding the matching encoder representations. An intermediate expansion takes a contextual parent $d_i^{(\ell+1)}$ back to two local children:

```math
[d_{2i}^{(\ell)};d_{2i+1}^{(\ell)}]=[h_{2i}^{(\ell)};h_{2i+1}^{(\ell)}]+\mathrm{GELU}\left(W^\downarrow_\ell d_i^{(\ell+1)}+b^\downarrow_\ell\right).
```

The skip is an **elementwise addition** of two tensors with the same shape and aligned byte positions. The encoder saves the local features $h^{(\ell)}$ before merging them into their parent. The decoder expands coarse context back to that scale and adds the saved features, keeping the local feature width fixed. For a masked byte, those features derive from the mask embedding, positional information, and any visible local neighbors. This lets the output use fine local cues alongside information from distant patches. The complete operation is illustrated in the [tensor-flow diagram](figures/architecture-blueprint.png).

After local pair attention and layer normalization, a linear head produces logits $o_i\in\mathbb{R}^{256}$. The predicted byte probability is $p_\theta(x_i=b\mid z_M)=\mathrm{softmax}(o_i)_b$. Substituting these predictions into the training objective in Section 1 gives the end-to-end loss

```math
\mathcal{L}(\theta)=\mathbb{E}_{x,k,M}\left[\frac{1}{k}\sum_{i\in M}\left(\log\sum_{b=0}^{255}e^{o_{i,b}}-o_{i,x_i}\right)\right].
```

Backpropagation through this one objective learns all the embeddings, merge and expansion operators, latent mixer, and prediction head together.

The local encoder and decoder use attention within adjacent pairs of bytes, with positional embeddings within the patch. All the intermediate levels use pairwise merges and expansions. For padded length $\widetilde{T}=P\lceil T/P\rceil$, the total number of nodes is bounded by twice the padded length by the geometric series. Thus the pyramid work is linear in the padded number of bytes for fixed widths, even as the number of scales grows. The global attention over $\lceil T/P\rceil$ patches has quadratic cost in that smaller sequence length.

The patch boundaries are fixed, so the encoder and decoder can operate entirely on the corrupted sequence. An incomplete final patch is padded with masks and cropped before returning predictions. The model accepts any positive sequence length up to its configured context length.

`Config(mixer="recurrent")` uses a bidirectional GRU across the patches, giving linear sequence-length cost across the entire hierarchy. It recomputes both sweeps from the visible bytes on each pass.

For comparison, `Config(aggregation="flat")` uses one direct packing and unpacking projection per patch, with attention over all $P$ local bytes. This also supports patch sizes that are divisors of the context length and are not powers of two. The dyadic architecture is the default. Both use the same corruption, loss, and sampler.

The architecture draws inspiration from the learned byte patches of [BLT](https://arxiv.org/abs/2412.09871). [BLT-D](https://arxiv.org/abs/2605.08044) uses masked diffusion in its local byte decoder with a causal latent model. Here the entire hierarchy is bidirectional and shares the same masked objective. The experiments in [The Efficiency Gap in Byte Modeling](https://arxiv.org/abs/2605.12928) give a concrete reason to study the interaction between local representations and diffusion over byte sequences.

## Train on a byte stream

The repository includes an original miniature corpus and [run.py](run.py), a small trainer and sampler. Use Python 3.10 or newer, with PyTorch 2.2 or newer.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python run.py train --context 64 --patch-size 8 --width 64 --layers 2 --steps 400 \
    --out runs/workshop.pt
python run.py sample runs/workshop.pt --prefix 'the fox ' --new-bytes 32
```

Use `--data path/to/corpus.txt` to train on your own raw byte stream. The final 10% is reserved for validation. Set `--patch-size 8` for a 1/2/4/8-byte hierarchy, `--mixer recurrent` to try a recurrent latent network, or `--aggregation flat` for direct patch packing. Setting `--patch-size 1` gives a single spatial scale. The driver selects CUDA, Apple MPS, or CPU automatically. Use `--device cpu` for an explicit CPU run.

A sample can have both a prefix and a suffix. `--new-bytes` gives the exact number of unknown bytes between them. If omitted, the unknown span fills the remaining context. `--steps 32` selects parallel reveal rounds. `--out sample.bin` writes the generated bytes verbatim, while the terminal escapes invalid UTF-8.

### A reproduced miniature experiment

CPU, Python 3.12, PyTorch 2.13, seed 42, 64-byte contexts, 4-byte patches, width 64, two latent layers, batch size 16. These runs use the flat aggregation baseline.

| Latent mixer | Parameters | Steps | Initial loss (bits/byte) | Final loss (bits/byte) |
| --- | ---: | ---: | ---: | ---: |
| Attention | 159,968 | 400 | 8.068 | 3.840 |
| Bidirectional GRU | 97,632 | 400 | 8.317 | 3.880 |
| Attention, learning rate 0.001 | 159,968 | 1,200 | 8.068 | 2.533 |

The loss is estimated on the 338-byte validation tail of the bundled corpus, in nats divided by $\log 2$. These learning-loop checks use one seed, a repetitive corpus, and different parameter counts across the mixers. A scaling comparison would require matched parameter and compute budgets and larger held-out datasets.

An eight-byte patch experiment with the same context, width, depth, seed, and 400-step budget tests the additional scales explicitly:

| Aggregation | Latent mixer | Parameters | Initial loss (bits/byte) | Final loss (bits/byte) |
| --- | --- | ---: | ---: | ---: |
| Flat | Attention | 176,096 | 8.462 | 4.072 |
| Dyadic (1/2/4/8 bytes) | Attention | 159,712 | 8.340 | 4.023 |
| Dyadic (1/2/4/8 bytes) | Bidirectional GRU | 97,376 | 8.016 | 4.008 |

The longer run can reproduce a three-byte infill with fixed left and right context:

```sh
python run.py train --device cpu --context 64 --patch-size 4 --aggregation flat --width 64 --layers 2 \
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
