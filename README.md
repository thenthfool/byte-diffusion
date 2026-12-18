# Byte Diffusion

A reference implementation of masked diffusion over raw bytes.

The model reads a partially observed byte string and predicts a probability distribution at each position. Train it by hiding bytes and predicting them. Generate by revealing unknown bytes in an order of your choosing. The vocabulary consists of the 256 byte values and one extra input symbol, `MASK`.

[![An eight-byte nucleotide string illustrates corruption, dyadic encoding, a bidirectional latent mixer, skip-connected decoding, masked training and iterative generation.](figures/algorithm-teaser.png)](figures/algorithm-teaser.pdf)

Everything essential is in [byte_diffusion.py](byte_diffusion.py). The diffusion algorithm accepts any denoiser with the same input and output shapes. The included network uses a hierarchy of byte patches, with attention or recurrence at the coarse level.

- [Byte Diffusion from First Principles (PDF)](docs/byte-diffusion-theory.pdf) is an illustrated guide to the objective, sampler, neural network, conditioning experiments, and prospective sequence–structure applications. [LaTeX source](docs/byte-diffusion-theory.tex).
- [Implementation blueprint (PDF)](figures/architecture-blueprint.pdf) specifies tensor shapes, skip connections and mixer equations. [Illustrated pyramid](figures/byte-diffusion.png) · [Operator diagram](figures/architecture-operators.png) · [TikZ source](figures/architecture-blueprint.tex).
- [Worked examples (PDF)](figures/worked-examples.pdf) traces individual bytes through the objective, structured corruption, patch alignment and guidance. [TikZ source](figures/worked-examples.tex).
- [Algorithm overview (editable TikZ source)](figures/algorithm-teaser.tex).

The reference is organized around three independent choices:

| Component | Reference choice | Reason |
| --- | --- | --- |
| Objective | Uniform nonempty mask count, mean masked-byte cross-entropy | An exact time-integrated objective for absorbing-mask diffusion. |
| Denoiser | Byte embeddings, fixed dyadic patches, bidirectional latent mixing, additive skips | Deterministic groups with predictable tensor shapes and a shorter global sequence. |
| Sampler | Uniform random reveal order, one byte per draw by default | Defines a normalized distribution and lets each prediction condition on earlier draws. |

All learned representations come from the corrupted bytes. A denoiser replacement only needs to map an integer tensor of shape `[batch, bytes]` to logits of shape `[batch, bytes, 256]`. The objective and sampler retain their meaning for any such network.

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

![A four-byte worked example of masked prediction, cross-entropy and random-order generation.](figures/training-and-sampling.png)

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

The encoder collects local information into a shorter sequence of patch vectors. The latent mixer exchanges information across patches. The decoder sends the contextual information back to the individual byte positions, adding the matching saved encoder features along the way.

[![A U-shaped tensor flow shows the encoder merging pairs, the latent mixer exchanging information across patches, and the decoder adding aligned skips at each resolution.](figures/architecture-blueprint.png)](figures/architecture-blueprint.pdf)

*The dashed lines carry saved local features from the corrupted input. Solid lines carry the transformed representations through the encoder, mixer and decoder. At each decoder level the two inputs are added elementwise.*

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

## Research directions

The same denoiser can be used to study how representations, conditioning and persistent adaptation interact. The following findings come from Plover's separate exploratory byte lab, using the reference network with four-byte patches, a local width of 32 and three attention layers at width 128. They are small synthetic experiments with held-out combinations, and the experiment code and results are maintained separately from this reference library.

### Conditioning across segments

![A concrete 192-byte RGB image conditions a masked 28-byte caption. Below, the same four-byte span straddles a fixed patch boundary or is aligned by NUL padding.](figures/segment-corruption.png)

For a record containing an image and a caption, draw the image's mask count independently of the caption's. This exposes the denoiser to very different amounts of available information on each side. One can also occasionally leave an entire segment visible and average the loss separately over the segments.

For disjoint byte segments $S_j$, choose a mask set $M_j\subseteq S_j$ for each segment and form a single corrupted record $z$. A segment-balanced training objective is

```math
\mathcal L_{\mathrm{seg}}(x) = \mathbb E_{M_1,\ldots,M_J}\left[\sum_{j=1}^J \frac{\sum_{i\in M_j}-\log p_\theta(x_i\mid z)}{\max(1,|M_j|)}\right].
```

The choice of masking distributions and relative segment weights defines a new structured training objective. The exact unconditional ELBO derivation in Section 1 assumes a single uniform mask count over the whole record.

On 8×8 RGB images of colored geometric shapes paired with byte-encoded captions, the resulting held-out performance was:

| Training corruption and loss | Image → caption | Caption → image |
| --- | ---: | ---: |
| Whole record | 8% | 11% |
| Separate segment losses | 14% | 13% |
| Independent mask counts + segment losses | 48% | 74% |
| Also leave one segment visible in some examples | 50% | 83% |

These are three-seed means over 12 held-out color, shape and position combinations. Caption accuracy is exact byte match. Image accuracy is the nearest-template identification rate. The masks can also be restricted to a reply while keeping its conditioning prompt visible.

### The geometry of copying

In a second task, the model converts three user-supplied words into a requested naming style. Padding message segments to four-byte patch boundaries raised exact reply accuracy from 11% to 96% across three seeds at a fixed training budget. Both layouts achieved 99–100% accuracy on the broad naming style.

Fixed local positions and dyadic grouping make the relative alignment of repeated information important. Testing shifted patch grids, overlapping patches and longer training would help determine how much of this dependence can be learned away. Giving instruction and user bytes distinct role embeddings also improved robustness against an imitation of the system marker in initial single-seed trials.

### Selective guidance

![Worked categorical guidance example. The prompt barely changes the predicted letter at the first hidden position but changes the separator distribution at the second. A probability floor excludes an implausible byte amplified by the raw ratio.](figures/guidance-example.png)

For a partially observed state, evaluate the denoiser twice, once with the instruction present and once with the instruction blank. Call the corresponding byte distributions $p_c$ and $p_0$. In the spirit of [classifier-free guidance](https://arxiv.org/abs/2207.12598), a guided categorical distribution is

```math
q_w(b) \propto p_c(b)^w p_0(b)^{1-w}.
```

The log-probability difference identifies byte values whose probability changes in the presence of the instruction. Amplification can also exaggerate implausible alternatives. A simple experiment gates guidance by the total variation distance between the two distributions (at least 0.1), and restricts the proposed bytes to those with at least 1% conditional probability, retaining the best conditional byte if necessary. These thresholds and the guidance weight are experimental sampler choices. The worked example uses toy categorical distributions and temperature 1.

In the naming task, strong unrestricted guidance at temperature 1 yielded 23% exact instruction following and 27% word preservation. Adding both constraints raised these to 76% and 81%, respectively (three seeds, guidance weight 5). Word preservation ignores the capitalization and separators used to render the supplied words.

### Learning from guided predictions

Guidance adds an extra denoiser evaluation to generation. A student can learn the resulting behavior from the teacher's sampled completions or from its categorical distributions over the masked bytes. In either case, the same masked-position loss is used.

In the three-seed naming experiment, four rounds of adaptation raised exact instruction following from 23% to about 89% at temperature 0.25, for both hard and soft teacher targets. With a blank instruction the original default style was used only 3–12% of the time, down from 97%.

Plover then repeated the experiment with the instruction blanked in 15% of training rows, so the student also learned from the original teacher's blank-context responses. The results show the importance of explicitly training for retention.

| Adaptation | Exact instruction following | Original default on blank prompt |
| --- | ---: | ---: |
| Before adaptation | 23% | 97% |
| Hard teacher targets | 89% | 3% |
| Soft teacher targets | 89% | 11% |
| Hard targets, 15% blank prompts | 89% | 98% |
| Soft targets, 15% blank prompts | 88% | 97% |
| Train on own successful drafts | 89% | 1% |

Adaptation results are three-seed averages after four rounds. All the successful methods reach a similar spelling ceiling on this synthetic task. The blank-context examples preserve the tested default behavior. Whether they preserve other capabilities, and whether teacher distributions help when successful drafts are rare, remain open questions. The reference provides a small setting in which to explore those questions and persistent low-rank adaptation.

### Sequence and three-dimensional structure

DNA or RNA can be stored as a byte sequence with one ASCII byte per nucleotide. A paired structure could be encoded as a second byte segment containing discretized geometric information. A joint record would then support three types of conditional generation with the same denoiser:

```text
                  sequence bytes      geometry bytes
Folding           observed            masked
Inverse folding   masked              observed
Joint completion  partially masked    partially masked
```

Separate mask counts allow training to cover these regimes. A sensible initial geometric representation is a quantized distance map, which removes global translations and rotations but does not determine handedness and grows quadratically with sequence length. A more compact alternative is a sequence of quantized local geometry descriptors. Encoding floating-point coordinate bytes directly is also possible, although numerical proximity need not correspond to byte similarity. The reference has no built-in geometric equivariance or constraints on molecular validity.

Related work already establishes several parts of this idea. [D3LM](https://arxiv.org/abs/2603.01780) trains masked diffusion language models on DNA sequences. [DPLM-2](https://arxiv.org/abs/2410.13782) jointly learns protein sequence and discretized 3D structure in one diffusion language model. [MMDiff](https://arxiv.org/abs/2401.06151) and [Li et al.](https://openreview.net/pdf?id=cpc63YrVWN) model nucleic-acid sequence and geometry with coupled discrete and geometric diffusion. [RNAFlow](https://arxiv.org/abs/2405.18768) couples RNA sequence generation with geometry through flow matching. This byte-level reference offers a particularly small baseline for investigating the role of geometric representations, masking patterns, and patch sizes.

An evaluation would compare structure completion quality on held-out structural families with sequence-only and geometry-aware models, using aligned coordinate error, local distance agreement, and geometric validity alongside masked-byte error. Cross-modal completion has been tested here on synthetic images and captions. Molecular structure prediction remains an untested application of this implementation.

## Verify the implementation

```sh
python -m unittest discover -s tests -v
```

The tests cover corruption, the loss identity, visible-byte preservation, exact sequential sampling, parallel reveal times, and gradients through both hierarchical mixers.

## Bibliography

### Discrete diffusion and iterative prediction

- Uria, Murray and Larochelle (2014), [A Deep and Tractable Density Estimator](https://proceedings.mlr.press/v32/uria14.html). Order-agnostic autoregressive density estimation.
- Austin et al. (2021), [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006). Discrete transition kernels, including absorbing states.
- Hoogeboom et al. (2021), [Autoregressive Diffusion Models](https://arxiv.org/abs/2110.02037). Random-order generation and parallel decoding.
- Chang et al. (2022), [MaskGIT: Masked Generative Image Transformer](https://arxiv.org/abs/2202.04200). Iterative masked prediction in a discrete image representation.
- Ho and Salimans (2022), [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598). Combining conditional and unconditional predictions during generation.
- Pandey and Mandt (2023), [A Complete Recipe for Diffusion Generative Models](https://arxiv.org/abs/2303.01748). Continuous diffusion processes in augmented spaces.
- Lou et al. (2023), [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834). Score entropy and discrete probability ratios (SEDD).
- Ou et al. (2024), [Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data](https://arxiv.org/abs/2406.03736). Time-independent conditional prediction (RADD).
- Sahoo et al. (2024), [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524). A simplified absorbing-mask language objective (MDLM).
- Nie et al. (2025), [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992). Scaling masked diffusion language models (LLaDA).
- Arriola et al. (2025), [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573). Autoregressive block scheduling and within-block diffusion.
- Drozdova et al. (2026), [Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning](https://arxiv.org/abs/2609.01449). Persistent denoiser state and shared iterative updates. The recurrent mixer in this reference is instead recomputed on every pass.

### Raw bytes and multiscale networks

- Xue et al. (2021), [ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models](https://arxiv.org/abs/2105.13626). Byte-level pretraining and text generation.
- Yu et al. (2023), [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185). Local byte processing and global patch representations.
- Horton et al. (2023), [Bytes Are All You Need](https://arxiv.org/abs/2306.00238). Learning across raw file formats.
- Gu and Dao (2023), [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752). A linear-time alternative to attention for global sequence mixing.
- Pagnoni et al. (2024), [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871). Dynamic byte patches and local/global processing.
- Kallini et al. (2026), [Fast Byte Latent Transformer](https://arxiv.org/abs/2605.08044). BLT-D and faster byte generation through an auxiliary block-diffusion objective.
- Lee et al. (2026), [The Efficiency Gap in Byte Modeling](https://arxiv.org/abs/2605.12928). Compute-matched comparisons of byte and token language models with autoregressive and masked-diffusion objectives.

### Molecular sequences and structure

- Morehead et al. (2023), [Towards Joint Sequence-Structure Generation of Nucleic Acid and Protein Complexes with SE(3)-Discrete Diffusion](https://arxiv.org/abs/2401.06151). Coupled molecular sequence and geometric diffusion (MMDiff).
- Wang et al. (2024), [Diffusion Language Models Are Versatile Protein Learners](https://arxiv.org/abs/2402.18567). Protein sequence diffusion and conditional generation (DPLM).
- Huang et al. (2024), [RiboDiffusion: Tertiary Structure-based RNA Inverse Folding with Generative Diffusion Models](https://arxiv.org/abs/2404.11199). Geometry-conditioned RNA inverse folding.
- Nori and Jin (2024), [RNAFlow: RNA Structure & Sequence Design via Inverse Folding-Based Flow Matching](https://arxiv.org/abs/2405.18768). RNA sequence and structure generation with flow matching.
- Wang et al. (2024), [DPLM-2: A Multimodal Diffusion Protein Language Model](https://arxiv.org/abs/2410.13782). Joint discrete modeling of protein sequences and quantized geometry.
- Abramson et al. (2024), [Accurate Structure Prediction of Biomolecular Interactions with AlphaFold 3](https://www.nature.com/articles/s41586-024-07487-w). Atom-coordinate diffusion for biomolecular structure prediction.
- Yang et al. (2026), [D3LM: A Discrete DNA Diffusion Language Model for Bidirectional DNA Understanding and Generation](https://arxiv.org/abs/2603.01780). Masked DNA sequence diffusion.
- Li et al. (2026), [A Joint Diffusion Model with Pre-Trained Priors for RNA Sequence-Structure Co-Design](https://openreview.net/pdf?id=cpc63YrVWN). Joint discrete and equivariant geometric diffusion using pretrained structure priors.

### Adaptation and retention

- Kirkpatrick et al. (2016), [Overcoming Catastrophic Forgetting in Neural Networks](https://arxiv.org/abs/1612.00796). Regularizing parameter changes that interfere with prior tasks.
- Rolnick et al. (2018), [Experience Replay for Continual Learning](https://arxiv.org/abs/1811.11682). Mixing experience from previous tasks into ongoing training.
- Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). Parameter-efficient weight updates.
- Constructor, [CLA-1](https://constructoragi.com/cla-1). An architecture note on continual learning with recurrence.
