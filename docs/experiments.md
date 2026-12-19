# Small experiments

[Back to the reference implementation](../README.md) · [Diffuse Dream byte lab](https://thenthfool.github.io/diffuse-dream/bytes.html)

## Reproduced miniature text experiments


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

![A concrete 192-byte RGB image conditions a masked 28-byte caption. Below, the same four-byte span straddles a fixed patch boundary or is aligned by NUL padding.](../figures/segment-corruption.png)

For a record containing an image and a caption, draw the image's mask count independently of the caption's. This exposes the denoiser to very different amounts of available information on each side. One can also occasionally leave an entire segment visible and average the loss separately over the segments.

For disjoint byte segments $S_j$, choose a mask set $M_j\subseteq S_j$ for each segment and form a single corrupted record $z$. A segment-balanced training objective is

```math
\mathcal L_{\mathrm{seg}}(x) = \mathbb E_{M_1,\ldots,M_J}\left[\sum_{j=1}^J \frac{\sum_{i\in M_j}-\log p_\theta(x_i\mid z)}{\max(1,|M_j|)}\right].
```

The choice of masking distributions and relative segment weights defines a new structured training objective. The [core objective](../README.md#1-train-a-denoiser) derives from a single uniform mask count over the whole record.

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

Fixed local positions and dyadic grouping make the relative alignment of repeated information important. Testing shifted patch grids, overlapping patches and longer training would help determine how much of this dependence can be learned away. Giving instruction and user bytes distinct role embeddings also improved robustness against an exact imitation of the system marker. Across three seeds, 96–98% of replies retained the requested style and 56–66% were exactly correct, depending on message order. Marker-only models retained the requested style in 39–48% of replies and were exactly correct in 24–25%. These naming-task results concern a synthetic forgery test; many failures were spelling errors.

### Selective guidance

![Worked categorical guidance example. The prompt barely changes the predicted letter at the first hidden position but changes the separator distribution at the second. A probability floor excludes an implausible byte amplified by the raw ratio.](../figures/guidance-example.png)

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

Adaptation results are three-seed averages after four rounds. All the successful methods reach a similar spelling ceiling on this synthetic task. The blank-context examples preserve the tested default behavior. Whether they preserve other capabilities remains open. Follow-up experiments with rare desired replies found that copies of a guided base model plateaued near the teacher; training on correct drafts could exceed that plateau when the model generated enough examples. At a 10% training follow rate the guided teacher followed instructions in 17% of held-out replies, soft distillation reached 21%, and reward-filtered training with 2,048 drafts per round reached 38%, averaged across three seeds after eight rounds. See the byte lab for the full comparison. Persistent low-rank adaptation remains an open direction.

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

### Continuous-valued byte beliefs

The implemented absorbing process has a continuous noise time $t$ and a discrete state at each byte. The probability of masking a byte can range continuously between 0 and 1. RADD proves that the time variable can be integrated out, giving the uniform-mask-count loss used here. A sampled position still contains one of 256 byte values or MASK. [GenMD4](https://arxiv.org/abs/2406.04329) further allows the masking schedule to depend on the clean category, with a revised variational objective.

A different model could carry a probability vector $q_i\in\Delta^{255}$ for each byte. A soft-mask input embedding with mask mass $m_i\in[0,1]$ would be

```math
h_i=m_i E_{\mathrm{MASK}}+(1-m_i)\sum_{b=0}^{255}q_i(b)E_b.
```

A completely unknown byte has $m_i=1$. A supplied byte has $m_i=0$ and a point-mass distribution at its observed value. Intermediate states can preserve uncertainty about several byte values. The hierarchical encoder, latent mixer and decoder can consume these expected embeddings in place of integer embedding lookups. The soft state could also be expressed directly as a distribution on the 257-symbol simplex. Keep the probability vector itself as sampler state, since a 32-dimensional expected embedding is a lossy projection of a general 256-way distribution.

A meaningful corruption distribution is essential. Simply blending a clean byte's exact one-hot vector with the mask embedding can reveal its identity through the mixture, however small the clean contribution. A deterministic update that averages the old belief $q_i$ with the new model prediction can leave the intended joint distribution undetermined. In the `AA`/`BB` experiment, symmetric independent 50/50 beliefs may stay ambiguous indefinitely. A stochastic probability path or another mechanism for coordinating decisions supplies the needed semantics.

[Soft-Masked Diffusion Language Models](https://arxiv.org/abs/2510.17206) blends mask embeddings with earlier model predictions. [Simplex Diffusion Models](https://arxiv.org/abs/2609.35553) defines a stochastic Dirichlet path on categorical belief vectors and explicitly uses expected token embeddings. [Dirichlet Flow Matching](https://arxiv.org/abs/2402.05841) provides a related continuous probability-space formulation, applied to DNA sequences. [CoBit](https://arxiv.org/abs/2605.07013) instead operates on noisy analog binary encodings of semantic tokens. A 256-byte alphabet makes probability-vector inputs relatively inexpensive compared with the large vocabularies of subword models. These are candidate extensions to the hard-mask reference, requiring a corresponding training rule and sampler.

#### A controlled comparison

[DiffusionGemma](https://arxiv.org/abs/2608.00146) gives a useful intermediate design. Its discrete canvas can be revised throughout denoising. At every step it computes an expected token embedding from the predicted clean distribution and passes a learned transformation of that embedding into the next step as a continuous self-conditioning signal (Equation 6). Its noise process draws categorical values from a uniform prior, so this continuous signal is separate from the actual noisy categorical state.

Three versions of the byte-level denoiser would make the effect of persistent beliefs measurable:

| Variant | State between denoising evaluations | Training and generation |
| --- | --- | --- |
| Hard-mask baseline | Byte IDs plus MASK | Existing corruption and random-order sampler. |
| Self-conditioned discrete | Byte IDs plus a continuous vector computed from the preceding prediction | Train with and without a detached self-conditioning prediction. Compare absorbing-mask and revisable uniform-noise schedules. |
| Simplex diffusion | One 256-way probability vector per generated byte | Use the Dirichlet path and reverse transition from Simplex Diffusion Models, with expected byte embeddings as input. Keep observed bytes fixed. |

The local encoder, hierarchy and feature widths should be matched, accounting for any conditioning projection or extra denoiser evaluations. Evaluate recovery of joint structures such as the `AA`/`BB` pairs, longer copying tasks across patch boundaries, and held-out multimodal records. Measure exact completion, sample diversity and model evaluations at fixed quality, together with held-out loss under each model's own objective. This would determine whether retaining uncertain byte-level information provides a particular benefit to the coarse patch representations.

