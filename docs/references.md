# Reading list

[Back to the reference implementation](../README.md)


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
- Shi et al. (2024), [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329). A continuous-time cross-entropy objective and learnable state-dependent masking schedules (MD4 and GenMD4).
- Nie et al. (2024), [Scaling up Masked Diffusion Models on Text](https://arxiv.org/abs/2410.18514). Compute-matched scaling comparisons of masked and autoregressive language modeling.
- Nie et al. (2025), [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992). Scaling masked diffusion language models (LLaDA). Equation 6 gives the uniform-mask-count likelihood estimator, corresponding to this reference's loss after normalization by sequence length.
- Arriola et al. (2025), [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573). Autoregressive block scheduling and within-block diffusion.
- Liu et al. (2025), [TiDAR: Think in Diffusion, Talk in Autoregression](https://arxiv.org/abs/2511.08923). Parallel masked drafting and causal verification in a shared model.
- DiffusionGemma Team (2026), [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146). Warm-starts from Gemma 4, refines 256-token canvases with uniform discrete diffusion, and uses expected embeddings for self-conditioning (Equation 6). Includes entropy-bounded scheduling, sampler distillation and reinforcement learning.
- Washbourne et al. (2026), [ZAYA1.5-8B-Diffusion: Fast Agentic Diffusion](https://www.zyphra.com/our-work/zaya1.5-8b-diffusion). A self-speculative decoder with a shared masked draft canvas, autoregressive verification and a small Markov head for local dependencies.
- Drozdova et al. (2026), [Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning](https://arxiv.org/abs/2609.01449). Persistent denoiser state and shared iterative updates. The recurrent mixer in this reference is instead recomputed on every pass.

### Continuous state spaces for categorical data

- Chen et al. (2023), [A Cheaper and Better Diffusion Language Model with Soft-Masked Noise](https://arxiv.org/abs/2304.04746). Continuous text corruption and categorical prediction.
- Stark et al. (2024), [Dirichlet Flow Matching with Applications to DNA Sequence Design](https://arxiv.org/abs/2402.05841). Flow matching on the probability simplex.
- Hersche et al. (2025), [Soft-Masked Diffusion Language Models](https://arxiv.org/abs/2510.17206). Carries uncertainty across masked denoising steps by blending mask and predicted token embeddings.
- Batzolis et al. (2026), [Towards Closing the Autoregressive Gap in Language Modeling via Entropy-Gated Continuous Bitstream Diffusion](https://arxiv.org/abs/2605.07013). Gaussian diffusion over analog bit encodings of semantic tokens.
- Deschenaux et al. (2026), [Simplex Diffusion Models](https://arxiv.org/abs/2609.35553). Dirichlet probability paths with stochastic reverse transitions, expected embeddings and categorical cross-entropy.

### Raw bytes and multiscale networks

- Xue et al. (2021), [ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models](https://arxiv.org/abs/2105.13626). Byte-level pretraining and text generation.
- Yu et al. (2023), [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185). Local byte processing and global patch representations.
- Horton et al. (2023), [Bytes Are All You Need](https://arxiv.org/abs/2306.00238). Learning across raw file formats.
- Gu and Dao (2023), [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752). A linear-time alternative to attention for global sequence mixing.
- Pagnoni et al. (2024), [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871). Dynamic byte patches and local/global processing.
- Videau et al. (2025), [From Bytes to Ideas: Language Modeling with Autoregressive U-Nets](https://arxiv.org/abs/2506.14761). Causal byte-level hierarchy with multiscale pooling and upsampling.
- Rozental (2026), [Zonkey: A Hierarchical Diffusion Language Model with Differentiable Tokenization and Probabilistic Attention](https://arxiv.org/abs/2601.21768). Character-level hierarchical latent diffusion, differentiable segmentation and probabilistic existence weights.
- Kallini et al. (2026), [Fast Byte Latent Transformer](https://arxiv.org/abs/2605.08044). BLT-D and faster byte generation through an auxiliary block-diffusion objective.
- Lee et al. (2026), [The Efficiency Gap in Byte Modeling](https://arxiv.org/abs/2605.12928). Compute-matched comparisons of byte and token language models with autoregressive and masked-diffusion objectives.
- [Yeoubi](https://github.com/Fury7425/Yeoubi) (2026, experimental repository). Absorbing-mask diffusion over UTF-8 bytes, four-byte patches and a timestep-conditioned recurrent-depth bidirectional Transformer. Its stated large-scale targets are planning estimates.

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

### Small reference implementations and teaching guides

- [Notes and examples for the material point method](https://nialltl.neocities.org/articles/mpm_guide), Niall T. L. A progression from method intuition to small working programs.
- [nanoGPT](https://github.com/karpathy/nanogpt), Andrej Karpathy. A compact GPT training implementation.
- [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95), Andrej Karpathy. A from-scratch language model.
- [micrograd](https://github.com/karpathy/micrograd), Andrej Karpathy. A scalar autograd engine with a small neural-network API.
