"""Masked diffusion on bytes, with a hierarchical denoising network."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

N_BYTES = 256
MASK = N_BYTES  # An extra input symbol. It is never a predicted byte.

__all__ = ["N_BYTES", "MASK", "corrupt", "diffusion_loss", "sample", "Config", "ByteDiffusion"]


def _random_ranks(x, generator):
    """Assign each position a unique, uniformly shuffled rank in its row."""
    return torch.stack([
        torch.randperm(x.shape[1], device=x.device, generator=generator)
        for _ in range(x.shape[0])
    ])


def corrupt(clean, generator=None):
    """Choose a uniform nonempty mask size, then a uniform set of that size."""
    batch, length = clean.shape
    count = torch.randint(1, length + 1, (batch, 1), device=clean.device, generator=generator)
    return clean.masked_fill(_random_ranks(clean, generator) < count, MASK)


def diffusion_loss(model, clean, noisy):
    """Average the cross-entropy over masked bytes, then over examples.

    With corrupt(), this estimates the time-independent absorbing-diffusion
    negative ELBO per byte. The continuous noise level integrates out exactly.
    Examples with zero masks contribute zero loss.
    """
    masked = noisy == MASK
    nll = F.cross_entropy(model(noisy).transpose(1, 2), clean, reduction="none")
    return ((nll * masked).sum(dim=1) / masked.sum(dim=1).clamp_min(1)).mean()


@torch.no_grad()
def sample(model, initial, steps=None, temperature=1.0, generator=None):
    """Reveal unknown bytes while preserving every supplied byte.

    With steps=None, reveal one byte at a time in a uniform random order.
    With an integer steps, assign independent uniform reveal times to bytes;
    simultaneous reveals approximate their joint conditional distribution.
    """
    if temperature <= 0 or (steps is not None and steps < 1):
        raise ValueError("Expected positive steps and temperature.")
    state = initial.clone()
    if steps is None:
        steps = state.shape[1]
        reveal_at = _random_ranks(state, generator)
    else:
        reveal_at = torch.randint(steps, state.shape, device=state.device, generator=generator)

    for step in range(steps):
        reveal = (state == MASK) & (reveal_at == step)
        if reveal.any():
            logits = model(state)[reveal] / temperature
            state[reveal] = torch.multinomial(logits.softmax(dim=-1), 1,
                                              generator=generator).squeeze(-1)
    return state


@dataclass(frozen=True)
class Config:
    context: int = 128
    patch_size: int = 4
    byte_dim: int = 32
    width: int = 128
    layers: int = 3
    heads: int = 4
    mixer: str = "attention"  # or "recurrent"

    def __post_init__(self):
        if min(self.context, self.patch_size, self.byte_dim,
               self.width, self.layers, self.heads) <= 0:
            raise ValueError("Model dimensions must be positive.")
        if self.context % self.patch_size:
            raise ValueError("Context must be divisible by patch_size.")
        if self.mixer not in ("attention", "recurrent"):
            raise ValueError("Mixer must be attention or recurrent.")
        if self.byte_dim % self.heads or (self.mixer == "attention" and self.width % self.heads):
            raise ValueError("Attention widths must be divisible by heads.")
        if self.mixer == "recurrent" and self.width % 2:
            raise ValueError("The bidirectional GRU requires an even width.")


def _attention_block(width, heads):
    return nn.TransformerEncoderLayer(
        d_model=width, nhead=heads, dim_feedforward=4 * width,
        dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
    )


class ByteDiffusion(nn.Module):
    """Local byte encoder -> patch mixer -> local byte decoder.

    Both local and global networks are bidirectional. The corrupted byte
    sequence is the entire input to the denoiser.
    """

    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(N_BYTES + 1, config.byte_dim)
        self.byte_pos = nn.Embedding(config.patch_size, config.byte_dim)
        self.encode = _attention_block(config.byte_dim, config.heads)
        self.pack = nn.Linear(config.patch_size * config.byte_dim, config.width)

        self.patch_pos = nn.Embedding(config.context // config.patch_size, config.width)
        if config.mixer == "attention":
            self.mix = nn.Sequential(*(_attention_block(config.width, config.heads)
                                       for _ in range(config.layers)))
        else:
            self.mix = nn.GRU(config.width, config.width // 2, config.layers,
                              batch_first=True, bidirectional=True)
        self.patch_norm = nn.LayerNorm(config.width)

        self.unpack = nn.Linear(config.width, config.patch_size * config.byte_dim)
        self.decode = _attention_block(config.byte_dim, config.heads)
        self.head = nn.Sequential(nn.LayerNorm(config.byte_dim),
                                  nn.Linear(config.byte_dim, N_BYTES))

    def forward(self, noisy):
        """[batch, bytes] integer IDs -> [batch, bytes, 256] logits."""
        config = self.config
        batch, length = noisy.shape
        if not 0 < length <= config.context:
            raise ValueError(f"Expected 1 to {config.context} bytes, got {length}.")

        # A partial final patch is padded with unknown bytes, then cropped.
        noisy = F.pad(noisy, (0, (-length) % config.patch_size), value=MASK)
        patches = noisy.shape[1] // config.patch_size
        local = self.embed(noisy).reshape(batch * patches, config.patch_size, config.byte_dim)
        local = self.encode(local + self.byte_pos.weight)

        # The expensive computation works on one vector per patch.
        latent = self.pack(local.reshape(batch, patches, -1))
        latent = latent + self.patch_pos.weight[:patches]
        if config.mixer == "recurrent":
            latent = latent + self.mix(latent)[0]
        else:
            latent = self.mix(latent)

        # Give each byte both its local input and the contextual patch latent.
        context = self.unpack(self.patch_norm(latent)).reshape_as(local)
        logits = self.head(self.decode(local + context))
        return logits.reshape(batch, -1, N_BYTES)[:, :length]
