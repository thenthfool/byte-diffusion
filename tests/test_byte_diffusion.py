import math
import unittest

import torch
from torch import nn

from byte_diffusion import ByteDiffusion, Config, MASK, N_BYTES, corrupt, diffusion_loss, sample


class FixedPrediction(nn.Module):
    """A deterministic distribution concentrated on byte 65 (ASCII 'A')."""

    def forward(self, x):
        logits = torch.full((*x.shape, N_BYTES), -100.0, device=x.device)
        logits[..., 65] = 100.0
        return logits


class ByteDiffusionTest(unittest.TestCase):
    def test_corruption_only_masks(self):
        clean = torch.arange(N_BYTES).repeat(8, 1)
        noisy, t = corrupt(clean, generator=torch.Generator().manual_seed(10))
        self.assertEqual(t.shape, (8, 1))
        self.assertTrue(((t > 0) & (t <= 1)).all())
        self.assertTrue(((clean == noisy) | (noisy == MASK)).all())
        self.assertTrue((noisy == MASK).any())

    def test_loss_only_trains_masked_targets(self):
        clean = torch.tensor([[0, 255, 10, 42]])
        noisy = torch.tensor([[0, MASK, 10, MASK]])
        logits = nn.Parameter(torch.zeros((1, 4, N_BYTES)))
        loss = diffusion_loss(lambda _: logits, clean, noisy, torch.tensor([[0.5]]))
        self.assertAlmostEqual(loss.item(), math.log(N_BYTES), places=5)
        loss.backward()
        self.assertTrue((logits.grad[:, ::2] == 0).all())
        self.assertTrue((logits.grad[:, 1::2] != 0).any())

    def test_both_architectures_support_partial_patches_and_gradients(self):
        for mixer in ("attention", "recurrent"):
            with self.subTest(mixer=mixer):
                model = ByteDiffusion(Config(context=16, patch_size=4, byte_dim=8,
                                             width=16, layers=2, heads=2, mixer=mixer))
                clean = torch.randint(N_BYTES, (2, 7))
                noisy = clean.masked_fill(torch.ones_like(clean, dtype=torch.bool), MASK)
                logits = model(noisy)
                self.assertEqual(logits.shape, (2, 7, N_BYTES))
                loss = diffusion_loss(model, clean, noisy, torch.ones(2, 1))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_sampler_fills_every_mask_and_preserves_conditioning(self):
        initial = torch.tensor([[0, MASK, MASK, 255, MASK, 10]])
        expected = torch.tensor([[0, 65, 65, 255, 65, 10]])
        for steps in (1, 7, 32):
            with self.subTest(steps=steps):
                result = sample(FixedPrediction(), initial, steps=steps,
                                generator=torch.Generator().manual_seed(0))
                self.assertTrue(torch.equal(result, expected))
                self.assertEqual(initial[0, 1].item(), MASK)

    def test_reverse_schedule_reveals_uniform_fraction_per_step(self):
        fractions = []

        def predict(state):
            fractions.append((state == MASK).float().mean().item())
            return FixedPrediction()(state)

        initial = torch.full((128, 32), MASK)
        sample(predict, initial, steps=4, generator=torch.Generator().manual_seed(1))
        self.assertEqual(len(fractions), 4)
        for actual, expected in zip(fractions, (1.0, 0.75, 0.5, 0.25)):
            self.assertAlmostEqual(actual, expected, delta=0.03)


if __name__ == "__main__":
    unittest.main()
