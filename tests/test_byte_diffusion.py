import math
import unittest
from itertools import combinations, permutations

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
        noisy = corrupt(clean, generator=torch.Generator().manual_seed(10))
        self.assertTrue(((clean == noisy) | (noisy == MASK)).all())
        self.assertTrue((noisy == MASK).any(dim=1).all())

    def test_corruption_draws_uniform_nonempty_mask_sizes(self):
        clean = torch.zeros((4096, 4), dtype=torch.long)
        noisy = corrupt(clean, generator=torch.Generator().manual_seed(1))
        counts = (noisy == MASK).sum(dim=1)
        fractions = torch.bincount(counts, minlength=5).float() / clean.shape[0]
        self.assertEqual(fractions[0].item(), 0.0)
        self.assertTrue(((fractions[1:] - 0.25).abs() < 0.04).all())

    def test_loss_only_trains_masked_targets(self):
        clean = torch.tensor([[0, 255, 10, 42]])
        noisy = torch.tensor([[0, MASK, 10, MASK]])
        logits = nn.Parameter(torch.zeros((1, 4, N_BYTES)))
        loss = diffusion_loss(lambda _: logits, clean, noisy)
        self.assertAlmostEqual(loss.item(), math.log(N_BYTES), places=5)
        loss.backward()
        self.assertTrue((logits.grad[:, ::2] == 0).all())
        self.assertTrue((logits.grad[:, 1::2] != 0).any())

    def test_both_architectures_support_partial_patches_and_gradients(self):
        for mixer in ("attention", "recurrent"):
            for aggregation in ("dyadic", "flat"):
                with self.subTest(mixer=mixer, aggregation=aggregation):
                    model = ByteDiffusion(Config(context=16, patch_size=4, byte_dim=8,
                                                 width=16, layers=2, heads=2, mixer=mixer,
                                                 aggregation=aggregation))
                    clean = torch.randint(N_BYTES, (2, 7))
                    noisy = torch.full_like(clean, MASK)
                    logits = model(noisy)
                    self.assertEqual(logits.shape, (2, 7, N_BYTES))
                    loss = diffusion_loss(model, clean, noisy)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.parameters()))

    def test_dyadic_levels_halve_then_double(self):
        model = ByteDiffusion(Config(context=32, patch_size=8, byte_dim=8,
                                     width=16, layers=1, heads=2))
        merged, expanded = [], []
        for layer in model.merge:
            layer.register_forward_hook(lambda _, inputs, output: merged.append(output.shape))
        for layer in model.expand:
            layer.register_forward_pre_hook(lambda _, inputs: expanded.append(inputs[0].shape))

        # Three patches per example, including a partial final patch.
        logits = model(torch.full((2, 17), MASK))
        self.assertEqual(logits.shape, (2, 17, N_BYTES))
        self.assertEqual(merged, [(6, 4, 8), (6, 2, 8)])
        self.assertEqual(expanded, [(6, 2, 8), (6, 4, 8)])

    def test_dyadic_encoding_is_local_before_global_mixing(self):
        model = ByteDiffusion(Config(context=16, patch_size=8, byte_dim=8,
                                     width=16, layers=1, heads=2)).eval()
        representations = []
        for layer in (*model.merge, model.pack):
            layer.register_forward_hook(
                lambda _, inputs, output: representations.append(output.flatten(0, 1)))

        before = torch.full((1, 16), MASK)
        after = before.clone()
        after[0, 0] = 65
        with torch.no_grad():
            model(before)
            model(after)

        # One changed byte affects only its ancestors before the global mixer.
        for original, changed in zip(representations[:3], representations[3:]):
            self.assertFalse(torch.equal(original[0], changed[0]))
            torch.testing.assert_close(original[1:], changed[1:])

    def test_patch_size_one_and_non_power_of_two(self):
        with self.assertRaises(ValueError):
            Config(context=12, patch_size=3)
        for patch_size, aggregation in ((1, "dyadic"), (3, "flat")):
            model = ByteDiffusion(Config(context=12, patch_size=patch_size, byte_dim=8,
                                         width=16, layers=1, heads=2, aggregation=aggregation))
            self.assertEqual(model(torch.full((1, 5), MASK)).shape, (1, 5, N_BYTES))

    def test_sampler_fills_every_mask_and_preserves_conditioning(self):
        initial = torch.tensor([[0, MASK, MASK, 255, MASK, 10]])
        expected = torch.tensor([[0, 65, 65, 255, 65, 10]])
        for steps in (None, 1, 7, 32):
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

    def test_masked_loss_equals_random_order_likelihood(self):
        clean = torch.tensor([[0, 1, 2]])
        length = clean.shape[1]

        def predict(state):
            # A deliberately context-dependent categorical predictor.
            logits = torch.zeros((*state.shape, N_BYTES), dtype=torch.float64)
            visible = state.masked_fill(state == MASK, 0).sum(dim=1, keepdim=True)
            position = torch.arange(length, dtype=torch.float64)
            logits[..., 0] = visible + position / 7
            logits[..., 1] = visible * (position + 1) / 3
            return logits

        # Enumerate the exact expectation of the training estimator.
        masked_loss = 0.0
        for size in range(1, length + 1):
            for hidden in combinations(range(length), size):
                noisy = clean.clone()
                noisy[:, list(hidden)] = MASK
                masked_loss += diffusion_loss(predict, clean, noisy).item() / math.comb(length, size)
        masked_loss /= length

        # Independently compute the average log loss of all generation orders.
        random_order_loss = 0.0
        for order in permutations(range(length)):
            noisy = torch.full_like(clean, MASK)
            for index in order:
                log_probs = predict(noisy).log_softmax(dim=-1)
                random_order_loss -= log_probs[0, index, clean[0, index]].item()
                noisy[0, index] = clean[0, index]
        random_order_loss /= math.factorial(length) * length
        self.assertAlmostEqual(masked_loss, random_order_loss, places=10)

    def test_sequential_reveal_preserves_joint_dependencies(self):
        """A distribution supported on AA and BB has ambiguous marginals."""
        def oracle(state):
            logits = torch.full((*state.shape, N_BYTES), -torch.inf)
            for byte in (65, 66):
                compatible = ((state == MASK) | (state == byte)).all(dim=1, keepdim=True)
                logits[..., byte] = torch.where(compatible, 0.0, -torch.inf)
            return logits

        initial = torch.full((512, 2), MASK)
        sequential = sample(oracle, initial, generator=torch.Generator().manual_seed(1))
        parallel = sample(oracle, initial, steps=1, generator=torch.Generator().manual_seed(1))
        self.assertTrue((sequential[:, 0] == sequential[:, 1]).all())
        validity = (parallel[:, 0] == parallel[:, 1]).float().mean().item()
        self.assertAlmostEqual(validity, 0.5, delta=0.1)


if __name__ == "__main__":
    unittest.main()
