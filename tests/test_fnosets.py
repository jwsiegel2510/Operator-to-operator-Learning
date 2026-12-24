import unittest

import torch

from models import FNOSets
from utils.darcy_losses import relative_h1, relative_l2


class TestFNOSets(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.model = FNOSets(n_modes=(4, 4), hidden_channels=4, encoder_layers=1, decoder_layers=1)
        self.f = torch.randn(2, 3, 1, 6, 8)
        self.u = torch.randn_like(self.f)
        self.query = torch.randn(2, 1, 6, 8)

    @torch.no_grad()
    def test_set_invariance_and_batch_independence(self):
        self.model.eval()
        output = self.model(self.f, self.u, self.query)
        self.assertEqual(output.shape, self.query.shape)
        permuted = self.model(self.f.flip(1), self.u.flip(1), self.query)
        torch.testing.assert_close(output, permuted)
        single = self.model(self.f[:1], self.u[:1], self.query[:1])
        torch.testing.assert_close(output[:1], single)
        repeated = self.model(self.f[:, :1].expand_as(self.f), self.u[:, :1].expand_as(self.u),
                              self.query)
        torch.testing.assert_close(self.model(self.f[:, :1], self.u[:, :1], self.query), repeated)

    def test_backpropagation_and_checkpoint(self):
        prediction = self.model(self.f, self.u, self.query)
        relative_h1(prediction, torch.randn_like(prediction)).backward()
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        restored = FNOSets(n_modes=(4, 4), hidden_channels=4, encoder_layers=1, decoder_layers=1)
        restored.load_state_dict(self.model.state_dict())
        torch.testing.assert_close(restored(self.f, self.u, self.query), prediction)

    @torch.no_grad()
    def test_normalization_matches_manually_standardized_forward(self):
        normalized = FNOSets(n_modes=(4, 4), hidden_channels=4, encoder_layers=1, decoder_layers=1,
                             normalization={"f": {"mean": [1.0], "std": [2.0]},
                                            "u": {"mean": [-3.0], "std": [0.5]}})
        normalized.load_state_dict(self.model.state_dict())
        expected = self.model((self.f - 1) / 2, (self.u + 3) / 0.5, (self.query - 1) / 2)
        torch.testing.assert_close(normalized(self.f, self.u, self.query), expected * 0.5 - 3)

    def test_invalid_context(self):
        with self.assertRaises(ValueError):
            self.model(self.f[:, :0], self.u[:, :0], self.query)
        with self.assertRaises(ValueError):
            self.model(self.f, self.u[:, :2], self.query)

    def test_both_losses_average_relative_errors_per_sample(self):
        target = torch.randn_like(self.query)
        prediction = target.clone()
        prediction[0] *= 3
        for loss in (relative_l2, relative_h1):
            torch.testing.assert_close(loss(prediction, target), torch.tensor(1.0))

    def test_h1_matches_zero_boundary_finite_differences(self):
        # Two interior rows and three columns, with physical spacings 1/3 and 1/4.
        target = torch.ones(1, 1, 2, 3)
        prediction = target.clone()
        prediction[0, 0, 0, 0] += 1

        def norm(field):
            padded = torch.nn.functional.pad(field, (1, 1, 1, 1))
            total = padded.square().sum()
            for axis, spacing in [(-2, 1/3), (-1, 1/4)]:
                x = padded.movedim(axis, 0)
                left = (-11*x[0] + 18*x[1] - 9*x[2] + 2*x[3]) / (6*spacing)
                right = (11*x[-1] - 18*x[-2] + 9*x[-3] - 2*x[-4]) / (6*spacing)
                center = (x[2:] - x[:-2]) / (2*spacing)
                total += left.square().sum() + right.square().sum() + center.square().sum()
            return total.sqrt()

        expected = norm(prediction - target) / norm(target)
        torch.testing.assert_close(relative_h1(prediction, target), expected)
