"""CPU checks for shape, trainability, bottleneck isolation, and model budgets.

Run directly with ``python test_models.py`` or through unittest discovery.
No dataset access and no performance/training claims are involved.
"""
import json
import unittest

import torch
from torch import nn

try:
    from .models import build_model, build_forecast_head, parameter_counts
except ImportError:
    from models import build_model, build_forecast_head, parameter_counts


class TestAutoencoders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(123)

    @staticmethod
    def sample(dataset):
        return torch.rand(2, 1, 28, 28) if dataset == "mnist" else torch.randn(2, 96, 7)

    def test_shapes_and_finite_backward_all_models(self):
        for dataset in ["mnist", "etth1"]:
            for architecture in ["mlp", "cnn", "transformer"]:
                for dim in [8, 32]:
                    with self.subTest(dataset=dataset, architecture=architecture, dim=dim):
                        model = build_model(dataset, architecture, dim).cpu()
                        x = self.sample(dataset)
                        code = model.encode(x)
                        reconstruction = model.decode(code)
                        self.assertEqual(tuple(code.shape), (2, dim))
                        self.assertEqual(reconstruction.shape, x.shape)
                        torch.testing.assert_close(model(x), reconstruction)
                        self.assertTrue(torch.isfinite(reconstruction).all())
                        if dataset == "mnist":
                            self.assertTrue(((reconstruction >= 0) & (reconstruction <= 1)).all())
                        loss = (reconstruction - x).square().mean()
                        loss.backward()
                        for name, parameter in model.named_parameters():
                            self.assertIsNotNone(parameter.grad, name)
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.encoder.parameters()), 0)
                        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.decoder.parameters()), 0)

    def test_decoder_depends_only_on_fixed_code(self):
        for dataset in ["mnist", "etth1"]:
            for architecture in ["mlp", "cnn", "transformer"]:
                with self.subTest(dataset=dataset, architecture=architecture):
                    model = build_model(dataset, architecture, 8).eval()
                    fixed_code = torch.randn(2, 8)
                    with torch.no_grad():
                        expected = model.decode(fixed_code).clone()
                        model(self.sample(dataset))  # No cached input may bypass z.
                        for parameter in model.encoder.parameters():
                            parameter.add_(0.25)
                        actual = model.decode(fixed_code)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    encoder_ids = {id(p) for p in model.encoder.parameters()}
                    decoder_ids = {id(p) for p in model.decoder.parameters()}
                    self.assertFalse(encoder_ids & decoder_ids)

    def test_parameter_budgets_and_common_decoder(self):
        expected = {
            "mnist": {
                8: {"mlp": 71900, "cnn": 72408, "transformer": 71816},
                32: {"mlp": 73460, "cnn": 75120, "transformer": 73376},
            },
            "etth1": {
                8: {"mlp": 71336, "cnn": 71208, "transformer": 71368},
                32: {"mlp": 72896, "cnn": 75072, "transformer": 72928},
            },
        }
        for dataset in ["mnist", "etth1"]:
            for dim in [8, 32]:
                models = {a: build_model(dataset, a, dim) for a in ["mlp", "cnn", "transformer"]}
                counts = {a: parameter_counts(m) for a, m in models.items()}
                reference = counts["transformer"]["encoder"]
                decoder_shapes = [tuple(p.shape) for p in models["transformer"].decoder.parameters()]
                for architecture, model in models.items():
                    with self.subTest(dataset=dataset, dim=dim, architecture=architecture):
                        count = counts[architecture]
                        self.assertEqual(count["encoder"], expected[dataset][dim][architecture])
                        self.assertLessEqual(abs(count["encoder"] / reference - 1), 0.10)
                        self.assertEqual(count["total"], count["encoder"] + count["decoder"])
                        self.assertEqual([tuple(p.shape) for p in model.decoder.parameters()], decoder_shapes)
                        self.assertEqual(model.config["parameter_counts"], count)
                        self.assertEqual(json.loads(json.dumps(model.config))["latent_dim"], dim)

    def test_transformer_patch_order_and_specification(self):
        image_model = build_model("mnist", "transformer", 8)
        image = torch.arange(784, dtype=torch.float32).reshape(1, 1, 28, 28)
        patches = image_model.encoder.patchify(image)
        self.assertEqual(tuple(patches.shape), (1, 49, 16))
        for row in range(7):
            for col in range(7):
                expected = image[0, 0, row * 4:(row + 1) * 4, col * 4:(col + 1) * 4].reshape(16)
                torch.testing.assert_close(patches[0, row * 7 + col], expected)
        series_model = build_model("etth1", "transformer", 8)
        series = torch.arange(672, dtype=torch.float32).reshape(1, 96, 7)
        patches = series_model.encoder.patchify(series)
        self.assertEqual(tuple(patches.shape), (1, 16, 42))
        for token in range(16):
            torch.testing.assert_close(patches[0, token], series[0, token * 6:(token + 1) * 6].reshape(42))
        for model in [image_model, series_model]:
            self.assertEqual(len(model.encoder.blocks), 2)
            self.assertEqual(tuple(model.encoder.position_embeddings.shape), (1, model.encoder.token_count, 64))
            for block in model.encoder.blocks:
                self.assertTrue(block.norm_first)
                self.assertEqual(block.self_attn.num_heads, 4)
                self.assertEqual(block.self_attn.dropout, 0)
                self.assertEqual(block.linear1.out_features, 128)
            self.assertFalse(torch.equal(model.encoder.blocks[0].linear1.weight, model.encoder.blocks[1].linear1.weight))
            for module in model.modules():
                if isinstance(module, nn.Dropout):
                    self.assertEqual(module.p, 0)

    def test_forecast_head_and_reproducible_initialization(self):
        for dim in [8, 32]:
            head = build_forecast_head(dim)
            result = head(torch.randn(2, dim))
            self.assertEqual(tuple(result.shape), (2, 96))
            result.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))
        for architecture in ["mlp", "cnn", "transformer"]:
            torch.manual_seed(51)
            first = build_model("etth1", architecture, 8)
            torch.manual_seed(51)
            second = build_model("etth1", architecture, 8)
            for key in first.state_dict():
                torch.testing.assert_close(first.state_dict()[key], second.state_dict()[key], rtol=0, atol=0)

    def test_reject_invalid_shapes_and_names(self):
        with self.assertRaises(ValueError):
            build_model("unknown", "mlp", 8)
        with self.assertRaises(ValueError):
            build_model("mnist", "unknown", 8)
        for dim in [0, -1, 2.5, True]:
            with self.assertRaises(ValueError):
                build_model("mnist", "mlp", dim)
        for architecture in ["mlp", "cnn", "transformer"]:
            model = build_model("etth1", architecture, 8)
            with self.assertRaises(ValueError):
                model.encode(torch.zeros(2, 7, 96))
            with self.assertRaises(ValueError):
                model.decode(torch.zeros(2, 16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
