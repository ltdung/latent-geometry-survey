"""Check validation checkpoint selection and completed-run resumption on CPU."""
from pathlib import Path
import tempfile
import unittest
import torch
from train import fit


class TrainingPolicyTests(unittest.TestCase):
    def test_validation_selects_early_checkpoint_and_resume_restores_it(self):
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        config = {"learning_rate": .1, "batch_size": 4, "gradient_clip_norm": 1.0}
        x = torch.ones(4, 1)
        # Fitting training targets raises the weight, making validation worse.
        with tempfile.TemporaryDirectory(prefix="gls_training_check_") as directory:
            result = fit(model, x, x, Path(directory), config,
                         train_y=x, val_y=torch.zeros_like(x), seed=11, epochs=4)
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(result["epochs_executed"], 4)
            self.assertAlmostEqual(float(model.weight), .1, places=5)
            with torch.no_grad():
                model.weight.fill_(9)
            resumed = fit(model, x, x, Path(directory), config,
                          train_y=x, val_y=torch.zeros_like(x), seed=11, epochs=4)
            self.assertEqual(resumed["checkpoint_sha256"], result["checkpoint_sha256"])
            self.assertAlmostEqual(float(model.weight), .1, places=5)


if __name__ == "__main__":
    unittest.main()
