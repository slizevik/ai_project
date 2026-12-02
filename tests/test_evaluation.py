"""Guard against giving the short final batch the same weight as a full batch."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ai_project.evaluation import evaluate_classifier
from ai_project.test_data import prepare_test_dataset
from ai_project.train import _evaluate


class EvaluationTests(unittest.TestCase):
    def test_verified_local_pngs_do_not_require_an_s3_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            path = root / "images/test.png"
            Image.new("RGB", (32, 32)).save(path)
            annotations = root / "test.json"
            annotations.write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "file_name": "images/test.png",
                                "label": 0,
                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            }
                        ]
                    }
                )
            )
            stats = root / "stats.json"
            stats.write_text(json.dumps({"mean": [0.5] * 3, "std": [0.2] * 3}))
            artifacts = SimpleNamespace(
                annotations={"test": annotations},
                classes=["cat"],
                stats=stats,
                dataset_root=root / "cache",
            )
            with patch("ai_project.test_data.create_s3_client") as connect:
                dataset = prepare_test_dataset(artifacts, root)
                self.assertEqual(len(dataset), 1)
                connect.assert_not_called()

    def test_short_final_batch_uses_image_weight(self) -> None:
        logits = torch.tensor([[4.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
        labels = torch.tensor([0, 0, 0])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2, shuffle=False)
        result = evaluate_classifier(nn.Identity(), loader, nn.CrossEntropyLoss())
        expected = float(nn.CrossEntropyLoss()(logits, labels))
        self.assertAlmostEqual(result.loss, expected, places=6)
        self.assertGreater(abs(result.loss - result.legacy_batch_mean_loss), 0.5)
        self.assertEqual(result.batch_sizes, [2, 1])
        self.assertEqual(result.accuracy, 2 / 3)
        # The training entry point must use the corrected definition too.
        training_metrics = _evaluate(nn.Identity(), loader, nn.CrossEntropyLoss())
        self.assertAlmostEqual(training_metrics[0], expected, places=6)

    def test_equal_batches_match_legacy_mean(self) -> None:
        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1, 0, 1])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        result = evaluate_classifier(nn.Identity(), loader, nn.CrossEntropyLoss())
        self.assertAlmostEqual(result.loss, result.legacy_batch_mean_loss, places=10)

    def test_empty_dataset_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty dataset"):
            evaluate_classifier(nn.Identity(), [], nn.CrossEntropyLoss())


if __name__ == "__main__":
    unittest.main()
