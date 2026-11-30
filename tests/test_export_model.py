"""Exercise ONNX export and failure-before-publication using a small CPU CNN."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from ai_project.config import PROJ_ROOT
from ai_project.export_model import export_repository, validate_settings
from ai_project.modeling.networks import build_model
from ai_project.serving_artifacts import ServingArtifacts, read_mapping, sha256


class ExportTests(unittest.TestCase):
    def prepare(self, root: Path) -> tuple[Path, ServingArtifacts]:
        config = read_mapping(PROJ_ROOT / "configs/serving.yaml")
        config["export"]["model_repository"] = str(root / "repository")
        config["export"]["comparison_batch_sizes"] = [1, 2]
        config["triton"]["max_batch_size"] = 4
        path = root / "serving.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        definition = {"type": "simple_cnn", "params": {"channels": [4, 8], "num_classes": 10}}
        torch.manual_seed(42)
        checkpoint = root / "model.pt"
        torch.save(build_model(definition["type"], definition["params"]).state_dict(), checkpoint)
        metrics = root / "metrics.json"
        metrics.write_text(json.dumps({"git_commit": "unknown"}), encoding="utf-8")
        artifacts = ServingArtifacts(
            bucket="bucket",
            model_prefix="models/experiment/run",
            data_prefix="processed/v1",
            checkpoint=checkpoint,
            training_config=root / "config.yaml",
            metrics=metrics,
            dataset_root=root,
            stats=root / "stats.json",
            annotations={},
            classes=[str(i) for i in range(10)],
            model_definition=definition,
            checkpoint_sha256=sha256(checkpoint),
        )
        return path, artifacts

    def test_export_dynamic_batches_and_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, artifacts = self.prepare(Path(directory))
            root = export_repository(config, artifacts)
            self.assertTrue((root / "1/model.onnx").is_file())
            text = (root / "config.pbtxt").read_text()
            self.assertIn('backend: "onnxruntime"', text)
            self.assertIn("dynamic_batching", text)
            self.assertIn("KIND_CPU", text)
            metadata = read_mapping(root / "export_metadata.json")
            self.assertEqual([item["batch_size"] for item in metadata["comparisons"]], [1, 2, 4])
            self.assertEqual(metadata["checkpoint_sha256"], artifacts.checkpoint_sha256)
            self.assertEqual(metadata["training_git_commit"], "unknown")

    def test_failed_comparison_preserves_existing_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, artifacts = self.prepare(Path(directory))
            root = Path(directory) / "repository/cifar_cnn/1"
            root.mkdir(parents=True)
            (root / "model.onnx").write_bytes(b"previous-export")
            with (
                patch(
                    "ai_project.export_model.np.testing.assert_allclose",
                    side_effect=AssertionError("Logits mismatch"),
                ),
                self.assertRaisesRegex(AssertionError, "Logits mismatch"),
            ):
                export_repository(config, artifacts)
            self.assertEqual((root / "model.onnx").read_bytes(), b"previous-export")

    def test_rejects_static_batch(self) -> None:
        config = read_mapping(PROJ_ROOT / "configs/serving.yaml")
        config["export"]["dynamic_batch"] = False
        with self.assertRaisesRegex(ValueError, "dynamic batch"):
            validate_settings(config)


if __name__ == "__main__":
    unittest.main()
