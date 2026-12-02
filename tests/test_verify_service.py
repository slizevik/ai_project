"""Exercise the full HTTP path, loss conventions and verification failure modes."""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from typer.testing import CliRunner

from ai_project.serving_artifacts import sha256
from ai_project.verify_service import (
    app,
    checked_reference,
    collect_predictions,
    compare_metrics,
    prediction_values,
    service_metrics,
    verify_service,
)


class VerificationTests(unittest.TestCase):
    def test_request_failure_stops_further_uploads_without_hiding_unprocessed_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [{"file_name": f"{i}.png", "label": 0} for i in range(3)]
            for record in records:
                (root / record["file_name"]).write_bytes(b"png")
            uploaded = []

            def handle(request: httpx.Request) -> httpx.Response:
                uploaded.append(request.url.path)
                return httpx.Response(503)

            async def run() -> tuple:
                async with httpx.AsyncClient(
                    base_url="http://wrapper/", transport=httpx.MockTransport(handle)
                ) as client:
                    return await collect_predictions(client, root, records, ["cat"], "cnn", "1", 1)

            losses, predictions, errors, failed = asyncio.run(run())
            self.assertEqual(uploaded, ["/predict"])
            self.assertEqual(failed, 1)
            self.assertEqual(len(errors), 1)
            self.assertTrue(all(math.isnan(value) for value in losses))
            self.assertEqual(predictions, [-1, -1, -1])

    def test_every_original_file_is_uploaded_and_annotation_order_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [{"file_name": f"{i}.png", "label": 0} for i in range(3)]
            probabilities = [0.8, 0.6, 0.1]
            for i in range(3):
                (root / f"{i}.png").write_bytes(f"original-{i}".encode())
            uploads = []

            async def handle(request: httpx.Request) -> httpx.Response:
                self.assertEqual(str(request.url), "http://wrapper/predict")
                self.assertEqual(request.method, "POST")
                content = await request.aread()
                index = next(i for i in range(3) if f"original-{i}".encode() in content)
                uploads.append(index)
                await asyncio.sleep(0.001 * (3 - index))
                probability = probabilities[index]
                predicted = 0 if probability > 0.5 else 1
                return httpx.Response(
                    200,
                    json={
                        "class_id": predicted,
                        "class_name": ["cat", "dog"][predicted],
                        "probabilities": [probability, 1 - probability],
                        "model_name": "cnn",
                        "model_version": "1",
                    },
                )

            async def run() -> tuple:
                async with httpx.AsyncClient(
                    base_url="http://wrapper/", transport=httpx.MockTransport(handle)
                ) as client:
                    return await collect_predictions(
                        client, root, records, ["cat", "dog"], "cnn", "1", 2
                    )

            losses, predictions, errors, failed = asyncio.run(run())
            self.assertEqual(sorted(uploads), [0, 1, 2])
            self.assertEqual(predictions, [0, 0, 1])
            self.assertEqual((errors, failed), ([], 0))
            metrics = service_metrics(losses, [0, 0, 0], predictions, batch_size=2)
            self.assertAlmostEqual(metrics["test_loss"], -sum(map(math.log, probabilities)) / 3)
            expected_legacy = ((-math.log(0.8) - math.log(0.6)) / 2 - math.log(0.1)) / 2
            self.assertAlmostEqual(metrics["legacy_batch_mean_test_loss"], expected_legacy)
            self.assertEqual(metrics["test_accuracy"], 2 / 3)
            self.assertAlmostEqual(metrics["test_macro_f1"], 0.4)

    def test_invalid_predictions_and_partial_results_cannot_pass(self) -> None:
        valid = {
            "class_id": 0,
            "class_name": "cat",
            "probabilities": [0.8, 0.2],
            "model_name": "cnn",
            "model_version": "1",
        }
        for update in (
            {"probabilities": [math.nan, 0.2]},
            {"probabilities": [0.8]},
            {"probabilities": [0.8, 0.5]},
            {"class_id": 1},
            {"model_version": "2"},
            {"class_name": "dog"},
            {"probabilities": [0.0, 1.0], "class_id": 1, "class_name": "dog"},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                prediction_values({**valid, **update}, ["cat", "dog"], "cnn", "1", 0)
        with self.assertRaisesRegex(ValueError, "one valid HTTP prediction"):
            service_metrics([0.1, math.nan], [0, 1], [0, -1], 2)

    def test_original_and_corrected_loss_must_both_match(self) -> None:
        actual = {
            "test_loss": 2.0,
            "test_accuracy": 0.8,
            "test_macro_f1": 0.7,
            "legacy_batch_mean_test_loss": 3.0,
        }
        original = {"test_loss": 3.0, "test_accuracy": 0.8, "test_macro_f1": 0.7}
        corrected = {**original, "test_loss": 2.0}
        tolerances = {"loss": 1e-4, "accuracy": 1e-4, "macro_f1": 1e-4}
        self.assertTrue(
            all(r["passed"] for r in compare_metrics(actual, original, corrected, tolerances))
        )
        bad = {**actual, "test_loss": 2.01}
        self.assertFalse(compare_metrics(bad, original, corrected, tolerances)[0]["passed"])
        bad = {**actual, "legacy_batch_mean_test_loss": 3.01}
        self.assertFalse(compare_metrics(bad, original, corrected, tolerances)[-1]["passed"])

    def test_http_failure_writes_a_failed_report_and_cli_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "test.png"
            image.write_bytes(b"png")
            config = root / "serving.json"
            report_path = root / "result.json"
            training = root / "config.json"
            metrics = root / "metrics.json"
            training.write_text(json.dumps({"train": {"batch_size": 2}}))
            metrics.write_text("{}")
            config.write_text(
                json.dumps(
                    {
                        "verify": {
                            "split": "test",
                            "annotation_file": "annotations/test.json",
                            "request_timeout_seconds": 1,
                            "tolerances": {"loss": 1e-4, "accuracy": 1e-4, "macro_f1": 1e-4},
                        },
                        "reference": {"download_workers": 1, "report_file": str(config)},
                        "api": {"url": "http://wrapper"},
                        "triton": {"model_name": "cnn", "model_version": "1"},
                    }
                )
            )
            dataset = SimpleNamespace(root=root, records=[{"file_name": "test.png", "label": 0}])

            # Special methods are resolved on the type, not on the instance.
            class Dataset:
                root = dataset.root
                records = dataset.records

                def __len__(self) -> int:
                    return len(self.records)

            artifacts = SimpleNamespace(metrics=metrics, training_config=training, classes=["cat"])

            def handle(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/health":
                    return httpx.Response(
                        200, json={"status": "ok", "model_name": "cnn", "model_version": "1"}
                    )
                return httpx.Response(503, json={"detail": "Triton is unavailable"})

            real_client = httpx.AsyncClient
            reference = {"source": {}, "corrected_test_metrics": {}}
            with (
                patch("ai_project.verify_service.load_serving_artifacts", return_value=artifacts),
                patch("ai_project.verify_service.prepare_test_dataset", return_value=Dataset()),
                patch("ai_project.verify_service.checked_reference", return_value=reference),
                patch(
                    "ai_project.verify_service.httpx.AsyncClient",
                    side_effect=lambda **kw: real_client(
                        **kw, transport=httpx.MockTransport(handle)
                    ),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "incomplete test"):
                    verify_service(config, report_path=report_path)
                report = json.loads(report_path.read_text())
                self.assertFalse(report["passed"])
                self.assertEqual(report["successful_predictions"], 0)
                self.assertEqual(report["failed_predictions"], 1)
                self.assertIn("503", report["error_examples"][0]["error"])
                result = CliRunner().invoke(app, [str(config), "--report", str(report_path)])
                self.assertEqual(result.exit_code, 1)

    def test_reference_from_another_version_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "reference.json"
            metrics = root / "metrics.json"
            stats = root / "stats.json"
            annotations = root / "test.json"
            for item in (metrics, stats, annotations):
                item.write_text("{}")
            artifacts = SimpleNamespace(
                bucket="bucket",
                model_prefix="models/run",
                data_prefix="processed/v1",
                checkpoint_sha256="checkpoint-hash",
                metrics=metrics,
                stats=stats,
                annotations={"test": annotations},
            )
            reference = {
                "source": {
                    "bucket": "bucket",
                    "model_prefix": "models/run",
                    "data_version": "processed/v1",
                    "checkpoint_sha256": "checkpoint-hash",
                    "metrics_sha256": sha256(metrics),
                    "stats_sha256": sha256(stats),
                    "test_annotations_sha256": sha256(annotations),
                },
                "legacy_reproduction_passed": True,
                "test_sample_count": 10000,
                "batch_size": 64,
                "original_training_metrics": {},
            }
            path.write_text(json.dumps(reference))
            checked_reference(path, artifacts, 10000, 64)
            stats.write_text('{"mean": [0, 0, 0]}')
            with self.assertRaisesRegex(ValueError, "does not match"):
                checked_reference(path, artifacts, 10000, 64)


if __name__ == "__main__":
    unittest.main()
