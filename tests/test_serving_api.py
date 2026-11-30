"""Verify preprocessing parity and HTTP behavior without a running S3/Triton."""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from ai_project.config import PROJ_ROOT
from ai_project.serving_api import create_app, load_normalization, preprocess_image
from ai_project.serving_artifacts import read_mapping
from ai_project.torch_data import CifarImageDataset


def image_bytes(format: str = "PNG", size: tuple[int, int] = (32, 32)) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", size, (20, 100, 200)).save(stream, format=format)
    return stream.getvalue()


class FakeTriton:
    def __init__(self) -> None:
        self.ready = True
        self.model_ready = True
        self.error = False
        self.closed = False
        self.loops: set[int] = set()
        self.inferences = 0

    async def is_server_ready(self) -> bool:
        if self.error:
            raise OSError("Triton unavailable")
        return self.ready

    async def is_model_ready(self, name: str, model_version: str) -> bool:
        return self.model_ready

    async def infer(self, *args: object, **kwargs: object) -> SimpleNamespace:
        self.loops.add(id(asyncio.get_running_loop()))
        self.inferences += 1
        await asyncio.sleep(0.002)
        logits = np.zeros((1, 10), dtype=np.float32)
        logits[0, 3] = 4
        return SimpleNamespace(as_numpy=lambda name: logits)

    async def close(self) -> None:
        self.closed = True


class PreprocessingTests(unittest.TestCase):
    def test_exact_parity_with_training_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8)
            image = root / "image.png"
            Image.fromarray(pixels).save(image)
            mean, std = [0.49, 0.48, 0.45], [0.24, 0.23, 0.25]
            stats = root / "stats.json"
            stats.write_text(json.dumps({"mean": mean, "std": std}))
            annotations = root / "test.json"
            annotations.write_text(
                json.dumps({"images": [{"file_name": "image.png", "label": 3}]})
            )
            dataset = CifarImageDataset(root, annotations, mean, std)
            reference, _ = dataset[0]
            actual = preprocess_image(image.read_bytes(), *load_normalization(stats), 16000000)
            np.testing.assert_array_equal(actual[0], reference.numpy())
            self.assertEqual(actual.dtype, np.float32)
            self.assertTrue(actual.flags.c_contiguous)


class APITests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        config = read_mapping(PROJ_ROOT / "configs/serving.yaml")
        self.config = root / "serving.yaml"
        self.config.write_text(yaml.safe_dump(config))
        stats = root / "stats.json"
        stats.write_text(json.dumps({"mean": [0.5] * 3, "std": [0.2] * 3}))
        self.artifacts = SimpleNamespace(stats=stats, classes=[f"class-{i}" for i in range(10)])
        self.triton = FakeTriton()

    def test_health_predict_and_one_reused_client(self) -> None:
        with patch("ai_project.serving_api.load_serving_artifacts", return_value=self.artifacts):
            with patch.dict("os.environ", {"SERVING_STATS_PATH": ""}):
                calls = []

                def factory(**kwargs: object) -> FakeTriton:
                    calls.append(kwargs)
                    return self.triton

                with TestClient(create_app(self.config, factory)) as client:
                    self.assertEqual(client.get("/health").status_code, 200)
                    for format, mime in (("PNG", "image/png"), ("JPEG", "image/jpeg")):
                        response = client.post(
                            "/predict",
                            files={"file": ("image", image_bytes(format, (64, 48)), mime)},
                        )
                        self.assertEqual(response.status_code, 200)
                        payload = response.json()
                        self.assertEqual(payload["class_id"], 3)
                        self.assertEqual(payload["class_name"], "class-3")
                        self.assertEqual(len(payload["probabilities"]), 10)
                        self.assertAlmostEqual(sum(payload["probabilities"]), 1.0)
                        self.assertEqual(payload["model_version"], "1")
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        responses = list(
                            executor.map(
                                lambda _: client.post(
                                    "/predict",
                                    files={"file": ("a.png", image_bytes(), "image/png")},
                                ),
                                range(8),
                            )
                        )
                    self.assertTrue(all(r.status_code == 200 for r in responses))
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(self.triton.loops), 1)
                self.assertTrue(self.triton.closed)

    def test_invalid_uploads_are_client_errors(self) -> None:
        with (
            patch("ai_project.serving_api.load_serving_artifacts", return_value=self.artifacts),
            patch.dict("os.environ", {"SERVING_STATS_PATH": ""}),
        ):
            app = create_app(self.config, lambda **kwargs: self.triton)
            with TestClient(app) as client:
                for content, expected in (
                    (b"", 400),
                    (b"not an image", 400),
                    (image_bytes("GIF"), 415),
                ):
                    response = client.post("/predict", files={"file": ("image", content)})
                    self.assertEqual(response.status_code, expected)
                self.assertEqual(client.post("/predict").status_code, 422)
                app.state.max_upload_bytes = 8
                self.assertEqual(
                    client.post("/predict", files={"file": ("image", image_bytes())}).status_code,
                    413,
                )
                self.assertEqual(self.triton.inferences, 0)

    def test_health_and_prediction_fail_when_triton_unavailable(self) -> None:
        with (
            patch("ai_project.serving_api.load_serving_artifacts", return_value=self.artifacts),
            patch.dict("os.environ", {"SERVING_STATS_PATH": ""}),
        ):
            with TestClient(create_app(self.config, lambda **kwargs: self.triton)) as client:
                self.triton.model_ready = False
                self.assertEqual(client.get("/health").status_code, 503)
                self.triton.error = True
                self.assertEqual(client.get("/health").status_code, 503)
                response = client.post("/predict", files={"file": ("image", image_bytes())})
                self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
