"""Checks for serving cache integrity, version binding and interrupted downloads."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from ai_project.serving_artifacts import cached_download, load_serving_artifacts, relative_key


class FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.downloads = 0
        self.interrupt = False

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        content = self.objects[Key]
        return {"ETag": hashlib.sha256(content).hexdigest(), "ContentLength": len(content)}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.downloads += 1
        if self.interrupt:
            Path(filename).write_bytes(b"partial")
            raise OSError("Simulated interruption")
        Path(filename).write_bytes(self.objects[key])


class CacheTests(unittest.TestCase):
    def test_cache_hit_and_corrupt_file_recovery(self) -> None:
        client = FakeS3({"models/run/model.pt": b"valid-checkpoint"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = cached_download(client, "bucket", "models/run/model.pt", root)
            cached_download(client, "bucket", "models/run/model.pt", root)
            self.assertEqual(client.downloads, 1)
            path.write_bytes(b"wrong-checkpoint")
            cached_download(client, "bucket", "models/run/model.pt", root)
            self.assertEqual(client.downloads, 2)
            self.assertEqual(path.read_bytes(), b"valid-checkpoint")

    def test_versions_are_isolated(self) -> None:
        client = FakeS3({"v1/stats.json": b"v1", "v2/stats.json": b"v2"})
        with tempfile.TemporaryDirectory() as directory:
            first = cached_download(client, "bucket", "v1/stats.json", Path(directory))
            second = cached_download(client, "bucket", "v2/stats.json", Path(directory))
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), b"v1")

    def test_interruption_preserves_existing_file(self) -> None:
        client = FakeS3({"model.pt": b"old-checkpoint"})
        with tempfile.TemporaryDirectory() as directory:
            path = cached_download(client, "bucket", "model.pt", Path(directory))
            client.objects["model.pt"] = b"new-checkpoint"
            client.interrupt = True
            with self.assertRaises(OSError):
                cached_download(client, "bucket", "model.pt", Path(directory))
            self.assertEqual(path.read_bytes(), b"old-checkpoint")

    def test_rejects_unsafe_keys(self) -> None:
        for key in ("../x", "/absolute", "x/../y", "C:/x", "x\\y", "", "x//y"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                relative_key(key)


class ArtifactsTests(unittest.TestCase):
    def prepare(self, root: Path, *, mismatch: bool = False) -> tuple[Path, FakeS3]:
        config = {
            "schema_version": 1,
            "source": {
                "bucket": "bucket",
                "model_prefix": "models/experiment/run",
                "checkpoint_file": "model.pt",
                "training_config_file": "config.yaml",
                "metrics_file": "metrics.json",
                "data_version_field": "data_version",
                "model_definition_field": "model",
            },
            "cache": {
                "layout": "bucket_and_prefix",
                "model_root": str(root / "models"),
                "dataset_root": str(root / "datasets"),
            },
            "api": {"stats_file": "stats.json", "classes_file": "annotations/train.json"},
        }
        config_path = root / "serving.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        data_prefix = "processed/cifar10/v1"
        training = {
            "model": {"type": "simple_cnn", "params": {"num_classes": 2}},
            "data": {"s3_path": "processed/cifar10/v2" if mismatch else data_prefix},
        }
        objects = {
            "models/experiment/run/config.yaml": yaml.safe_dump(training).encode(),
            "models/experiment/run/metrics.json": json.dumps(
                {"data_version": data_prefix}
            ).encode(),
            "models/experiment/run/model.pt": b"checkpoint",
        }
        metadata = {"stats.json": {"mean": [0.5] * 3, "std": [0.2] * 3}}
        for split in ("train", "val", "test"):
            metadata[f"annotations/{split}.json"] = {"classes": ["cat", "dog"], "images": []}
        entries = []
        for name, value in metadata.items():
            content = json.dumps(value).encode()
            objects[f"{data_prefix}/{name}"] = content
            entries.append(
                {"path": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            )
        objects[f"{data_prefix}/manifest.json"] = json.dumps(
            {
                "version": "v1",
                "counts": {"train": 0, "val": 0, "test": 0},
                "files": entries,
            }
        ).encode()
        return config_path, FakeS3(objects)

    def test_complete_metadata_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, client = self.prepare(Path(directory))
            artifacts = load_serving_artifacts(config, client)
            count = client.downloads
            self.assertEqual(artifacts.classes, ["cat", "dog"])
            self.assertEqual(artifacts.data_prefix, "processed/cifar10/v1")
            self.assertEqual(
                artifacts.checkpoint_sha256, hashlib.sha256(b"checkpoint").hexdigest()
            )
            load_serving_artifacts(config, client)
            self.assertEqual(client.downloads, count)

    def test_rejects_mixed_dataset_versions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, client = self.prepare(Path(directory), mismatch=True)
            with self.assertRaisesRegex(ValueError, "different dataset versions"):
                load_serving_artifacts(config, client)

    def test_rejects_manifest_checksum_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, client = self.prepare(Path(directory))
            client.objects["processed/cifar10/v1/stats.json"] = b"{}"
            with self.assertRaisesRegex(ValueError, "checksum/size mismatch"):
                load_serving_artifacts(config, client)


if __name__ == "__main__":
    unittest.main()
