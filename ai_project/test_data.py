"""Resolve checksum-verified test images without downloading train and validation PNGs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from loguru import logger

from ai_project.s3 import create_s3_client
from ai_project.serving_artifacts import (
    ServingArtifacts,
    cached_download,
    read_mapping,
    relative_key,
    sha256,
)
from ai_project.torch_data import CifarImageDataset


def prepare_test_dataset(
    artifacts: ServingArtifacts, local_root: Path | None = None, workers: int = 16
) -> CifarImageDataset:
    records = read_mapping(artifacts.annotations["test"])["images"]
    if not records or workers < 1:
        raise ValueError("Test images and positive download worker count are required")
    for record in records:
        name = relative_key(record["file_name"])
        if not name.startswith("images/") or not 0 <= int(record["label"]) < len(
            artifacts.classes
        ):
            raise ValueError("Invalid image path or label in test annotations")

    def valid(root: Path, record: dict[str, object]) -> bool:
        path = root / str(record["file_name"])
        return path.is_file() and sha256(path) == record["sha256"]

    use_local = local_root is not None and all(valid(local_root, r) for r in records)
    root = local_root if use_local and local_root is not None else artifacts.dataset_root
    if not use_local:
        client = create_s3_client()
        # cached_download maps a complete S3 prefix under the cache base.
        cache_base = artifacts.dataset_root
        for _ in (artifacts.bucket + "/" + artifacts.data_prefix).split("/"):
            cache_base = cache_base.parent

        def fetch(record: dict[str, object]) -> None:
            if valid(root, record):
                return
            key = artifacts.data_prefix + "/" + str(record["file_name"])
            path = cached_download(client, artifacts.bucket, key, cache_base)
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Test image checksum mismatch: {key}")

        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(fetch, records))
    logger.info("Verified {} test PNGs in {}", len(records), root)
    stats = read_mapping(artifacts.stats)
    return CifarImageDataset(root, artifacts.annotations["test"], stats["mean"], stats["std"])
