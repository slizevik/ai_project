"""Fetch a serving run and matching dataset metadata into an isolated S3 cache."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from botocore.exceptions import ClientError
from loguru import logger

from ai_project.config import PROJ_ROOT
from ai_project.s3 import create_s3_client

app = typer.Typer(help=__doc__)


def relative_key(value: str) -> str:
    """Validate S3 paths before mapping them onto local filesystem paths."""
    parts = value.split("/")
    if not value or "\\" in value or ":" in value or any(p in {"", ".", ".."} for p in parts):
        raise ValueError(f"Unsafe relative S3 path: {value!r}")
    return value


def read_mapping(path: Path) -> dict[str, Any]:
    content = path.read_text(encoding="utf-8")
    payload = json.loads(content) if path.suffix == ".json" else yaml.safe_load(content)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping: {path}")
    return payload


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cached_download(client: Any, bucket: str, key: str, root: Path) -> Path:
    """Reuse only intact files matching the current remote object's identity."""
    destination = root / relative_key(bucket) / relative_key(key)
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            raise FileNotFoundError(f"Missing serving artifact: s3://{bucket}/{key}") from error
        raise
    identity = {
        "bucket": bucket,
        "key": key,
        "etag": head["ETag"],
        "size": int(head["ContentLength"]),
    }
    receipt_path = destination.with_name(destination.name + ".s3.json")
    if destination.is_file() and receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (
                all(receipt.get(k) == v for k, v in identity.items())
                and destination.stat().st_size == identity["size"]
                and receipt.get("sha256") == sha256(destination)
            ):
                return destination
        except (ValueError, OSError, AttributeError):
            pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading serving artifact: s3://{}/{}", bucket, key)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        client.download_file(bucket, key, str(temporary))
        after = client.head_object(Bucket=bucket, Key=key)
        if after["ETag"] != head["ETag"] or temporary.stat().st_size != identity["size"]:
            raise ValueError(f"Incomplete or changing S3 object: {key}")
        identity["sha256"] = sha256(temporary)
        temporary.replace(destination)
        receipt_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    finally:
        temporary.unlink(missing_ok=True)
    return destination


@dataclass(frozen=True)
class ServingArtifacts:
    """Local files and definitions belonging to one exact run and dataset prefix."""

    bucket: str
    model_prefix: str
    data_prefix: str
    checkpoint: Path
    training_config: Path
    metrics: Path
    dataset_root: Path
    stats: Path
    annotations: dict[str, Path]
    classes: list[str]
    model_definition: dict[str, Any]
    checkpoint_sha256: str


def load_serving_artifacts(config_path: Path, client: Any = None) -> ServingArtifacts:
    """Download metadata only; test images are fetched by later verification steps."""
    config = read_mapping(config_path)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported serving config schema_version")
    source = config["source"]
    cache = config["cache"]
    if cache["layout"] != "bucket_and_prefix":
        raise ValueError("Unsupported cache layout")
    bucket = str(source["bucket"])
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*[a-z0-9]", bucket):
        raise ValueError("Invalid S3 bucket name")
    prefix = relative_key(str(source["model_prefix"]))
    model_cache = PROJ_ROOT / cache["model_root"]
    dataset_cache = PROJ_ROOT / cache["dataset_root"]
    if client is None:
        client = create_s3_client()

    def model_file(field: str) -> Path:
        return cached_download(client, bucket, f"{prefix}/{source[field]}", model_cache)

    metrics_path = model_file("metrics_file")
    training_path = model_file("training_config_file")
    metrics = read_mapping(metrics_path)
    training = read_mapping(training_path)
    data_prefix = relative_key(str(metrics[source["data_version_field"]]))
    if training["data"]["s3_path"].rstrip("/") != data_prefix:
        raise ValueError("Training config and metrics refer to different dataset versions")
    definition = training[source["model_definition_field"]]
    if not isinstance(definition, dict) or "type" not in definition:
        raise ValueError("Missing model definition in the training config")

    def data_file(name: str) -> Path:
        return cached_download(client, bucket, f"{data_prefix}/{name}", dataset_cache)

    manifest = read_mapping(data_file("manifest.json"))
    if manifest["version"] != data_prefix.split("/")[-1]:
        raise ValueError("Manifest and requested dataset version do not match")
    annotations = {
        split: data_file(f"annotations/{split}.json") for split in ("train", "val", "test")
    }
    stats_path = data_file(config["api"]["stats_file"])
    classes_path = data_file(config["api"]["classes_file"])
    dataset_root = dataset_cache / bucket / data_prefix
    metadata = {p.relative_to(dataset_root).as_posix(): p for p in annotations.values()}
    metadata[stats_path.relative_to(dataset_root).as_posix()] = stats_path
    for name, path in metadata.items():
        entries = [entry for entry in manifest["files"] if entry["path"] == name]
        if len(entries) != 1:
            raise ValueError(f"Missing or duplicate manifest entry: {name}")
        if entries[0]["size"] != path.stat().st_size or entries[0]["sha256"] != sha256(path):
            raise ValueError(f"Metadata checksum/size mismatch: {name}")
    classes = read_mapping(classes_path)["classes"]
    if (
        not isinstance(classes, list)
        or not classes
        or not all(isinstance(c, str) for c in classes)
    ):
        raise ValueError("Invalid class names")
    for split, path in annotations.items():
        annotation = read_mapping(path)
        if annotation["classes"] != classes:
            raise ValueError(f"Class mapping mismatch in {split}")
        if len(annotation["images"]) != manifest["counts"][split]:
            raise ValueError(f"Image count mismatch in {split}")
    if definition.get("params", {}).get("num_classes", len(classes)) != len(classes):
        raise ValueError("Model output classes do not match dataset classes")
    stats = read_mapping(stats_path)
    for field in ("mean", "std"):
        values = stats[field]
        if len(values) != 3 or not all(math.isfinite(float(v)) for v in values):
            raise ValueError(f"Invalid channel statistics: {field}")
    if any(float(v) <= 0 for v in stats["std"]):
        raise ValueError("Channel standard deviations must be positive")
    checkpoint = model_file("checkpoint_file")
    return ServingArtifacts(
        bucket,
        prefix,
        data_prefix,
        checkpoint,
        training_path,
        metrics_path,
        dataset_root,
        stats_path,
        annotations,
        classes,
        definition,
        sha256(checkpoint),
    )


@app.command()
def main(
    config: Annotated[Path, typer.Argument(exists=True, readable=True)] = Path(
        "configs/serving.yaml"
    ),
) -> None:
    artifacts = load_serving_artifacts(config)
    typer.echo(f"Model: s3://{artifacts.bucket}/{artifacts.model_prefix}/")
    typer.echo(f"Dataset: s3://{artifacts.bucket}/{artifacts.data_prefix}/")
    typer.echo(f"Checkpoint: {artifacts.checkpoint} (sha256={artifacts.checkpoint_sha256})")
    typer.echo(f"Stats: {artifacts.stats}; classes: {len(artifacts.classes)}")


if __name__ == "__main__":
    app()
