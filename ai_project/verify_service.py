"""Check every test image through the HTTP wrapper against the selected S3 run."""

from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import httpx
import numpy as np
import typer
from sklearn.metrics import accuracy_score, f1_score

from ai_project.config import PROJ_ROOT
from ai_project.export_model import git_provenance
from ai_project.serving_artifacts import (
    ServingArtifacts,
    load_serving_artifacts,
    read_mapping,
    sha256,
)
from ai_project.test_data import prepare_test_dataset

app = typer.Typer(help=__doc__)


def prediction_values(
    payload: Any, classes: list[str], model_name: str, model_version: str, target: int
) -> tuple[float, int]:
    """Reject malformed responses instead of silently counting them as predictions."""
    if not isinstance(payload, dict):
        raise ValueError("Prediction must be a JSON object")
    probabilities = np.asarray(payload.get("probabilities"), dtype=np.float64)
    if (
        probabilities.shape != (len(classes),)
        or not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not math.isclose(float(probabilities.sum()), 1.0, abs_tol=1e-6, rel_tol=0)
    ):
        raise ValueError("Invalid class probabilities")
    predicted = int(probabilities.argmax())
    if (
        type(payload.get("class_id")) is not int
        or payload["class_id"] != predicted
        or payload.get("class_name") != classes[predicted]
        or payload.get("model_name") != model_name
        or payload.get("model_version") != model_version
    ):
        raise ValueError("Prediction class or model identity does not match the selected run")
    probability = float(probabilities[target])
    if probability <= 0:
        raise ValueError("True-class probability is zero; cross-entropy is not finite")
    return -math.log(probability), predicted


async def collect_predictions(
    client: httpx.AsyncClient,
    root: Path,
    records: list[dict[str, Any]],
    classes: list[str],
    model_name: str,
    model_version: str,
    workers: int,
) -> tuple[list[float], list[int], list[dict[str, str]], int]:
    """Use bounded concurrency; preserve annotation order for historical batch loss."""
    losses = [math.nan] * len(records)
    predictions = [-1] * len(records)
    errors: list[dict[str, str]] = []
    completed = 0
    failed = 0
    stop = asyncio.Event()

    async def worker(offset: int) -> None:
        nonlocal completed, failed
        for index in range(offset, len(records), workers):
            if stop.is_set():
                return
            record = records[index]
            path = root / record["file_name"]
            try:
                # Upload original bytes: preprocessing belongs exclusively to the wrapper.
                response = await client.post(
                    "predict", files={"file": (path.name, path.read_bytes(), "image/png")}
                )
                response.raise_for_status()
                losses[index], predictions[index] = prediction_values(
                    response.json(), classes, model_name, model_version, int(record["label"])
                )
            except (httpx.HTTPError, OSError, ValueError, TypeError, KeyError) as error:
                failed += 1
                stop.set()
                if len(errors) < 20:
                    errors.append({"file_name": str(record["file_name"]), "error": str(error)})
            completed += 1
            if completed % 1000 == 0 or completed == len(records):
                typer.echo(f"HTTP test: {completed}/{len(records)}; errors={failed}")

    await asyncio.gather(*(worker(offset) for offset in range(min(workers, len(records)))))
    return losses, predictions, errors, failed


def service_metrics(
    losses: list[float], targets: list[int], predictions: list[int], batch_size: int
) -> dict[str, float]:
    if (
        not targets
        or len(losses) != len(targets)
        or len(predictions) != len(targets)
        or batch_size < 1
        or any(not math.isfinite(value) for value in losses)
        or any(value < 0 for value in predictions)
    ):
        raise ValueError("Metrics require one valid HTTP prediction per test image")
    batch_means = [
        math.fsum(losses[start : start + batch_size]) / len(losses[start : start + batch_size])
        for start in range(0, len(losses), batch_size)
    ]
    return {
        "test_loss": math.fsum(losses) / len(losses),
        "test_accuracy": float(accuracy_score(targets, predictions)),
        "test_macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "legacy_batch_mean_test_loss": math.fsum(batch_means) / len(batch_means),
    }


def checked_reference(
    path: Path, artifacts: ServingArtifacts, sample_count: int, batch_size: int
) -> dict[str, Any]:
    """Bind the separately recorded CPU reference to the current immutable S3 inputs."""
    reference = read_mapping(path)
    expected_source = {
        "bucket": artifacts.bucket,
        "model_prefix": artifacts.model_prefix,
        "data_version": artifacts.data_prefix,
        "checkpoint_sha256": artifacts.checkpoint_sha256,
        "metrics_sha256": sha256(artifacts.metrics),
        "stats_sha256": sha256(artifacts.stats),
        "test_annotations_sha256": sha256(artifacts.annotations["test"]),
    }
    if (
        reference.get("source") != expected_source
        or reference.get("legacy_reproduction_passed") is not True
        or reference.get("test_sample_count") != sample_count
        or reference.get("batch_size") != batch_size
        or reference.get("original_training_metrics") != read_mapping(artifacts.metrics)
    ):
        raise ValueError(
            "CPU reference does not match this run; rerun ai_project.reference_metrics"
        )
    return reference


def compare_metrics(
    actual: dict[str, float],
    original: dict[str, Any],
    corrected: dict[str, Any],
    tolerances: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    for metric in ("loss", "accuracy", "macro_f1"):
        name = f"test_{metric}"
        expected = float(corrected[name] if metric == "loss" else original[name])
        value = actual[name]
        difference = abs(value - expected)
        rows.append(
            {
                "metric": name,
                "original_s3": float(original[name]),
                "reference": expected,
                "service": value,
                "absolute_difference": difference,
                "tolerance": tolerances[metric],
                "passed": math.isfinite(difference) and difference <= tolerances[metric],
            }
        )
    # Compare directly with the unmodified S3 loss using its historical definition too.
    difference = abs(actual["legacy_batch_mean_test_loss"] - float(original["test_loss"]))
    rows.append(
        {
            "metric": "legacy_batch_mean_test_loss",
            "original_s3": float(original["test_loss"]),
            "reference": float(original["test_loss"]),
            "service": actual["legacy_batch_mean_test_loss"],
            "absolute_difference": difference,
            "tolerance": tolerances["loss"],
            "passed": math.isfinite(difference) and difference <= tolerances["loss"],
        }
    )
    return rows


def verify_service(
    config_path: Path,
    *,
    api_url: str | None = None,
    workers: int = 4,
    loss_tolerance: float | None = None,
    accuracy_tolerance: float | None = None,
    macro_f1_tolerance: float | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    config = read_mapping(config_path)
    settings = config["verify"]
    tolerances = dict(settings["tolerances"])
    for name, value in (
        ("loss", loss_tolerance),
        ("accuracy", accuracy_tolerance),
        ("macro_f1", macro_f1_tolerance),
    ):
        if value is not None:
            tolerances[name] = value
    if workers < 1 or any(not math.isfinite(v) or v < 0 for v in tolerances.values()):
        raise ValueError("Workers must be positive and tolerances finite and nonnegative")
    if settings["split"] != "test" or settings["annotation_file"] != "annotations/test.json":
        raise ValueError("Verification must use the complete test split")
    artifacts = load_serving_artifacts(config_path)
    original = read_mapping(artifacts.metrics)
    local = config["reference"].get("local_image_root")
    dataset = prepare_test_dataset(
        artifacts,
        PROJ_ROOT / local if local else None,
        int(config["reference"]["download_workers"]),
    )
    batch_size = int(read_mapping(artifacts.training_config)["train"]["batch_size"])
    reference_path = PROJ_ROOT / config["reference"]["report_file"]
    reference = checked_reference(reference_path, artifacts, len(dataset), batch_size)
    url = (api_url or config["api"]["url"]).rstrip("/") + "/"
    model_name = str(config["triton"]["model_name"])
    model_version = str(config["triton"]["model_version"])
    timeout = float(settings["request_timeout_seconds"])
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Request timeout must be positive and finite")

    async def run() -> tuple[list[float], list[int], list[dict[str, str]], int]:
        # Local requests must not accidentally go through a host's HTTP proxy.
        async with httpx.AsyncClient(
            base_url=url,
            timeout=timeout,
            trust_env=False,
            limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers),
        ) as client:
            health = await client.get("health")
            health.raise_for_status()
            ready = health.json()
            if (
                ready.get("status") != "ok"
                or ready.get("model_name") != model_name
                or ready.get("model_version") != model_version
            ):
                raise ValueError("Wrapper health does not identify the selected model version")
            return await collect_predictions(
                client,
                dataset.root,
                dataset.records,
                artifacts.classes,
                model_name,
                model_version,
                workers,
            )

    started = time.perf_counter()
    typer.echo(f"Verifying all {len(dataset)} test images via {url}predict; workers={workers}")
    losses, predictions, errors, failed = asyncio.run(run())
    successful = sum(
        math.isfinite(loss) and prediction >= 0
        for loss, prediction in zip(losses, predictions, strict=True)
    )
    rows: list[dict[str, Any]] = []
    metrics: dict[str, float] = {}
    if not failed and successful == len(dataset):
        targets = [int(record["label"]) for record in dataset.records]
        metrics = service_metrics(losses, targets, predictions, batch_size)
        rows = compare_metrics(metrics, original, reference["corrected_test_metrics"], tolerances)
    passed = (
        failed == 0
        and successful == len(dataset)
        and bool(rows)
        and all(row["passed"] for row in rows)
    )
    provenance = git_provenance()
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": reference["source"],
        "reference_report_sha256": sha256(reference_path),
        "verification_git_commit": provenance["export_git_commit"],
        "verification_worktree_dirty": provenance["export_worktree_dirty"],
        "api_url": url,
        "model_name": model_name,
        "model_version": model_version,
        "workers": workers,
        "expected_sample_count": len(dataset),
        "successful_predictions": successful,
        "failed_predictions": failed,
        "unprocessed_images": len(dataset) - successful - failed,
        "error_examples": errors,
        "elapsed_seconds": time.perf_counter() - started,
        "original_training_metrics": original,
        "corrected_reference_metrics": reference["corrected_test_metrics"],
        "service_metrics": metrics,
        "comparisons": rows,
        "loss_definition": "mean of -log(true-class probability) over all test images",
        "legacy_loss_definition": "unweighted mean of original training batch mean losses",
        "passed": passed,
    }
    destination = report_path or PROJ_ROOT / settings["report_file"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    typer.echo(
        "Metric                       S3 original   Reference     HTTP          Diff       Tol"
    )
    for row in rows:
        typer.echo(
            f"{row['metric']:28s} {row['original_s3']:.10f}  {row['reference']:.10f}  "
            f"{row['service']:.10f}  {row['absolute_difference']:.2e}  {row['tolerance']:.2e} "
            f"{'PASS' if row['passed'] else 'FAIL'}"
        )
    typer.echo(f"Verification report: {destination}; passed={passed}")
    if not passed:
        raise ValueError(
            "HTTP verification failed: incomplete test predictions or metric mismatch"
        )
    return report


@app.command()
def main(
    config: Annotated[Path, typer.Argument(exists=True, readable=True)] = Path(
        "configs/serving.yaml"
    ),
    api_url: Annotated[str | None, typer.Option(help="Override wrapper URL")] = None,
    workers: Annotated[int, typer.Option(min=1)] = 4,
    loss_tolerance: Annotated[float | None, typer.Option(min=0)] = None,
    accuracy_tolerance: Annotated[float | None, typer.Option(min=0)] = None,
    macro_f1_tolerance: Annotated[float | None, typer.Option(min=0)] = None,
    report: Annotated[Path | None, typer.Option(help="Override output JSON path")] = None,
) -> None:
    try:
        verify_service(
            config,
            api_url=api_url,
            workers=workers,
            loss_tolerance=loss_tolerance,
            accuracy_tolerance=accuracy_tolerance,
            macro_f1_tolerance=macro_f1_tolerance,
            report_path=report,
        )
    except (ValueError, OSError, httpx.HTTPError) as error:
        typer.echo(f"Verification failed: {error}", err=True)
        raise typer.Exit(1) from error


if __name__ == "__main__":
    app()
