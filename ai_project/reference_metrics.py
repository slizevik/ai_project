"""Reproduce historical test metrics and record an image-averaged loss separately."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import torch
import typer
from torch import nn
from torch.utils.data import DataLoader

from ai_project.config import PROJ_ROOT
from ai_project.evaluation import evaluate_classifier
from ai_project.export_model import git_provenance
from ai_project.modeling.networks import build_model
from ai_project.serving_artifacts import load_serving_artifacts, read_mapping, sha256
from ai_project.test_data import prepare_test_dataset

app = typer.Typer(help=__doc__)


def create_reference(config_path: Path) -> dict[str, Any]:
    config = read_mapping(config_path)
    settings = config["reference"]
    artifacts = load_serving_artifacts(config_path)
    original = read_mapping(artifacts.metrics)
    original_hash = sha256(artifacts.metrics)
    training = read_mapping(artifacts.training_config)
    local = settings.get("local_image_root")
    dataset = prepare_test_dataset(
        artifacts, PROJ_ROOT / local if local else None, int(settings["download_workers"])
    )
    batch_size = int(training["train"]["batch_size"])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    definition = artifacts.model_definition
    model = build_model(definition["type"], definition.get("params", {})).cpu()
    model.load_state_dict(torch.load(artifacts.checkpoint, map_location="cpu", weights_only=True))
    typer.echo(f"Evaluating {len(dataset)} verified test images on CPU; batch_size={batch_size}")
    result = evaluate_classifier(model, loader, nn.CrossEntropyLoss())
    legacy = {
        "test_loss": result.legacy_batch_mean_loss,
        "test_accuracy": result.accuracy,
        "test_macro_f1": result.macro_f1,
    }
    corrected = {**legacy, "test_loss": result.loss}
    tolerances = settings["reproduction_tolerances"]
    differences = {name: abs(value - float(original[name])) for name, value in legacy.items()}
    passed = all(
        differences[name] <= float(tolerances[name.removeprefix("test_")]) for name in legacy
    )
    if sha256(artifacts.metrics) != original_hash:
        raise RuntimeError("Original metrics file changed during evaluation")
    provenance = git_provenance()
    report = {
        "schema_version": 1,
        "source": {
            "bucket": artifacts.bucket,
            "model_prefix": artifacts.model_prefix,
            "data_version": artifacts.data_prefix,
            "checkpoint_sha256": artifacts.checkpoint_sha256,
            "metrics_sha256": original_hash,
            "stats_sha256": sha256(artifacts.stats),
            "test_annotations_sha256": sha256(artifacts.annotations["test"]),
        },
        "reference_git_commit": provenance["export_git_commit"],
        "reference_worktree_dirty": provenance["export_worktree_dirty"],
        "torch_version": torch.__version__,
        "original_training_metrics": original,
        "reproduced_legacy_test_metrics": legacy,
        "corrected_test_metrics": corrected,
        "legacy_reproduction_differences": differences,
        "legacy_reproduction_tolerances": tolerances,
        "legacy_reproduction_passed": passed,
        "test_sample_count": len(result.targets),
        "batch_size": batch_size,
        "num_batches": len(result.batch_sizes),
        "last_batch_size": result.batch_sizes[-1],
        "loss_definition": "mean cross-entropy over every test image",
        "legacy_loss_definition": "unweighted mean of per-batch mean cross-entropies",
    }
    path = PROJ_ROOT / settings["report_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo("Metric             Original        Reproduced      Image-averaged")
    for name in legacy:
        typer.echo(
            f"{name:18s} {original[name]:.10f}    {legacy[name]:.10f}    {corrected[name]:.10f}"
        )
    typer.echo(f"Reference report: {path}")
    if not passed:
        raise ValueError("Historical test metrics could not be reproduced within tolerance")
    return report


@app.command()
def main(
    config: Annotated[Path, typer.Argument(exists=True, readable=True)] = Path(
        "configs/serving.yaml"
    ),
) -> None:
    create_reference(config)


if __name__ == "__main__":
    app()
