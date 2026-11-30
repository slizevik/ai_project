"""Export a selected S3 checkpoint to a validated CPU ONNX Triton repository."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from string import Template
from typing import Annotated, Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import typer
from loguru import logger

from ai_project.config import PROJ_ROOT
from ai_project.modeling.networks import build_model
from ai_project.serving_artifacts import (
    ServingArtifacts,
    load_serving_artifacts,
    read_mapping,
    sha256,
)

app = typer.Typer(help=__doc__)


def git_provenance() -> dict[str, Any]:
    """Record the export revision without inventing the historical training SHA."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJ_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=PROJ_ROOT, text=True
            ).strip()
        )
        return {"export_git_commit": commit, "export_worktree_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"export_git_commit": "unknown", "export_worktree_dirty": None}


def validate_settings(config: dict[str, Any]) -> None:
    export = config["export"]
    triton = config["triton"]
    if export["device"] != "cpu" or export["input_dtype"] != "float32":
        raise ValueError("Export requires CPU and float32")
    if not export["dynamic_batch"] or export["input_shape"] != [3, 32, 32]:
        raise ValueError("Export requires dynamic batch and input shape [3, 32, 32]")
    for name in (triton["model_name"], export["input_name"], export["output_name"]):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", str(name)) or name in {".", ".."}:
            raise ValueError(f"Invalid model/tensor name: {name!r}")
    if export["input_name"] == export["output_name"]:
        raise ValueError("Input/output names must be distinct")
    if not re.fullmatch(r"[1-9][0-9]*", str(triton["model_version"])):
        raise ValueError("Triton model_version must be a positive integer string")
    if triton["backend"] != "onnxruntime" or triton["instance_group"]["kind"] != "KIND_CPU":
        raise ValueError("Only the CPU ONNX Runtime backend is supported")
    if int(triton["max_batch_size"]) < 2 or int(triton["instance_group"]["count"]) < 1:
        raise ValueError("max_batch_size must exceed 1; instance count must be positive")
    if int(triton["dynamic_batching"]["max_queue_delay_microseconds"]) < 0:
        raise ValueError("Batching queue delay cannot be negative")
    if any(float(export[key]) < 0 for key in ("logits_rtol", "logits_atol")):
        raise ValueError("ONNX comparison tolerances cannot be negative")
    if any(int(batch) < 1 for batch in export["comparison_batch_sizes"]):
        raise ValueError("Comparison batch sizes must be positive")


def render_triton_config(config: dict[str, Any], num_classes: int) -> str:
    export = config["export"]
    triton = config["triton"]
    batching = triton["dynamic_batching"]
    dynamic = ""
    if batching["enabled"]:
        delay = int(batching["max_queue_delay_microseconds"])
        dynamic = f"dynamic_batching {{ max_queue_delay_microseconds: {delay} }}"
    template = Template((PROJ_ROOT / export["config_template"]).read_text(encoding="utf-8"))
    return template.substitute(
        model_name=triton["model_name"],
        max_batch_size=int(triton["max_batch_size"]),
        input_name=export["input_name"],
        output_name=export["output_name"],
        input_dims=", ".join(str(int(dim)) for dim in export["input_shape"]),
        num_classes=num_classes,
        dynamic_batching=dynamic,
        instance_count=int(triton["instance_group"]["count"]),
    )


def export_repository(config_path: Path, artifacts: ServingArtifacts | None = None) -> Path:
    """Validate the ONNX graph and logits before publishing repository files."""
    config = read_mapping(config_path)
    validate_settings(config)
    if artifacts is None:
        artifacts = load_serving_artifacts(config_path)
    export = config["export"]
    triton = config["triton"]
    definition = artifacts.model_definition
    model = build_model(definition["type"], definition.get("params", {})).cpu()
    model.load_state_dict(torch.load(artifacts.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    num_classes = len(artifacts.classes)
    model_root = PROJ_ROOT / str(export["model_repository"]) / str(triton["model_name"])
    model_root.mkdir(parents=True, exist_ok=True)
    input_name = export["input_name"]
    output_name = export["output_name"]
    with tempfile.TemporaryDirectory(prefix=".export-", dir=model_root.parent) as staging:
        staging_root = Path(staging)
        onnx_path = staging_root / "model.onnx"
        # The installed PyTorch 2.7 supports the legacy exporter; no 2.9-only API needed.
        example = torch.zeros(2, *export["input_shape"], dtype=torch.float32)
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (example,),
                str(onnx_path),
                dynamo=False,
                input_names=[input_name],
                output_names=[output_name],
                dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
                opset_version=int(export["onnx_opset"]),
                external_data=False,
            )
        graph = onnx.load(str(onnx_path))
        onnx.checker.check_model(graph, full_check=True)
        for values, name, tail in (
            (graph.graph.input, input_name, [3, 32, 32]),
            (graph.graph.output, output_name, [num_classes]),
        ):
            if len(values) != 1 or values[0].name != name:
                raise ValueError("Unexpected ONNX input/output names")
            tensor = values[0].type.tensor_type
            dims = tensor.shape.dim
            if tensor.elem_type != onnx.TensorProto.FLOAT or len(dims) != len(tail) + 1:
                raise ValueError("Unexpected ONNX dtype or rank")
            if not dims[0].dim_param or [dim.dim_value for dim in dims[1:]] != tail:
                raise ValueError("ONNX dimensions must match Triton with a dynamic batch")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        rng = np.random.default_rng(42)
        maximum_batch = int(triton["max_batch_size"])
        batches = sorted({1, 2, maximum_batch, *map(int, export["comparison_batch_sizes"])})
        comparisons = []
        for batch in batches:
            if batch > maximum_batch:
                raise ValueError("Comparison batch size exceeds Triton's maximum")
            inputs = rng.standard_normal((batch, *export["input_shape"])).astype(np.float32)
            with torch.inference_mode():
                expected = model(torch.from_numpy(inputs)).numpy()
            actual = session.run([output_name], {input_name: inputs})[0]
            if actual.shape != (batch, num_classes):
                raise ValueError("ONNX returned an unexpected logits shape")
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=float(export["logits_rtol"]),
                atol=float(export["logits_atol"]),
            )
            difference = float(np.max(np.abs(actual - expected)))
            comparisons.append({"batch_size": batch, "max_abs_error": difference})
            logger.info("PyTorch/ONNX batch {} passed; max abs error={}", batch, difference)
        # Extra files must not be needed: model.onnx contains the weights itself.
        if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
            raise ValueError("ONNX weights must be embedded, not stored externally")
        protobuf_path = staging_root / "config.pbtxt"
        protobuf_path.write_text(render_triton_config(config, num_classes), encoding="utf-8")
        metadata = {
            "source_bucket": artifacts.bucket,
            "source_model_prefix": artifacts.model_prefix,
            "data_version": artifacts.data_prefix,
            "checkpoint_sha256": artifacts.checkpoint_sha256,
            "training_git_commit": read_mapping(artifacts.metrics).get("git_commit", "unknown"),
            **git_provenance(),
            "torch_version": torch.__version__,
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
            "opset": int(export["onnx_opset"]),
            "onnx_sha256": sha256(onnx_path),
            "comparisons": comparisons,
            "logits_rtol": export["logits_rtol"],
            "logits_atol": export["logits_atol"],
            "model_name": triton["model_name"],
            "model_version": str(triton["model_version"]),
        }
        metadata_path = staging_root / "export_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        version_root = model_root / str(triton["model_version"])
        version_root.mkdir(parents=True, exist_ok=True)
        onnx_path.replace(version_root / "model.onnx")
        protobuf_path.replace(model_root / "config.pbtxt")
        metadata_path.replace(model_root / "export_metadata.json")
    return model_root


@app.command()
def main(
    config: Annotated[Path, typer.Argument(exists=True, readable=True)] = Path(
        "configs/serving.yaml"
    ),
) -> None:
    typer.echo(f"Export complete: {export_repository(config)}")


if __name__ == "__main__":
    app()
