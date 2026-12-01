"""CPU classifier metrics with loss averaged over images, including short batches."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn


@dataclass(frozen=True)
class Evaluation:
    loss: float
    legacy_batch_mean_loss: float
    accuracy: float
    macro_f1: float
    targets: list[int]
    predictions: list[int]
    batch_sizes: list[int]


def evaluate_classifier(model: nn.Module, loader: Any, criterion: nn.Module) -> Evaluation:
    if getattr(criterion, "reduction", "mean") != "mean":
        raise ValueError("Evaluation requires a criterion with mean reduction")
    model.eval()
    losses: list[float] = []
    sizes: list[int] = []
    targets: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for inputs, labels in loader:
            logits = model(inputs)
            loss = float(criterion(logits, labels).item())
            if not math.isfinite(loss):
                raise ValueError("Non-finite evaluation loss")
            losses.append(loss)
            sizes.append(int(labels.numel()))
            targets.extend(labels.tolist())
            predictions.extend(logits.argmax(dim=1).tolist())
    if not targets:
        raise ValueError("Cannot evaluate an empty dataset")
    weighted_loss = math.fsum(loss * size for loss, size in zip(losses, sizes, strict=True))
    return Evaluation(
        loss=weighted_loss / len(targets),
        legacy_batch_mean_loss=float(np.mean(losses)),
        accuracy=float(accuracy_score(targets, predictions)),
        macro_f1=float(f1_score(targets, predictions, average="macro", zero_division=0)),
        targets=targets,
        predictions=predictions,
        batch_sizes=sizes,
    )
