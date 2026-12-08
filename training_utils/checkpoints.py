"""Model checkpoint copying, comparison, and atomic serialization."""

from copy import deepcopy
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, Union

import torch
from torch import nn


def copy_model_state(model: nn.Module) -> dict:
    """Return a detached CPU copy of a model's state_dict."""
    state = model.state_dict()
    for name, value in state.items():
        state[name] = (
            value.detach().to("cpu", copy=True)
            if isinstance(value, torch.Tensor)
            else deepcopy(value)
        )
    return state


def save_checkpoint(payload, path: Union[str, Path]) -> None:
    """Atomically write a PyTorch checkpoint to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp_file:
        temporary_path = Path(tmp_file.name)
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def is_metric_improved(score: float, best: Optional[dict], metric_name: str) -> bool:
    """Return True if score improves upon the current best checkpoint."""
    if not isfinite(score):
        return False
    if best is None:
        return True
    return score < best["score"] if metric_name == "Loss" else score > best["score"]


def metrics_to_cpu(metrics: dict) -> dict:
    """Convert all tensor values in a metrics history dict to detached CPU tensors."""
    return {
        split: [
            {
                name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for name, value in record.items()
            }
            for record in history
        ]
        for split, history in metrics.items()
    }
