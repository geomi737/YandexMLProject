"""Lightweight nn.Module ensemble wrapper compatible with DataModel and NLLLoss."""

from collections.abc import Iterable, Sequence
from copy import deepcopy
import math
from typing import Optional, Union

import torch
from torch import nn

from .trainer import DataModel


class ModelEnsemble(nn.Module):
    """Combine multiple classification models via log-space probability averaging.

    Returns log-probabilities of shape ``[batch_size, num_classes]``, so it can be
    passed directly into ``DataModel(..., loss_fn=nn.NLLLoss())`` for evaluation
    and prediction.
    """

    def __init__(
        self,
        models: Iterable[nn.Module],
        *,
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        if not self.models:
            raise ValueError("Provide at least one model")

        if weights is None:
            self.register_buffer("_log_weights", None)
            return

        if len(weights) != len(self.models):
            raise ValueError("weights must have the same length as models")
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("weights must be finite and non-negative")
        total = sum(weights)
        if total <= 0:
            raise ValueError("Sum of weights must be positive")

        normalized = torch.tensor(weights, dtype=torch.float32) / total
        self.register_buffer("_log_weights", normalized.log().view(-1, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        log_probabilities = torch.stack(
            [model(images).float().log_softmax(dim=1) for model in self.models]
        )
        if self._log_weights is None:
            return torch.logsumexp(log_probabilities, dim=0) - math.log(len(self.models))
        return torch.logsumexp(log_probabilities + self._log_weights, dim=0)

    @classmethod
    def from_trainers(
        cls,
        trainers: Iterable[DataModel],
        *,
        use_best: bool = True,
        weights: Optional[Sequence[float]] = None,
    ) -> "ModelEnsemble":
        """Build an ensemble from trained DataModel instances without mutating them."""
        models = []
        for trainer in trainers:
            model = deepcopy(trainer.model)
            if use_best:
                best = getattr(trainer, "best_checkpoint", None)
                if best is None:
                    raise ValueError("No best checkpoint. Train with best_metric first.")
                model.load_state_dict(best["model_state_dict"])
            model.eval()
            models.append(model)
        return cls(models, weights=weights).eval()

    def as_evaluator(
        self,
        val_loader=None,
        *,
        test_loader=None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> DataModel:
        """Wrap this ensemble in a DataModel configured with NLLLoss for eval/predict."""
        resolved_device = (
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.eval()
        return DataModel(
            self,
            train_loader=None,
            val_loader=val_loader,
            optimizer=None,
            loss_fn=nn.NLLLoss(),
            test_loader=test_loader,
            device=resolved_device,
        )
