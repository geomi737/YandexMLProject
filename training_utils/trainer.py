"""PyTorch training, evaluation, prediction, and checkpoint management."""

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Optional, Union

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset

from .checkpoints import copy_model_state, is_metric_improved, metrics_to_cpu, save_checkpoint
from .errors import build_error_collectors
from .metrics import METRIC_NAMES, ConfusionAccumulator, harmonic_mean
from .pseudo import compute_pseudo_weighted_loss


@dataclass
class DataModel:
    model: nn.Module
    train_loader: DataLoader
    val_loader: DataLoader
    optimizer: optim.Optimizer
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    test_loader: Optional[DataLoader] = None
    device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu"
    pseudo_loss_weight: Optional[float] = None

    def __post_init__(self) -> None:
        if self.pseudo_loss_weight is not None and (
            not isfinite(self.pseudo_loss_weight) or self.pseudo_loss_weight < 0
        ):
            raise ValueError("pseudo_loss_weight must be finite and non-negative")
        self.device = torch.device(self.device)
        self.model.to(self.device)
        if isinstance(self.loss_fn, nn.Module):
            self.loss_fn.to(self.device)
        self.metrics = {"train": [], "val": [], "test": []}
        self.best_checkpoint = None

    def train(
        self,
        epochs: int,
        *,
        plotter=None,
        best_metric: Optional[str] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> dict:
        self._validate_train_args(epochs, best_metric, checkpoint_path)
        resolved_path = self._prepare_best_tracking(best_metric, checkpoint_path)

        live_display = plotter._live_display() if plotter is not None else nullcontext()
        with live_display as update_display:
            for step in range(epochs):
                epoch = len(self.metrics["train"]) + 1
                train_metrics = self._run_split(self.train_loader, training=True)
                val_metrics = self._run_split(self.val_loader)
                if best_metric is not None:
                    self._maybe_update_best(epoch, val_metrics, best_metric, resolved_path)

                self.metrics["train"].append({"epoch": epoch, **train_metrics})
                self.metrics["val"].append({"epoch": epoch, **val_metrics})
                if update_display is not None:
                    update_display(final=step == epochs - 1 and self.test_loader is None)

            if self.test_loader is not None:
                test_metrics = self._run_split(self.test_loader)
                self.metrics["test"].append({"epoch": epoch, **test_metrics})
                if update_display is not None:
                    update_display(final=True)

        return self.metrics

    @staticmethod
    def _validate_train_args(
        epochs: int,
        best_metric: Optional[str],
        checkpoint_path: Optional[Union[str, Path]],
    ) -> None:
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if best_metric is not None and best_metric not in METRIC_NAMES:
            raise ValueError(f"Unknown validation metric: {best_metric!r}")
        if checkpoint_path is not None and best_metric is None:
            raise ValueError("checkpoint_path requires best_metric")

    def _prepare_best_tracking(
        self,
        best_metric: Optional[str],
        checkpoint_path: Optional[Union[str, Path]],
    ) -> Optional[Path]:
        if best_metric is None:
            return None

        best = getattr(self, "best_checkpoint", None)
        if best is not None and best["metric"] != best_metric:
            best = None
            self.best_checkpoint = None

        if checkpoint_path is None:
            return None

        resolved = Path(checkpoint_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        if best is not None:
            save_checkpoint(best, resolved)
        return resolved

    def _maybe_update_best(
        self,
        epoch: int,
        val_metrics: dict,
        best_metric: str,
        checkpoint_path: Optional[Path],
    ) -> None:
        score = val_metrics[best_metric]
        best = getattr(self, "best_checkpoint", None)
        if not is_metric_improved(score, best, best_metric):
            return

        new_best = {
            "epoch": epoch,
            "metric": best_metric,
            "score": score,
            "model_state_dict": copy_model_state(self.model),
        }
        if checkpoint_path is not None:
            save_checkpoint(new_best, checkpoint_path)
        self.best_checkpoint = new_best

    def get_metrics(self, model_name: str) -> dict:
        """Return the recorded metrics grouped under the model name."""
        return {model_name: self.metrics}

    def save_last(self, path: Union[str, Path]) -> None:
        """Save the current model weights and the number of completed epochs."""
        save_checkpoint(
            {
                "epoch": len(self.metrics["train"]),
                "model_state_dict": copy_model_state(self.model),
            },
            path,
        )

    def save_best(self, path: Union[str, Path]) -> None:
        """Save the checkpoint selected by the validation metric."""
        best = getattr(self, "best_checkpoint", None)
        if best is None:
            raise ValueError("No best checkpoint. Train with best_metric first.")
        save_checkpoint(best, path)

    def save_metrics(self, path: Union[str, Path]) -> None:
        """Save the full metric history, including confusion matrices, on CPU."""
        save_checkpoint(metrics_to_cpu(self.metrics), path)

    def evaluate(
        self,
        split: str = "test",
        *,
        use_best: bool = False,
        error_pair: Optional[tuple[int, int]] = None,
        max_examples: int = 12,
        collect_errors: bool = False,
    ) -> dict:
        loaders = {
            "train": self.train_loader,
            "val": self.val_loader,
            "test": self.test_loader,
        }
        if split not in loaders:
            raise ValueError("split must be 'train', 'val', or 'test'")
        loader = loaders[split]
        if loader is None:
            raise ValueError(f"No loader configured for split {split!r}")

        collectors = build_error_collectors(error_pair, max_examples, collect_errors)
        with self._evaluation_weights(use_best):
            return self._run_split(loader, collectors=collectors)

    def predict(
        self,
        dataset: Union[Dataset, DataLoader],
        *,
        batch_size: int = 48,
        use_best: bool = True,
    ) -> torch.Tensor:
        """Return CPU class indices in iteration order for images or (image, ID) pairs."""
        loader = (
            dataset
            if isinstance(dataset, DataLoader)
            else DataLoader(dataset, batch_size=batch_size, shuffle=False)
        )
        predictions = []
        with self._evaluation_weights(use_best), torch.no_grad():
            self.model.eval()
            for batch in loader:
                images = batch if isinstance(batch, torch.Tensor) else batch[0]
                images = images.to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    logits = self.model(images)
                predictions.append(logits.argmax(dim=1).cpu())

        return torch.cat(predictions) if predictions else torch.empty(0, dtype=torch.long)

    @contextmanager
    def _evaluation_weights(self, use_best: bool):
        current_state = None
        if use_best:
            best = getattr(self, "best_checkpoint", None)
            if best is None:
                raise ValueError("No best checkpoint. Train with best_metric first.")
            current_state = copy_model_state(self.model)

        was_training = self.model.training
        try:
            if use_best:
                self.model.load_state_dict(best["model_state_dict"])
            yield
        finally:
            if current_state is not None:
                self.model.load_state_dict(current_state)
            self.model.train(was_training)

    def _compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        loader,
        training: bool,
    ) -> torch.Tensor:
        if training and self.pseudo_loss_weight is not None:
            return compute_pseudo_weighted_loss(
                logits, targets, loader, self.loss_fn, self.pseudo_loss_weight
            )
        return self.loss_fn(logits, targets)

    def _run_split(self, loader: DataLoader, training: bool = False, *, collectors: list = ()):
        self.model.train(training)
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        sample_count = 0
        confusion = ConfusionAccumulator()

        with torch.set_grad_enabled(training):
            for images, targets in loader:
                images = images.to(self.device, non_blocking=loader.pin_memory)
                targets = targets.to(self.device, non_blocking=loader.pin_memory)

                if training:
                    self.optimizer.zero_grad()
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    logits = self.model(images)
                    loss = self._compute_loss(logits, targets, loader, training)
                if training:
                    loss.backward()
                    self.optimizer.step()

                batch_size = targets.numel()
                loss_sum += loss.detach() * batch_size
                sample_count += batch_size

                predictions = logits.detach().argmax(dim=1)
                confusion.update(targets, predictions, logits.size(1))
                for collector in collectors:
                    collector.collect(images, targets, predictions)

        if sample_count == 0:
            raise ValueError("Cannot calculate metrics for an empty loader")

        metrics = confusion.compute_metrics((loss_sum / sample_count).item(), sample_count)
        for collector in collectors:
            metrics.update(collector.finalize(confusion.matrix))
        return metrics

    @staticmethod
    def _harmonic_mean(scores: torch.Tensor) -> float:
        return harmonic_mean(scores)

    def _copy_model_state(self) -> dict:
        return copy_model_state(self.model)

    @staticmethod
    def _save_checkpoint(checkpoint, path: Union[str, Path]) -> None:
        save_checkpoint(checkpoint, path)
