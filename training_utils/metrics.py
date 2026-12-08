"""Classification metric calculation and confusion matrix utilities."""

from typing import Optional

import torch

METRIC_NAMES = (
    "Loss",
    "Accuracy",
    "Recall macro",
    "Precision macro",
    "F1 macro",
    "dF1",
    "hR",
    "hP",
)


def harmonic_mean(scores: torch.Tensor, eps: float = 1e-6) -> float:
    """Compute smoothed harmonic mean of per-class metric scores."""
    return max(0.0, ((scores + eps).reciprocal().mean().reciprocal() - eps).item())


class ConfusionAccumulator:
    """Accumulates a confusion matrix (rows = actual, cols = predicted) across batches."""

    def __init__(self) -> None:
        self.matrix: Optional[torch.Tensor] = None

    def update(self, targets: torch.Tensor, predictions: torch.Tensor, n_classes: int) -> None:
        indices = targets * n_classes + predictions
        if self.matrix is None:
            self.matrix = indices.new_zeros((n_classes, n_classes))

        if indices.device.type in ("cpu", "cuda"):
            self.matrix.view(-1).scatter_add_(0, indices, torch.ones_like(indices))
        else:
            self.matrix += torch.bincount(
                indices, minlength=n_classes ** 2
            ).reshape(n_classes, n_classes)

    def compute_metrics(self, avg_loss: float, sample_count: int) -> dict:
        if self.matrix is None or sample_count == 0:
            raise ValueError("Cannot calculate metrics for an empty loader")

        true_positives = self.matrix.diag().double()
        recall = true_positives / self.matrix.sum(dim=1).clamp_min(1)
        precision = true_positives / self.matrix.sum(dim=0).clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(
            torch.finfo(precision.dtype).tiny
        )

        return {
            "Loss": avg_loss,
            "Recall macro": recall.mean().item(),
            "Precision macro": precision.mean().item(),
            "F1 macro": f1.mean().item(),
            "Accuracy": true_positives.sum().item() / sample_count,
            "dF1": harmonic_mean(f1),
            "hR": harmonic_mean(recall),
            "hP": harmonic_mean(precision),
            "confusion_matrix": self.matrix,
        }


def summarize_confusion(
    confusion: torch.Tensor,
    class_names=None,
    top_n: Optional[int] = None,
) -> dict:
    """Rank classes by total errors and return per-class stats and confusions."""
    if top_n is not None and top_n < 0:
        raise ValueError("top_n must be non-negative")

    counts = confusion.detach().cpu().numpy()
    names = range(len(counts)) if class_names is None else class_names
    if len(names) != len(counts) or len(set(names)) != len(counts):
        raise ValueError("Provide one unique name per class")

    support = counts.sum(axis=1)
    predicted = counts.sum(axis=0)
    errors = support - counts.diagonal()
    ranked_classes = sorted(range(len(names)), key=lambda idx: -errors[idx])

    result = {}
    for actual in ranked_classes[:top_n]:
        name = names[actual]
        correct = int(counts[actual, actual])
        total = int(support[actual])
        prediction_count = int(predicted[actual])
        result[name] = {
            "support": total,
            "recall": correct / total if total else 0.0,
            "precision": correct / prediction_count if prediction_count else 0.0,
            "confused_with": {
                names[other]: int(count)
                for other, count in sorted(
                    enumerate(counts[actual]), key=lambda pair: -pair[1]
                )
                if other != actual and count > 0
            },
        }
    return result
