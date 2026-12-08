"""Modular training, metric tracking, plotting, and error analysis utilities."""

from .errors import display_confusion_dict, display_error_examples
from .metrics import METRIC_NAMES, ConfusionAccumulator, harmonic_mean, summarize_confusion
from .plotter import MetricsPlotter
from .pseudo import MixedBatchLoader
from .trainer import DataModel

__all__ = [
    "ConfusionAccumulator",
    "DataModel",
    "METRIC_NAMES",
    "MetricsPlotter",
    "MixedBatchLoader",
    "display_confusion_dict",
    "display_error_examples",
    "harmonic_mean",
    "summarize_confusion",
]
