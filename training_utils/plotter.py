"""Matplotlib plotting and confusion-matrix inspection for trained models."""

from typing import Optional

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from .errors import display_confusion_dict, display_error_examples
from .live_display import live_plot_context
from .metrics import METRIC_NAMES, summarize_confusion

_CONFUSION_CMAP = LinearSegmentedColormap.from_list(
    "confusion",
    ["#ff354f", "#430c17", "#090c12", "#0d422b", "#64ff8c"],
    N=257,
)


class MetricsPlotter:
    """Plot metric histories and confusion matrices for named models.

    Args:
        metrics_by_model: Dictionary mapping each model name to its
            train, val, and test histories, as returned by DataModel.get_metrics.
        more_models: Additional dictionaries in the same format.
    """

    metric_names = METRIC_NAMES

    display_error_examples = staticmethod(display_error_examples)
    display_confusion_dict = staticmethod(display_confusion_dict)
    _summarize_confusion = staticmethod(summarize_confusion)

    def __init__(self, metrics_by_model: dict, *more_models: dict) -> None:
        self.metrics_by_model = dict(metrics_by_model)
        for models in more_models:
            duplicates = self.metrics_by_model.keys() & models.keys()
            if duplicates:
                raise ValueError(f"Duplicate model names: {', '.join(sorted(duplicates))}")
            self.metrics_by_model.update(models)

    def plot(self, *model_names: str, show: bool = True) -> dict:
        selected = {
            name: self.metrics_by_model[name]
            for name in (model_names or self.metrics_by_model)
        }
        figures = {}
        for split in ("train", "val", "test"):
            histories = {
                name: history[split]
                for name, history in selected.items()
                if history.get(split)
            }
            if not histories:
                continue

            fig, axes = plt.subplots(
                4, 2, figsize=(16, 18), layout="constrained", sharex=True
            )
            fig.suptitle(split)
            fig.supxlabel("Epoch")

            for ax, metric in zip(axes.flat, self.metric_names):
                for name, records in histories.items():
                    epochs = [record["epoch"] for record in records]
                    values = [record[metric] for record in records]
                    ax.plot(epochs, values, marker="o", label=name)

                ax.set_title(metric)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.tick_params(axis="x", labelbottom=True)
                ax.grid(alpha=0.25)
                ax.legend()

            figures[split] = fig

        if show and figures:
            plt.show()
        return figures

    def _live_display(self):
        return live_plot_context(self)

    def _plot_history(self) -> dict:
        fields = ("epoch", *self.metric_names)
        return {
            model: {
                split: [{name: record[name] for name in fields} for record in history[split]]
                for split in ("train", "val", "test")
                if history.get(split)
            }
            for model, history in self.metrics_by_model.items()
        }

    def _update_display(self, displays: dict) -> None:
        with plt.ioff():
            figures = self.plot(show=False)
        try:
            self._show_figures(figures, displays)
        finally:
            for figure in figures.values():
                plt.close(figure)

    @staticmethod
    def _show_figures(figures: dict, displays: dict) -> None:
        from IPython.display import display

        for split, figure in figures.items():
            if split in displays:
                displays[split].update(figure)
            else:
                displays[split] = display(figure, display_id=True)

    def plot_confusion(self, model_name: str, split: str = "val", class_names=None):
        """Plot the latest recorded confusion matrix for the selected split."""
        record = self._latest_record(model_name, split)
        counts = record["confusion_matrix"].detach().cpu().numpy()
        row_sizes = counts.sum(axis=1, keepdims=True)
        rates = counts / row_sizes.clip(min=1)
        signed_rates = -rates.copy()
        diagonal = np.diag_indices_from(counts)
        signed_rates[diagonal] = rates[diagonal]

        fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
        image = ax.imshow(
            signed_rates, cmap=_CONFUSION_CMAP, vmin=-1, vmax=1, interpolation="nearest"
        )
        ax.set_title(f"{model_name} · {split} · epoch {record['epoch']}")
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        colorbar = fig.colorbar(image, ax=ax, shrink=0.8, ticks=[-1, -0.5, 0, 0.5, 1])
        colorbar.set_ticklabels(["100% ошибок", "50%", "0%", "50%", "100% верно"])
        colorbar.set_label("Доля от всех примеров истинного класса")

        names = class_names if class_names is not None else range(counts.shape[0])

        def describe_cell(x: float, y: float) -> str:
            predicted, actual = round(x), round(y)
            if not (0 <= actual < counts.shape[0] and 0 <= predicted < counts.shape[1]):
                return ""
            return (
                f"{names[actual]} → {names[predicted]}: "
                f"{counts[actual, predicted]} ({rates[actual, predicted]:.1%})"
            )

        ax.format_coord = describe_cell
        plt.show()
        return fig

    def confusion_dict(
        self,
        model_name: str,
        split: str = "val",
        class_names=None,
        *,
        top_n: Optional[int] = None,
    ) -> dict:
        """Rank classes by total errors and optionally return only the first top_n."""
        record = self._latest_record(model_name, split)
        return summarize_confusion(record["confusion_matrix"], class_names, top_n)

    def _latest_record(self, model_name: str, split: str) -> dict:
        records = self.metrics_by_model[model_name].get(split)
        if not records:
            raise ValueError(f"No recorded metrics for {model_name!r} on {split!r}")
        return records[-1]
