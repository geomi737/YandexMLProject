from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import pyplot as plt
import numpy as np
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn, optim
from torch.utils.data import DataLoader


@dataclass
class DataModel:
    model: nn.Module
    train_loader: DataLoader
    val_loader: DataLoader
    optimizer: optim.Optimizer
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    test_loader: DataLoader | None = None
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        self.device = torch.device(self.device)
        self.model.to(self.device)
        if isinstance(self.loss_fn, nn.Module):
            self.loss_fn.to(self.device)
        self.metrics = {"train": [], "val": [], "test": []}

    def train(self, epochs: int, *, plotter: "MetricsPlotter | None" = None):
        if epochs < 1:
            raise ValueError("epochs must be at least 1")

        displays = {}
        for _ in range(epochs):
            epoch = len(self.metrics["train"]) + 1
            train_metrics = self._run_split(self.train_loader, training=True)
            val_metrics = self._run_split(self.val_loader)
            self.metrics["train"].append({"epoch": epoch, **train_metrics})
            self.metrics["val"].append({"epoch": epoch, **val_metrics})
            if plotter is not None:
                plotter._update_display(displays)

        if self.test_loader is not None:
            test_metrics = self._run_split(self.test_loader)
            self.metrics["test"].append({"epoch": epoch, **test_metrics})
            if plotter is not None:
                plotter._update_display(displays)

        return self.metrics

    def get_metrics(self, model_name: str) -> dict:
        """Return the recorded metrics grouped under the model name."""
        return {model_name: self.metrics}

    def evaluate(self, split: str = "test"):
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

        was_training = self.model.training
        try:
            return self._run_split(loader)
        finally:
            self.model.train(was_training)

    def _run_split(self, loader: DataLoader, training: bool = False):
        self.model.train(training)
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        sample_count = 0
        confusion = None

        with torch.set_grad_enabled(training):
            for images, targets in loader:
                images = images.to(self.device, non_blocking=loader.pin_memory)
                targets = targets.to(self.device, non_blocking=loader.pin_memory)

                if training:
                    self.optimizer.zero_grad()
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    logits = self.model(images)
                    loss = self.loss_fn(logits, targets)
                if training:
                    loss.backward()
                    self.optimizer.step()

                batch_size = targets.numel()
                loss_sum += loss.detach() * batch_size
                sample_count += batch_size

                # Строки — истинные классы, столбцы — предсказанные.
                n_classes = logits.size(1)
                predictions = logits.detach().argmax(dim=1)
                indices = targets * n_classes + predictions
                batch_counts = torch.bincount(
                    indices, minlength=n_classes ** 2
                ).reshape(n_classes, n_classes)
                if confusion is None:
                    confusion = batch_counts
                else:
                    confusion += batch_counts

        if sample_count == 0:
            raise ValueError("Cannot calculate metrics for an empty loader")

        true_positives = confusion.diag().double()
        recall = true_positives / confusion.sum(dim=1).clamp_min(1)
        precision = true_positives / confusion.sum(dim=0).clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(
            torch.finfo(precision.dtype).tiny
        )

        return {
            "Loss": (loss_sum / sample_count).item(),
            "Recall macro": recall.mean().item(),
            "Precision macro": precision.mean().item(),
            "F1 macro": f1.mean().item(),
            "Accuracy": true_positives.sum().item() / sample_count,
            "dF1": self._harmonic_mean(f1),
            "hR": self._harmonic_mean(recall),
            "hP": self._harmonic_mean(precision),
            "confusion_matrix": confusion,
        }

    @staticmethod
    def _harmonic_mean(scores):
        eps = 1e-6
        return max(0.0, ((scores + eps).reciprocal().mean().reciprocal() - eps).item())


class MetricsPlotter:
    """Plot metric histories for named models.

    Args:
        metrics_by_model: Dictionary mapping each model name to its
            train, val, and test histories, as returned by DataModel.get_metrics.
        more_models: Additional dictionaries in the same format.
    """

    metric_names = (
        "Loss", "Accuracy", "Recall macro", "Precision macro",
        "F1 macro", "dF1", "hR", "hP",
    )

    def __init__(self, metrics_by_model: dict, *more_models: dict):
        self.metrics_by_model = dict(metrics_by_model)
        for models in more_models:
            duplicates = self.metrics_by_model.keys() & models.keys()
            if duplicates:
                raise ValueError(f"Duplicate model names: {', '.join(sorted(duplicates))}")
            self.metrics_by_model.update(models)

    def plot(self, *model_names: str, show: bool = True):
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

    def _update_display(self, displays):
        from IPython.display import display

        with plt.ioff():
            figures = self.plot(show=False)
        try:
            for split, figure in figures.items():
                if split in displays:
                    displays[split].update(figure)
                else:
                    displays[split] = display(figure, display_id=True)
        finally:
            for figure in figures.values():
                plt.close(figure)

    def plot_confusion(self, model_name: str, split: str = "val", class_names=None):
        """Plot the latest recorded confusion matrix for the selected split."""
        record = self._latest_record(model_name, split)
        counts = record["confusion_matrix"].detach().cpu().numpy()
        row_sizes = counts.sum(axis=1, keepdims=True)
        rates = counts / row_sizes.clip(min=1)
        signed_rates = -rates.copy()
        diagonal = np.diag_indices_from(counts)
        signed_rates[diagonal] = rates[diagonal]

        colors = LinearSegmentedColormap.from_list(
            "confusion", ["#ff354f", "#430c17", "#090c12", "#0d422b", "#64ff8c"],
            N=257,
        )
        fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
        image = ax.imshow(signed_rates, cmap=colors, vmin=-1, vmax=1,
                          interpolation="nearest")
        ax.set_title(f"{model_name} · {split} · epoch {record['epoch']}")
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        colorbar = fig.colorbar(image, ax=ax, shrink=0.8, ticks=[-1, -0.5, 0, 0.5, 1])
        colorbar.set_ticklabels(["100% ошибок", "50%", "0%", "50%", "100% верно"])
        colorbar.set_label("Доля от всех примеров истинного класса")

        def describe_cell(x, y):
            predicted, actual = round(x), round(y)
            if not (0 <= actual < counts.shape[0] and 0 <= predicted < counts.shape[1]):
                return ""
            names = class_names if class_names is not None else range(counts.shape[0])
            count = counts[actual, predicted]
            rate = rates[actual, predicted]
            return f"{names[actual]} → {names[predicted]}: {count} ({rate:.1%})"

        ax.format_coord = describe_cell
        plt.show()
        return fig

    def confusion_dict(
        self, model_name: str, split: str = "val", class_names=None, *, top_n: int | None = None
    ):
        """Rank classes by total errors and optionally return only the first top_n."""
        if top_n is not None and top_n < 0:
            raise ValueError("top_n must be non-negative")
        record = self._latest_record(model_name, split)
        counts = record["confusion_matrix"].detach().cpu().numpy()
        names = range(len(counts)) if class_names is None else class_names
        if len(names) != len(counts) or len(set(names)) != len(counts):
            raise ValueError("Provide one unique name per class")

        support = counts.sum(axis=1)
        predicted = counts.sum(axis=0)
        errors = support - counts.diagonal()
        ranked_classes = sorted(range(len(names)), key=lambda index: -errors[index])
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

    def _latest_record(self, model_name, split):
        records = self.metrics_by_model[model_name].get(split)
        if not records:
            raise ValueError(f"No recorded metrics for {model_name!r} on {split!r}")
        return records[-1]

    @staticmethod
    def display_confusion_dict(confusions, cached_dataset, class_names):
        """Show per-class metrics and representative images in the notebook."""
        from base64 import b64encode
        from html import escape
        from io import BytesIO

        from IPython.display import HTML, display
        from torchvision.transforms.functional import to_pil_image

        images, labels = cached_dataset.tensors
        first_image = {}
        for index, label in enumerate(labels.tolist()):
            first_image.setdefault(label, index)
        class_indices = {name: index for index, name in enumerate(class_names)}
        thumbnails = {}

        def class_card(key, error_count=None):
            index = class_indices[key] if isinstance(key, str) else key
            name = escape(class_names[index])
            if index not in thumbnails:
                if index in first_image:
                    picture = to_pil_image(images[first_image[index]].detach().cpu())
                    picture.thumbnail((96, 96))
                    with BytesIO() as buffer:
                        picture.save(buffer, format="JPEG")
                        encoded = b64encode(buffer.getvalue()).decode("ascii")
                    thumbnails[index] = (
                        f'<img src="data:image/jpeg;base64,{encoded}" alt="{name}" '
                        'style="width:96px;height:96px;object-fit:contain">'
                    )
                else:
                    thumbnails[index] = '<div style="height:96px">Фото нет</div>'

            count = "" if error_count is None else f"<br>Ошибок: {error_count}"
            return (
                '<div style="width:112px;text-align:center;overflow-wrap:anywhere">'
                f'{thumbnails[index]}<br>{name}{count}</div>'
            )

        sections = []
        for actual, details in confusions.items():
            cards = "".join(class_card(other, count)
                            for other, count in details["confused_with"].items())
            sections.append(
                '<section style="margin:14px 0;padding:12px;border:1px solid #8886;border-radius:8px">'
                '<div style="display:flex;align-items:flex-start;gap:16px;flex-wrap:wrap">'
                f'{class_card(actual)}'
                '<div><strong>Истинный класс</strong><br>'
                f'support: {details["support"]}<br>'
                f'recall: {details["recall"]:.2f}<br>'
                f'precision: {details["precision"]:.2f}</div>'
                '<div style="flex:1;min-width:230px"><strong>confused_with</strong>'
                '<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:8px">'
                f'{cards or "Ошибок нет"}</div></div></div></section>'
            )
        display(HTML("".join(sections) or "<p>Нет классов для вывода.</p>"))
