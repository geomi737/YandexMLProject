from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import pyplot as plt
import numpy as np
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, Union

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


class MixedBatchLoader:
    """Append a class-weighted batch from a pseudo-labeled dataset to each batch."""

    pin_memory = False

    def __init__(self, original_loader, pseudo, *, pseudo_batch_size=4, sampling_power=0.75):
        self.original_loader = original_loader
        self.sampler = original_loader.sampler
        targets = torch.as_tensor(pseudo.targets, dtype=torch.long, device="cpu")
        weights = torch.bincount(targets)[targets].double().pow(-sampling_power)
        self.pseudo_sampler = WeightedRandomSampler(
            weights, pseudo_batch_size * len(original_loader), generator=torch.Generator(),
        )
        self.pseudo_loader = DataLoader(
            pseudo, batch_size=pseudo_batch_size, sampler=self.pseudo_sampler,
            generator=torch.Generator(),
        )

    @property
    def pseudo_batch_size(self):
        return self.pseudo_loader.batch_size

    def __len__(self):
        return len(self.original_loader)

    def batches(self):
        # Derive the pseudo sampling seed without advancing the original generator.
        generator = getattr(self.sampler, "generator", None) or self.original_loader.generator
        state = generator.get_state() if generator is not None else torch.get_rng_state()
        pseudo_seed = int.from_bytes(sha256(state.numpy().tobytes()).digest()[:8], "little")
        self.pseudo_sampler.generator.manual_seed(pseudo_seed)
        return zip(self.original_loader, self.pseudo_loader)

    def __iter__(self):
        for (images, labels), (pseudo_images, pseudo_labels) in self.batches():
            yield torch.cat((images, pseudo_images)), torch.cat((labels, pseudo_labels))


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

    def __post_init__(self):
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
        plotter: Optional["MetricsPlotter"] = None,
        best_metric: Optional[str] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
    ):
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if best_metric is not None and best_metric not in MetricsPlotter.metric_names:
            raise ValueError(f"Unknown validation metric: {best_metric!r}")
        if checkpoint_path is not None and best_metric is None:
            raise ValueError("checkpoint_path requires best_metric")

        best = getattr(self, "best_checkpoint", None)
        if best_metric is not None:
            if best is not None and best["metric"] != best_metric:
                best = None
                self.best_checkpoint = None
            if checkpoint_path is not None:
                checkpoint_path = Path(checkpoint_path)
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                if best is not None:
                    self._save_checkpoint(best, checkpoint_path)

        live_display = plotter._live_display() if plotter is not None else nullcontext()
        with live_display as update_display:
            for step in range(epochs):
                epoch = len(self.metrics["train"]) + 1
                train_metrics = self._run_split(self.train_loader, training=True)
                val_metrics = self._run_split(self.val_loader)
                if best_metric is not None:
                    score = val_metrics[best_metric]
                    improved = best is None or (
                        score < best["score"] if best_metric == "Loss" else score > best["score"]
                    )
                    if isfinite(score) and improved:
                        best = {
                            "epoch": epoch,
                            "metric": best_metric,
                            "score": score,
                            "model_state_dict": self._copy_model_state(),
                        }
                        if checkpoint_path is not None:
                            self._save_checkpoint(best, checkpoint_path)
                        self.best_checkpoint = best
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

    def _copy_model_state(self):
        state = self.model.state_dict()
        for name, value in state.items():
            state[name] = (
                value.detach().to("cpu", copy=True)
                if isinstance(value, torch.Tensor) else deepcopy(value)
            )
        return state

    @staticmethod
    def _save_checkpoint(checkpoint, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary_path = Path(file.name)
        try:
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def get_metrics(self, model_name: str) -> dict:
        """Return the recorded metrics grouped under the model name."""
        return {model_name: self.metrics}

    def save_last(self, path: Union[str, Path]) -> None:
        """Save the current model weights and the number of completed epochs."""
        self._save_checkpoint({
            "epoch": len(self.metrics["train"]),
            "model_state_dict": self._copy_model_state(),
        }, path)

    def save_best(self, path: Union[str, Path]) -> None:
        """Save the checkpoint selected by the validation metric."""
        best = getattr(self, "best_checkpoint", None)
        if best is None:
            raise ValueError("No best checkpoint. Train with best_metric first.")
        self._save_checkpoint(best, path)

    def save_metrics(self, path: Union[str, Path]) -> None:
        """Save the full metric history, including confusion matrices, on CPU."""
        metrics = {
            split: [
                {
                    name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                    for name, value in record.items()
                }
                for record in history
            ]
            for split, history in self.metrics.items()
        }
        self._save_checkpoint(metrics, path)

    def evaluate(
        self, split: str = "test", *, use_best: bool = False,
        error_pair: Optional[tuple[int, int]] = None, max_examples: int = 12,
        collect_errors: bool = False,
    ):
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
        if error_pair is not None:
            actual, predicted = error_pair
            if actual == predicted or min(actual, predicted) < 0:
                raise ValueError("error_pair requires two different, non-negative class indices")
            if max_examples < 1:
                raise ValueError("max_examples must be at least 1")

        with self._evaluation_weights(use_best):
            return self._run_split(
                loader, error_pair=error_pair, max_examples=max_examples,
                collect_errors=collect_errors,
            )

    def predict(
        self, dataset: Union[Dataset, DataLoader], *, batch_size: int = 48, use_best: bool = True
    ) -> torch.Tensor:
        """Return CPU class indices in iteration order for images or (image, ID) pairs."""
        loader = dataset if isinstance(dataset, DataLoader) else DataLoader(
            dataset, batch_size=batch_size, shuffle=False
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
            current_state = self._copy_model_state()

        was_training = self.model.training
        try:
            if use_best:
                self.model.load_state_dict(best["model_state_dict"])
            yield
        finally:
            if current_state is not None:
                self.model.load_state_dict(current_state)
            self.model.train(was_training)

    def _training_loss(self, logits, targets, loader, loss_fn):
        if self.pseudo_loss_weight is None:
            return loss_fn(logits, targets)

        pseudo_count = getattr(loader, "pseudo_batch_size", 0)
        if not isinstance(pseudo_count, int) or not 0 < pseudo_count < targets.shape[0]:
            raise ValueError("Pseudo-label training needs pseudo_batch_size and both kinds of examples in each batch")
        original_loss = loss_fn(logits[:-pseudo_count], targets[:-pseudo_count])
        pseudo_loss = loss_fn(logits[-pseudo_count:], targets[-pseudo_count:])
        return original_loss + self.pseudo_loss_weight * pseudo_loss

    def _run_split(
        self, loader: DataLoader, training: bool = False, *,
        error_pair: Optional[tuple[int, int]] = None, max_examples: int = 12,
        collect_errors: bool = False,
    ):
        self.model.train(training)
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        sample_count = 0
        confusion = None
        examples = []
        errors_by_pair = {}
        class_examples = {}

        with torch.set_grad_enabled(training):
            for images, targets in loader:
                images = images.to(self.device, non_blocking=loader.pin_memory)
                targets = targets.to(self.device, non_blocking=loader.pin_memory)

                if training:
                    self.optimizer.zero_grad()
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                    logits = self.model(images)
                    if training:
                        loss = self._training_loss(logits, targets, loader, self.loss_fn)
                    else:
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
                if collect_errors:
                    pairs = torch.stack((targets, predictions), dim=1).tolist()
                    for (actual, predicted), image in zip(pairs, images.detach().cpu()):
                        class_examples.setdefault(actual, []).append(image)
                        if actual != predicted:
                            errors_by_pair.setdefault((actual, predicted), []).append(image)
                if error_pair is not None and len(examples) < max_examples:
                    actual, predicted = error_pair
                    matches = (targets == actual) & (predictions == predicted)
                    selected = images[matches][:max_examples - len(examples)]
                    examples.extend(selected.detach().cpu().unbind())
                indices = targets * n_classes + predictions
                if confusion is None:
                    confusion = indices.new_zeros((n_classes, n_classes))
                if indices.device.type in ("cpu", "cuda"):
                    confusion.view(-1).scatter_add_(0, indices, torch.ones_like(indices))
                else:
                    confusion += torch.bincount(
                        indices, minlength=n_classes ** 2
                    ).reshape(n_classes, n_classes)

        if sample_count == 0:
            raise ValueError("Cannot calculate metrics for an empty loader")

        true_positives = confusion.diag().double()
        recall = true_positives / confusion.sum(dim=1).clamp_min(1)
        precision = true_positives / confusion.sum(dim=0).clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(
            torch.finfo(precision.dtype).tiny
        )

        metrics = {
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
        if error_pair is not None:
            actual, predicted = error_pair
            if max(error_pair) >= confusion.size(0):
                raise ValueError("error_pair contains a class index outside model outputs")
            metrics["error_examples"] = {
                "actual": actual,
                "predicted": predicted,
                "count": int(confusion[actual, predicted].item()),
                "images": examples,
            }
        if collect_errors:
            metrics["errors_by_pair"] = errors_by_pair
            metrics["class_examples"] = class_examples
        return metrics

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

    @contextmanager
    def _live_display(self):
        from IPython import get_ipython
        from IPython.display import Image

        displays = {}

        def update_inline(*, final):
            self._update_display(displays)

        if type(self) is not MetricsPlotter or getattr(get_ipython(), "kernel", None) is None:
            yield update_inline
            return

        try:
            renderer = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        except OSError:
            yield update_inline
            return

        with renderer:
            pending = None
            background = True

            def show_rendered(result):
                figures = {split: Image(data=png) for split, png in result.items()}
                self._show_figures(figures, displays)

            def update(*, final):
                nonlocal pending, background
                if background:
                    try:
                        if pending is not None:
                            if not final and not pending.done():
                                return
                            show_rendered(pending.result())
                        pending = renderer.submit(_render_metric_plots, self._plot_history())
                        if final:
                            show_rendered(pending.result())
                        return
                    except (BrokenProcessPool, OSError):
                        background = False
                update_inline(final=final)

            yield update

    def _plot_history(self):
        fields = ("epoch", *self.metric_names)
        return {
            model: {
                split: [{name: record[name] for name in fields} for record in history[split]]
                for split in ("train", "val", "test") if history.get(split)
            }
            for model, history in self.metrics_by_model.items()
        }

    def _update_display(self, displays):
        with plt.ioff():
            figures = self.plot(show=False)
        try:
            self._show_figures(figures, displays)
        finally:
            for figure in figures.values():
                plt.close(figure)

    @staticmethod
    def _show_figures(figures, displays):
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
        self, model_name: str, split: str = "val", class_names=None, *, top_n: Optional[int] = None
    ):
        """Rank classes by total errors and optionally return only the first top_n."""
        record = self._latest_record(model_name, split)
        return self._summarize_confusion(record["confusion_matrix"], class_names, top_n)

    @staticmethod
    def _summarize_confusion(confusion, class_names, top_n=None):
        if top_n is not None and top_n < 0:
            raise ValueError("top_n must be non-negative")
        counts = confusion.detach().cpu().numpy()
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
    def display_error_examples(evaluation, class_names=None, *, value_range=(-1.0, 1.0)):
        """Show the input images behind one cell of an evaluation confusion matrix."""
        examples = evaluation["error_examples"]
        images = examples["images"]
        names = range(evaluation["confusion_matrix"].size(0)) if class_names is None else class_names
        pair = f"{names[examples['actual']]} → {names[examples['predicted']]}"
        if not images:
            print(f"{pair} · ошибок: 0")
            return None

        low, high = value_range
        if high <= low:
            raise ValueError("value_range must be increasing")
        columns = min(4, len(images))
        rows = (len(images) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(3 * columns, 3 * rows))
        fig.suptitle(f"{pair} · показано {len(images)} из {examples['count']}")
        for ax in axes.flat:
            ax.axis("off")
        for ax, image in zip(axes.flat, images):
            image = ((image.float() - low) / (high - low)).clamp(0, 1)
            if image.size(0) == 1:
                ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(image.permute(1, 2, 0))
        fig.tight_layout()
        plt.show()
        return fig

    @staticmethod
    def display_confusion_dict(
        confusions=None, cached_dataset=None, class_names=None, *,
        evaluation=None, top_n=None, value_range=(-1.0, 1.0),
    ):
        """Show class summaries with one preview per class."""
        from base64 import b64encode
        from html import escape
        from io import BytesIO

        from IPython.display import HTML, display
        from torchvision.transforms.functional import to_pil_image

        first_image = {}
        if evaluation is None:
            images, labels = cached_dataset.tensors
            for index, label in enumerate(labels.tolist()):
                first_image.setdefault(label, images[index])
        else:
            low, high = value_range
            if high <= low:
                raise ValueError("value_range must be increasing")
            first_image = {index: images[0] for index, images in evaluation["class_examples"].items()}
            confusion = evaluation["confusion_matrix"]
            if class_names is None:
                class_names = range(confusion.size(0))
            confusions = MetricsPlotter._summarize_confusion(confusion, class_names, top_n)
        class_indices = {name: index for index, name in enumerate(class_names)}
        thumbnails = {}

        def thumbnail(image, name):
            image = image.detach().cpu()
            if evaluation is not None:
                image = ((image.float() - low) / (high - low)).clamp(0, 1)
            picture = to_pil_image(image)
            picture.thumbnail((96, 96))
            with BytesIO() as buffer:
                picture.save(buffer, format="JPEG")
                encoded = b64encode(buffer.getvalue()).decode("ascii")
            return (
                f'<img src="data:image/jpeg;base64,{encoded}" alt="{name}" '
                'style="width:96px;height:96px;object-fit:contain">'
            )

        def class_card(key, error_count=None):
            index = class_indices[key] if isinstance(key, str) else key
            name = escape(str(class_names[index]))
            if index not in thumbnails:
                if index in first_image:
                    thumbnails[index] = thumbnail(first_image[index], name)
                else:
                    thumbnails[index] = '<div style="height:96px">Фото нет</div>'

            count = "" if error_count is None else f"<br>Ошибок: {error_count}"
            return (
                '<div style="width:112px;text-align:center;overflow-wrap:anywhere">'
                f'{thumbnails[index]}<br>{name}{count}</div>'
            )

        sections = []
        for actual, details in confusions.items():
            if evaluation is not None and not details["confused_with"]:
                continue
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
                '<div style="flex:1;min-width:230px"><strong>С чем перепутала модель</strong>'
                '<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:8px">'
                f'{cards or "Ошибок нет"}</div></div></div></section>'
            )
        display(HTML("".join(sections) or "<p>Нет классов для вывода.</p>"))


def _render_metric_plots(history):
    plt.switch_backend("Agg")
    figures = MetricsPlotter(history).plot(show=False)
    images = {}
    try:
        for split, figure in figures.items():
            with BytesIO() as buffer:
                figure.savefig(buffer, format="png")
                images[split] = buffer.getvalue()
    finally:
        for figure in figures.values():
            plt.close(figure)
    return images
