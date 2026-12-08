"""Error example collection during evaluation and visual error analysis helpers."""

from base64 import b64encode
from dataclasses import dataclass
from html import escape
from io import BytesIO
from typing import Optional

import torch
from matplotlib import pyplot as plt

from .metrics import summarize_confusion


class PairErrorCollector:
    """Collect up to max_examples input images for a specific (actual, predicted) pair."""

    def __init__(self, actual: int, predicted: int, max_examples: int = 12) -> None:
        if actual == predicted or min(actual, predicted) < 0:
            raise ValueError("error_pair requires two different, non-negative class indices")
        if max_examples < 1:
            raise ValueError("max_examples must be at least 1")
        self.actual = actual
        self.predicted = predicted
        self.max_examples = max_examples
        self.images: list[torch.Tensor] = []

    def collect(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
        predictions: torch.Tensor,
    ) -> None:
        remaining = self.max_examples - len(self.images)
        if remaining <= 0:
            return
        matches = (targets == self.actual) & (predictions == self.predicted)
        selected = images[matches][:remaining]
        self.images.extend(selected.detach().cpu().unbind())

    def finalize(self, confusion: torch.Tensor) -> dict:
        if max(self.actual, self.predicted) >= confusion.size(0):
            raise ValueError("error_pair contains a class index outside model outputs")
        return {
            "error_examples": {
                "actual": self.actual,
                "predicted": self.predicted,
                "count": int(confusion[self.actual, self.predicted].item()),
                "images": self.images,
            }
        }


class AllErrorsCollector:
    """Collect all misclassified images by (actual, predicted) and all images by actual class."""

    def __init__(self) -> None:
        self.errors_by_pair: dict[tuple[int, int], list[torch.Tensor]] = {}
        self.class_examples: dict[int, list[torch.Tensor]] = {}

    def collect(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
        predictions: torch.Tensor,
    ) -> None:
        pairs = torch.stack((targets, predictions), dim=1).tolist()
        for (actual, predicted), image in zip(pairs, images.detach().cpu()):
            self.class_examples.setdefault(actual, []).append(image)
            if actual != predicted:
                self.errors_by_pair.setdefault((actual, predicted), []).append(image)

    def finalize(self, confusion: torch.Tensor) -> dict:
        return {
            "errors_by_pair": self.errors_by_pair,
            "class_examples": self.class_examples,
        }


def build_error_collectors(
    error_pair: Optional[tuple[int, int]] = None,
    max_examples: int = 12,
    collect_errors: bool = False,
) -> list:
    """Build active error collectors for an evaluation pass."""
    collectors = []
    if collect_errors:
        collectors.append(AllErrorsCollector())
    if error_pair is not None:
        actual, predicted = error_pair
        collectors.append(PairErrorCollector(actual, predicted, max_examples))
    return collectors


def _normalize_image(image: torch.Tensor, value_range: tuple[float, float]) -> torch.Tensor:
    low, high = value_range
    if high <= low:
        raise ValueError("value_range must be increasing")
    return ((image.float() - low) / (high - low)).clamp(0, 1)


def display_error_examples(
    evaluation: dict,
    class_names=None,
    *,
    value_range: tuple[float, float] = (-1.0, 1.0),
):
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
        normalized = _normalize_image(image, value_range)
        if normalized.size(0) == 1:
            ax.imshow(normalized[0], cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(normalized.permute(1, 2, 0))
    fig.tight_layout()
    plt.show()
    return fig


@dataclass
class _ConfusionView:
    confusions: dict
    class_names: object
    first_image: dict[int, torch.Tensor]
    value_range: Optional[tuple[float, float]]
    skip_without_errors: bool


def _prepare_confusion_view(
    confusions,
    cached_dataset,
    class_names,
    evaluation,
    top_n,
    value_range: tuple[float, float],
) -> _ConfusionView:
    if evaluation is not None:
        low, high = value_range
        if high <= low:
            raise ValueError("value_range must be increasing")
        confusion = evaluation["confusion_matrix"]
        resolved_names = range(confusion.size(0)) if class_names is None else class_names
        first_image = {
            index: images[0]
            for index, images in evaluation["class_examples"].items()
        }
        return _ConfusionView(
            confusions=summarize_confusion(confusion, resolved_names, top_n),
            class_names=resolved_names,
            first_image=first_image,
            value_range=value_range,
            skip_without_errors=True,
        )

    images, labels = cached_dataset.tensors
    first_image: dict[int, torch.Tensor] = {}
    for index, label in enumerate(labels.tolist()):
        first_image.setdefault(label, images[index])
    return _ConfusionView(
        confusions=confusions,
        class_names=class_names,
        first_image=first_image,
        value_range=None,
        skip_without_errors=False,
    )


def _encode_thumbnail(
    image: torch.Tensor,
    alt_name: str,
    value_range: Optional[tuple[float, float]],
) -> str:
    from torchvision.transforms.functional import to_pil_image

    tensor = image.detach().cpu()
    if value_range is not None:
        tensor = _normalize_image(tensor, value_range)
    picture = to_pil_image(tensor)
    picture.thumbnail((96, 96))
    with BytesIO() as buffer:
        picture.save(buffer, format="JPEG")
        encoded = b64encode(buffer.getvalue()).decode("ascii")
    return (
        f'<img src="data:image/jpeg;base64,{encoded}" alt="{alt_name}" '
        'style="width:96px;height:96px;object-fit:contain">'
    )


def display_confusion_dict(
    confusions=None,
    cached_dataset=None,
    class_names=None,
    *,
    evaluation=None,
    top_n=None,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> None:
    """Show class summaries with one preview per class in Jupyter."""
    from IPython.display import HTML, display

    view = _prepare_confusion_view(
        confusions, cached_dataset, class_names, evaluation, top_n, value_range
    )
    class_indices = {name: index for index, name in enumerate(view.class_names)}
    thumbnails: dict[int, str] = {}

    def render_card(key, error_count=None) -> str:
        index = class_indices[key] if isinstance(key, str) else key
        name = escape(str(view.class_names[index]))
        if index not in thumbnails:
            if index in view.first_image:
                thumbnails[index] = _encode_thumbnail(
                    view.first_image[index], name, view.value_range
                )
            else:
                thumbnails[index] = '<div style="height:96px">Фото нет</div>'

        count_html = "" if error_count is None else f"<br>Ошибок: {error_count}"
        return (
            '<div style="width:112px;text-align:center;overflow-wrap:anywhere">'
            f"{thumbnails[index]}<br>{name}{count_html}</div>"
        )

    sections = []
    for actual, details in view.confusions.items():
        if view.skip_without_errors and not details["confused_with"]:
            continue
        cards = "".join(
            render_card(other, count) for other, count in details["confused_with"].items()
        )
        sections.append(
            '<section style="margin:14px 0;padding:12px;border:1px solid #8886;border-radius:8px">'
            '<div style="display:flex;align-items:flex-start;gap:16px;flex-wrap:wrap">'
            f"{render_card(actual)}"
            "<div><strong>Истинный класс</strong><br>"
            f'support: {details["support"]}<br>'
            f'recall: {details["recall"]:.2f}<br>'
            f'precision: {details["precision"]:.2f}</div>'
            '<div style="flex:1;min-width:230px"><strong>С чем перепутала модель</strong>'
            '<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:8px">'
            f'{cards or "Ошибок нет"}</div></div></div></section>'
        )

    display(HTML("".join(sections) or "<p>Нет классов для вывода.</p>"))
