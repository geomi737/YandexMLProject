# plotter.py

Модуль [`training_utils/plotter.py`](../../training_utils/plotter.py) реализует класс `MetricsPlotter` для визуализации истории обучения и анализа матрицы ошибок.

## MetricsPlotter

Конструктор `MetricsPlotter(metrics_by_model, *more_models)` принимает один или несколько словарей формата `{model_name: {"train": [...], "val": [...], "test": [...]}}` (например, из `DataModel.get_metrics()`). Имена моделей должны быть уникальными — дубликаты вызывают `ValueError`.

### Методы

| Метод | Описание |
| --- | --- |
| `plot(*model_names, show=True) -> dict` | Строит сетку `4×2` для всех метрик из [`METRIC_NAMES`](metrics.md) по каждому непустому сплиту (`train`, `val`, `test`). Без аргументов отображает все зарегистрированные модели. Возвращает `{split: Figure}`. |
| `plot_confusion(model_name, split="val", class_names=None)` | Рисует матрицу ошибок последней записанной эпохи. Диагональ подсвечивается зелёным (доля верных), ошибки — красным (доля от всех примеров истинного класса). В интерактивном окне `format_coord` показывает пару классов, счётчик и процент. |
| `confusion_dict(model_name, split="val", class_names=None, *, top_n=None) -> dict` | Возвращает сводку по последней матрице ошибок через [`summarize_confusion`](metrics.md). |
| `display_error_examples(...)` | Статический алиас на [`display_error_examples`](errors.md). |
| `display_confusion_dict(...)` | Статический алиас на [`display_confusion_dict`](errors.md). |

Методы анализа матрицы поднимают `KeyError` при неизвестном имени модели и `ValueError` при отсутствии записей для выбранного сплита.

## Сравнение нескольких моделей

```python
from training_utils import MetricsPlotter

plotter = MetricsPlotter(
    grayscale_dm.get_metrics("Grayscale"),
    rgb_dm.get_metrics("RGB"),
)

plotter.plot("Grayscale", "RGB")
plotter.plot_confusion("RGB", split="val", class_names=class_names)
top_errors = plotter.confusion_dict("RGB", split="val", class_names=class_names, top_n=5)
```

Если передать `plotter` в `DataModel.train(..., plotter=plotter)`, графики всех зарегистрированных моделей будут обновляться по ходу эпох (см. [live_display.md](live_display.md)).
