# training_utils

Пакет [`training_utils`](../../training_utils/__init__.py) содержит утилиты для многоклассовой классификации изображений на PyTorch: обучение, расчёт метрик, сохранение чекпоинтов, работу с псевдоразметкой, построение графиков и анализ ошибок.

## Модули

| Модуль | Документация | Назначение |
| --- | --- | --- |
| [`trainer.py`](../../training_utils/trainer.py) | [trainer.md](trainer.md) | `DataModel` — цикл обучения, валидация, оценка (`evaluate`) и инференс (`predict`). |
| [`metrics.py`](../../training_utils/metrics.py) | [metrics.md](metrics.md) | `METRIC_NAMES`, `ConfusionAccumulator`, `harmonic_mean`, `summarize_confusion`. |
| [`checkpoints.py`](../../training_utils/checkpoints.py) | [checkpoints.md](checkpoints.md) | Копирование весов на CPU, атомарное сохранение чекпоинтов и сравнение метрик. |
| [`pseudo.py`](../../training_utils/pseudo.py) | [pseudo.md](pseudo.md) | `MixedBatchLoader` и взвешивание функции потерь `compute_pseudo_weighted_loss`. |
| [`plotter.py`](../../training_utils/plotter.py) | [plotter.md](plotter.md) | `MetricsPlotter` — графики метрик по эпохам и матрица ошибок. |
| [`live_display.py`](../../training_utils/live_display.py) | [live_display.md](live_display.md) | Фоновый рендеринг графиков для Jupyter в отдельном процессе. |
| [`errors.py`](../../training_utils/errors.py) | [errors.md](errors.md) | Коллекторы ошибок и визуализация проблемных примеров в Jupyter/Matplotlib. |
| [`ensemble.py`](../../training_utils/ensemble.py) | [ensemble.md](ensemble.md) | `ModelEnsemble` — `nn.Module`-обёртка для soft-voting ансамбля поверх `DataModel`. |

## Быстрый старт

```python
from training_utils import DataModel, MetricsPlotter

trainer = DataModel(
    model, train_loader, val_loader,
    optimizer=optimizer,
    loss_fn=loss_fn,
    test_loader=test_loader,
)
plotter = MetricsPlotter(trainer.get_metrics("baseline"))
trainer.train(epochs=5, plotter=plotter, best_metric="F1 macro", checkpoint_path="best.pt")

plotter.plot("baseline")
plotter.plot_confusion("baseline", class_names=class_names)
```

Для обратной совместимости со старыми ноутбуками основные классы также реэкспортируются из [TrainingUtils.py](../../TrainingUtils.py).
