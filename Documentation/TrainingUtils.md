# TrainingUtils (устаревший файл)

> [!WARNING]
> **Этот файл устарел.** Модуль [`TrainingUtils.py`](../TrainingUtils.py) был разбит на модульный пакет [`training_utils/`](../training_utils/__init__.py) и оставлен только как фасад обратной совместимости для существующих ноутбуков (`from TrainingUtils import DataModel, MetricsPlotter, MixedBatchLoader`).

Актуальная документация перенесена в [`Documentation/training_utils/`](training_utils/README.md):

- [Обзор пакета `training_utils`](training_utils/README.md)
- [`trainer.py`](training_utils/trainer.md) — `DataModel` (обучение, оценка, инференс)
- [`metrics.py`](training_utils/metrics.md) — `METRIC_NAMES`, `ConfusionAccumulator`, `harmonic_mean`, `summarize_confusion`
- [`checkpoints.py`](training_utils/checkpoints.md) — сохранение чекпоинтов и копирование весов
- [`pseudo.py`](training_utils/pseudo.md) — `MixedBatchLoader` и взвешивание псевдоразметки
- [`plotter.py`](training_utils/plotter.md) — `MetricsPlotter` (графики метрик и матрица ошибок)
- [`live_display.py`](training_utils/live_display.md) — фоновый live-рендеринг графиков в Jupyter
- [`errors.py`](training_utils/errors.md) — коллекторы ошибок и визуализация проблемных примеров
- [`ensemble.py`](training_utils/ensemble.md) — `ModelEnsemble` (обёртка для ансамбля моделей)

В новом коде рекомендуется импортировать напрямую из `training_utils`:

```python
from training_utils import DataModel, MetricsPlotter, MixedBatchLoader
```
