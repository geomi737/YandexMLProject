# checkpoints.py

Модуль [`training_utils/checkpoints.py`](../../training_utils/checkpoints.py) содержит утилиты для копирования весов модели, проверки улучшения метрики и безопасного сохранения чекпоинтов на диск.

## Функции

### `copy_model_state(model) -> dict`
Возвращает отсоединённую от графа копию `model.state_dict()` на CPU (тензоры копируются через `.detach().to("cpu", copy=True)`, прочие значения — через `deepcopy`).

### `save_checkpoint(payload, path) -> None`
Атомарно записывает произвольный PyTorch-объект в `path`:
1. Создаёт родительские директории при необходимости.
2. Записывает файл во временный файл в той же директории.
3. Заменяет целевой файл через `Path.replace()`, гарантируя отсутствие битых файлов при прерывании записи.

### `is_metric_improved(score, best, metric_name) -> bool`
Проверяет, улучшил ли новый `score` текущий лучший чекпоинт `best`:
- возвращает `False`, если `score` не является конечным числом (`NaN`/`inf`);
- возвращает `True`, если `best is None`;
- для `"Loss"` проверяет `score < best["score"]`, для остальных метрик — `score > best["score"]`.

### `metrics_to_cpu(metrics) -> dict`
Переносит все тензоры (например, `confusion_matrix`) внутри истории метрик `{"train": [...], "val": [...], "test": [...]}` на CPU перед сохранением.

## Пример загрузки сохранённых файлов

```python
import torch

last = torch.load("results/resnet_last.pt", map_location="cpu", weights_only=True)
best = torch.load("results/resnet_best.pt", map_location="cpu", weights_only=True)
history = torch.load("results/resnet_metrics.pt", map_location="cpu", weights_only=True)

model.load_state_dict(best["model_state_dict"])
```

Состояние оптимизатора в чекпоинт не сохраняется.
