# trainer.py

Модуль [`training_utils/trainer.py`](../../training_utils/trainer.py) реализует класс `DataModel` — основной оркестратор обучения, валидации, оценки и инференса моделей PyTorch.

## DataModel

### Параметры конструктора

| Параметр | Назначение |
| --- | --- |
| `model` | Модель `torch.nn.Module`, возвращающая логиты формы `[размер батча, число классов]`. |
| `train_loader` | `DataLoader` (или совместимый итератор, например `MixedBatchLoader`) для обучения. |
| `val_loader` | `DataLoader` для валидации после каждой эпохи. |
| `optimizer` | Готовый оптимизатор PyTorch, созданный для параметров `model`. |
| `loss_fn` | Функция или `nn.Module`, принимающая `(logits, targets)` и возвращающая скалярный тензор. |
| `test_loader=None` | Необязательный `DataLoader` для тестирования. |
| `device` | Строка или `torch.device`. По умолчанию используется CUDA при наличии, иначе CPU. |
| `pseudo_loss_weight=None` | Неотрицательный конечный коэффициент веса для псевдопримеров в батче (см. [pseudo.md](pseudo.md)). |

При инициализации `DataModel` переносит `model` (и `loss_fn`, если это `nn.Module`) на `device`. Прямой проход выполняется с `torch.autocast` в режиме `bfloat16`.

### Методы

- `train(epochs, *, plotter=None, best_metric=None, checkpoint_path=None)` — обучает модель указанное число эпох. После каждой эпохи добавляет записи в `metrics["train"]` и `metrics["val"]`, а после последней эпохи каждого вызова (если задан `test_loader`) — в `metrics["test"]`. Повторный вызов продолжает обучение со сквозной нумерацией эпох. При передаче `plotter` обновляет графики в реальном времени (см. [live_display.md](live_display.md)).
- `evaluate(split="test", *, use_best=False, error_pair=None, max_examples=12, collect_errors=False)` — оценивает модель на `"train"`, `"val"` или `"test"` без градиентов и без записи в историю. При `use_best=True` временно загружает веса из `best_checkpoint` и восстанавливает текущие веса и режим `model.training` после прохода. Параметры `error_pair` и `collect_errors` подключают коллекторы из [errors.md](errors.md).
- `predict(dataset, *, batch_size=48, use_best=True)` — принимает `Dataset` или `DataLoader` (тензоры изображений или пары `(image, Id)`) и возвращает одномерный CPU-тензор предсказанных классов `torch.long`. По умолчанию использует веса лучшей эпохи.
- `get_metrics(model_name)` — возвращает `{model_name: self.metrics}`. Словарь ссылается на живую историю `self.metrics`, поэтому последующие вызовы `train()` дополняют его автоматически.
- `save_last(path)`, `save_best(path)`, `save_metrics(path)` — сохраняют веса/историю на диск через атомарную запись из [checkpoints.md](checkpoints.md).

### Выбор лучшей эпохи

`best_metric` задаёт имя метрики валидации из [`METRIC_NAMES`](metrics.md). Для `"Loss"` выбирается минимум, для остальных метрик — максимум; равные значения сохраняют более раннюю эпоху. Смена `best_metric` при повторном вызове `train()` начинает новый отбор.

```python
from training_utils import DataModel

trainer = DataModel(model, train_loader, val_loader, optimizer, loss_fn, test_loader=test_loader)
trainer.train(30, best_metric="Recall macro", checkpoint_path="results/best.pt")

best_val = trainer.evaluate("val", use_best=True)
preds = trainer.predict(test_loader, use_best=True)
```
