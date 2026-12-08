# ensemble.py

Модуль [`training_utils/ensemble.py`](../../training_utils/ensemble.py) реализует лёгкую `nn.Module`-обёртку `ModelEnsemble`, которая объединяет несколько моделей классификации через усреднение вероятностей в log-пространстве и напрямую совместима с `DataModel` и `MetricsPlotter`.

## ModelEnsemble

### Конструктор

`ModelEnsemble(models, *, weights=None)`

- `models` — непустая коллекция моделей `nn.Module`, принимающих одинаковый вход и возвращающих логиты формы `[размер батча, число классов]`.
- `weights` — необязательные неотрицательные конечные веса (нормируются на сумму `1`). По умолчанию веса равные.

### `forward(images)`
Вычисляет логарифм взвешенного среднего вероятностей (численно устойчивый soft voting):

```text
log( sum_i w_i * softmax(model_i(images)) )
```

Поскольку выход — это лог-вероятности, модель передаётся в `DataModel` с `nn.NLLLoss()`.

### Вспомогательные методы

- `ModelEnsemble.from_trainers(trainers, *, use_best=True, weights=None)` — собирает ансамбль из обученных объектов `DataModel`, копируя модели (не мутируя исходные тренеры). При `use_best=True` загружает в каждую модель её `best_checkpoint`.
- `ensemble.as_evaluator(val_loader=None, *, test_loader=None, device=None)` — возвращает `DataModel(ensemble, None, val_loader, None, nn.NLLLoss(), test_loader=test_loader, device=device)` для вызова `evaluate()` и `predict()`.

## Пример использования

```python
from training_utils import DataModel, MetricsPlotter, ModelEnsemble

# 1. Сборка из уже обученных DataModel (берёт best_checkpoint каждого)
ensemble = ModelEnsemble.from_trainers([trainer_1, trainer_2, trainer_3])
evaluator = ensemble.as_evaluator(val_loader, test_loader=test_loader)

val_metrics = evaluator.evaluate("val", collect_errors=True)
preds = evaluator.predict(test_loader, use_best=False)

# 2. Или напрямую из nn.Module с весами
ensemble = ModelEnsemble([model_a, model_b], weights=[0.6, 0.4])
evaluator = ensemble.as_evaluator(val_loader)
MetricsPlotter.display_confusion_dict(class_names=class_names, evaluation=val_metrics)
```

> При вызове `evaluator.predict(...)` передавайте `use_best=False`, так как у `evaluator` нет собственного `best_checkpoint` (лучшие веса уже загружены в участников через `from_trainers(..., use_best=True)`).
