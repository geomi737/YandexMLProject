# pseudo.py

Модуль [`training_utils/pseudo.py`](../../training_utils/pseudo.py) отвечает за подмешивание псевдоразмеченных примеров в обучающие батчи и взвешивание их вклада в функцию потерь.

## MixedBatchLoader

`MixedBatchLoader(original_loader, pseudo, *, pseudo_batch_size=4, sampling_power=0.75)` добавляет к каждому батчу из `original_loader` ровно `pseudo_batch_size` примеров из `pseudo`.

- `pseudo` должен возвращать пары `(image, target)` и иметь атрибут `targets` (метки классов).
- Выборка псевдопримеров идёт с возвращением через `WeightedRandomSampler` с весами `count ** (-sampling_power)` — редкие классы выбираются чаще.
- Число шагов за эпоху задаётся длиной `original_loader`.
- Сид генератора псевдопримеров на каждой эпохе детерминированно выводится через `sha256` от состояния RNG исходного загрузчика, не сдвигая сам генератор.

### Свойства и методы
- `pseudo_batch_size` — число псевдопримеров в хвосте каждого объединённого батча.
- `batches()` — возвращает итератор пар `((images, labels), (pseudo_images, pseudo_labels))`.
- `__iter__()` — склеивает оба батча через `torch.cat` и отдаёт `(images, labels)`.

## `compute_pseudo_weighted_loss`

`compute_pseudo_weighted_loss(logits, targets, loader, loss_fn, pseudo_loss_weight)` разделяет батч на размеченную часть (`[:-pseudo_count]`) и псевдоразмеченный хвост (`[-pseudo_count:]`), возвращая:

```text
loss_fn(размеченные) + pseudo_loss_weight * loss_fn(псевдопримеры)
```

Если у `loader` отсутствует корректный `pseudo_batch_size` или в батче нет примеров обоих типов, поднимается `ValueError`.

## Пример использования

```python
from training_utils import DataModel, MixedBatchLoader

fit_dl = MixedBatchLoader(train_dl, pseudo_dataset, pseudo_batch_size=4, sampling_power=0.75)
trainer = DataModel(model, fit_dl, val_dl, optimizer, loss_fn, pseudo_loss_weight=0.2)
trainer.train(20, best_metric="F1 macro")
```
