# errors.py

Модуль [`training_utils/errors.py`](../../training_utils/errors.py) отвечает за сбор примеров ошибок во время `DataModel.evaluate()` и их визуализацию в Matplotlib и Jupyter.

## Коллекторы ошибок

Коллекторы подключаются автоматически через `build_error_collectors(error_pair, max_examples, collect_errors)` при вызове `DataModel.evaluate(...)`:

### `PairErrorCollector(actual, predicted, max_examples=12)`
Собирает до `max_examples` входных изображений на CPU, для которых истинный класс равен `actual`, а предсказанный — `predicted`. В результат оценки добавляется ключ `error_examples`:
- `actual`, `predicted` — индексы классов;
- `count` — общее число таких ошибок за проход;
- `images` — список собранных тензоров изображений.

### `AllErrorsCollector()`
За один проход сохраняет на CPU все входные изображения:
- `errors_by_pair` — словарь `{(actual, predicted): [image, ...]}` только для ошибочных предсказаний;
- `class_examples` — словарь `{actual: [image, ...]}` для всех примеров выборки.

## Визуализация

### `display_error_examples(evaluation, class_names=None, *, value_range=(-1.0, 1.0))`
Отображает сетку изображений из `evaluation["error_examples"]` в Matplotlib, нормируя пиксели из `value_range` в `[0, 1]`.

```python
from training_utils import display_error_examples

pair = (class_names.index("Подсолнух"), class_names.index("Нарцисс"))
result = trainer.evaluate("val", use_best=True, error_pair=pair)
display_error_examples(result, class_names)
```

### `display_confusion_dict(confusions=None, cached_dataset=None, class_names=None, *, evaluation=None, top_n=None, value_range=(-1.0, 1.0))`
Рисует HTML-карточки в Jupyter (требуются `IPython` и `torchvision`): слева — превью истинного класса и его `support`/`recall`/`precision`, справа — превью классов, с которыми модель его перепутала, и счётчики ошибок.

Поддерживает два режима вызова:
1. **По результату `evaluate(..., collect_errors=True)`** (рекомендуемый):
   ```python
   from training_utils import display_confusion_dict

   result = trainer.evaluate("val", collect_errors=True)
   display_confusion_dict(class_names=class_names, evaluation=result, top_n=10)
   ```
2. **По `confusion_dict` и кешированному `TensorDataset`** (режим совместимости):
   ```python
   confusions = plotter.confusion_dict("baseline", class_names=class_names, top_n=10)
   display_confusion_dict(confusions, cached_dataset, class_names)
   ```
