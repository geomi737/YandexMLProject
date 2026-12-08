Т# metrics.py

Модуль [`training_utils/metrics.py`](../../training_utils/metrics.py) отвечает за расчёт классификационных метрик, накопление матрицы ошибок и её текстовую сводку.

## Константы и функции

### `METRIC_NAMES`
Кортеж всех скалярных метрик, используемых в `DataModel` и `MetricsPlotter`:

`("Loss", "Accuracy", "Recall macro", "Precision macro", "F1 macro", "dF1", "hR", "hP")`

### `harmonic_mean(scores, eps=1e-6) -> float`
Вычисляет сглаженное среднее гармоническое по вектору метрик классов. Подробнее о формулах — в [HarmonicMetrics.md](../HarmonicMetrics.md).

### `ConfusionAccumulator`
Накапливает матрицу ошибок (строки — истинные классы, столбцы — предсказанные) по батчам:

- `update(targets, predictions, n_classes)` — добавляет текущий батч в матрицу (`scatter_add_` на CPU/CUDA, `bincount` на остальных устройствах).
- `compute_metrics(avg_loss, sample_count) -> dict` — возвращает словарь метрик:

| Ключ | Значение |
| --- | --- |
| `Loss` | Переданный средний лосс по выборке. |
| `Accuracy` | Доля верных предсказаний. |
| `Recall macro`, `Precision macro`, `F1 macro` | Средние арифметические метрик по классам. |
| `dF1`, `hR`, `hP` | Сглаженные средние гармонические F1, recall и precision по классам. |
| `confusion_matrix` | Тензор счётчиков формы `[n_classes, n_classes]`. |

При нулевом знаменателе метрика для класса равна `0`. При пустой выборке (`sample_count == 0`) выбрасывается `ValueError`.

### `summarize_confusion(confusion, class_names=None, top_n=None) -> dict`
Сортирует классы по убыванию абсолютного числа ошибок и возвращает для каждого класса (или первых `top_n`):
- `support` — число примеров истинного класса;
- `recall`, `precision` — значения для данного класса;
- `confused_with` — словарь `{предсказанный_класс: число_ошибок}`, отсортированный по убыванию.

Если передан `class_names`, требуется ровно одно уникальное имя на класс; отрицательный `top_n` вызывает `ValueError`.
