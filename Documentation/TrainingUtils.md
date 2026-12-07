# TrainingUtils

[Модуль `TrainingUtils.py`](../TrainingUtils.py) содержит утилиты многоклассовой классификации изображений. `DataModel` обучает модель PyTorch и собирает метрики. `MixedBatchLoader` добавляет к обучающим батчам псевдоразмеченные примеры. `MetricsPlotter` строит графики по метрикам и показывает, какие классы модель путает.

## MixedBatchLoader

`MixedBatchLoader(train_dl, pseudo_dataset, pseudo_batch_size=4)` добавляет к каждому батчу `train_dl` четыре псевдопримера. Псевдодатасет возвращает пары `(image, target)` и содержит список меток `targets`. Выборка с возвращением использует веса `count ** (-sampling_power)`, где `sampling_power=0.75` по умолчанию. Число шагов за эпоху задаёт исходный загрузчик.

```python
fit_dl = MixedBatchLoader(train_dl, pseudo_dataset, pseudo_batch_size=4)
trainer = DataModel(model, fit_dl, val_dl, optimizer, loss_fn, pseudo_loss_weight=0.2)
```

## DataModel

### Параметры конструктора

| Параметр | Назначение |
| --- | --- |
| `model` | Модель `torch.nn.Module`, возвращающая логиты формы `[размер батча, число классов]`. |
| `train_loader` | `DataLoader` для обучения. |
| `val_loader` | `DataLoader` для валидации после каждой эпохи. |
| `optimizer` | Готовый оптимизатор PyTorch, созданный для параметров `model`. Скорость обучения и `weight_decay` задаются при создании оптимизатора. |
| `loss_fn` | Функция или модуль PyTorch, который принимает `(logits, targets)` и возвращает скалярный тензор, пригодный для обратного прохода. Чтобы метрика `Loss` отражала среднее по объектам, используйте среднее по объектам батча. |
| `test_loader=None` | Необязательный `DataLoader` для тестирования. |
| `device` | Строка или `torch.device`. По умолчанию используется CUDA, если она доступна, иначе CPU. |
| `pseudo_loss_weight=None` | При заданном коэффициенте обучающий батч содержит размеченные примеры и следующие за ними `train_loader.pseudo_batch_size` псевдопримеров. Лосс обучения равен `loss_fn(размеченные) + pseudo_loss_weight * loss_fn(псевдопримеры)`. На валидации и тесте `loss_fn` применяется ко всему батчу. |

Каждый загрузчик выдаёт пары `(images, targets)`. Метки `targets` — одномерный тензор `torch.long` с индексами от `0` до `число классов - 1`. Преобразования изображений и аугментации задаются при подготовке данных. Перед созданием оптимизатора перенесите модель на то же устройство, которое передадите в `DataModel`. При инициализации `DataModel` вызывает `model.to(device)` и переносит `loss_fn`, если это `nn.Module`. Батчи переносятся при каждом проходе. Прямой проход выполняется с `torch.autocast` в режиме `bfloat16`.

### Методы

- `train(epochs, *, plotter=None, best_metric=None, checkpoint_path=None)` обучает модель указанное число эпох. После каждой эпохи добавляет запись в `train` и `val`. Если задан `test_loader`, добавляет запись в `test` после последней эпохи каждого вызова. Повторный вызов продолжает обучение с текущими весами и сквозной нумерацией эпох. При передаче `MetricsPlotter` графики в Jupyter строятся в отдельном процессе. Если он занят, промежуточное обновление пропускается. Если процесс запустить не удаётся, графики строятся в основном процессе. Итоговый график строится по полной истории перед возвратом из метода. Для `epochs < 1` или пустого загрузчика возникает `ValueError`.
- `evaluate(split="test", *, use_best=False, error_pair=None, max_examples=12, collect_errors=False)` оценивает модель на `"train"`, `"val"` или `"test"` без вычисления градиентов. По умолчанию используются текущие веса. При `use_best=True` метод временно загружает веса из `best_checkpoint` и после оценки восстанавливает текущие веса. Возвращает метрики одного прохода без поля `epoch` и без записи в историю. После прохода восстанавливает предыдущий режим модели. Для неизвестного сплита, отсутствующего или пустого загрузчика, а также при запросе лучших весов без чекпоинта возникает `ValueError`.
- `get_metrics(model_name)` возвращает историю в формате `{model_name: {"train": [...], "val": [...], "test": [...]}}`. В словаре используется текущая история модели, поэтому последующие вызовы `train()` дополняют и её.
- `predict(dataset, *, batch_size=48, use_best=True)` принимает датасет или готовый `DataLoader` и возвращает одномерный CPU-тензор индексов классов `torch.long` в порядке обхода. Поддерживаются подготовленные тензоры изображений и пары `(image, Id)`. Параметр `batch_size` применяется при создании загрузчика из датасета. Для готового загрузчика сохраняются его размер батча и порядок выборки. Метод использует веса лучшей эпохи по умолчанию и восстанавливает текущие веса и режим модели после прохода. Для использования текущих весов предусмотрен `use_best=False`. Запрос лучших весов без чекпоинта вызывает `ValueError`.

### Выбор лучшей эпохи

`best_metric` задаёт метрику валидации для выбора эпохи. Для `"Loss"` выбирается минимум, для остальных скалярных метрик — максимум. Равные значения сохраняют более раннюю эпоху. При повторном вызове с той же метрикой сравнение продолжается с найденным результатом. Смена метрики начинает новый отбор.

```python
trainer.train(60, best_metric="Recall macro", checkpoint_path="best.pt")
best = trainer.best_checkpoint
print(best["epoch"], best["metric"], best["score"])
best_val_metrics = trainer.evaluate("val", use_best=True)
predicted_classes = trainer.predict(test_dl, use_best=True)
```

`trainer.best_checkpoint` хранит номер эпохи, имя и значение метрики и копию весов на CPU. При заданном `checkpoint_path` метод `train()` записывает чекпоинт на диск по мере улучшения метрики. `evaluate(..., use_best=True)` и `predict(..., use_best=True)` используют чекпоинт из памяти. Автоматическая оценка теста в конце `train()` использует веса последней эпохи.

### Сохранение результатов

Каждый метод записывает отдельный файл PyTorch по указанному пути, создаёт родительские папки при необходимости и заменяет существующий файл.

- `save_last(path)` записывает словарь с текущими весами на CPU в `model_state_dict` и числом завершённых эпох в `epoch`.
- `save_best(path)` записывает словарь с номером лучшей эпохи в `epoch`, именем метрики в `metric`, её значением в `score` и весами лучшей эпохи на CPU в `model_state_dict`. Формат совпадает с файлом, который записывает `checkpoint_path`. Если обучение ещё не выбрало лучшую эпоху через `best_metric`, метод вызывает `ValueError`.
- `save_metrics(path)` записывает словарь с ключами `train`, `val` и `test` на верхнем уровне. Каждый ключ содержит список записей с номером эпохи, метриками и матрицей ошибок. Тензоры записываются на CPU. Если `test_loader` не задан, список `test` пуст.

После обучения с `best_metric` файлы можно сохранить и прочитать так.

```python
trainer.save_last("results/resnet_last.pt")
trainer.save_best("results/resnet_best.pt")
trainer.save_metrics("results/resnet_metrics.pt")

last = torch.load("results/resnet_last.pt", map_location="cpu", weights_only=True)
best = torch.load("results/resnet_best.pt", map_location="cpu", weights_only=True)
history = torch.load("results/resnet_metrics.pt", map_location="cpu", weights_only=True)

best_val = next(record for record in history["val"] if record["epoch"] == best["epoch"])
print(last["epoch"], best["epoch"], best_val[best["metric"]])
model.load_state_dict(best["model_state_dict"])
plotter = MetricsPlotter({"ResNet": history})
```

Чтобы получить тестовые метрики лучшей эпохи, вызовите `trainer.evaluate("test", use_best=True)` с настроенным `test_loader`. История `test` содержит записи только за последние эпохи вызовов `train()`.

Состояние оптимизатора в файл не записывается.

### Состав метрик

| Ключ | Значение |
| --- | --- |
| `Loss` | Среднее значений функции потерь по батчам, взвешенное по размеру каждого батча. |
| `Accuracy` | Доля правильно классифицированных объектов. |
| `Recall macro`, `Precision macro`, `F1 macro` | Средние арифметические соответствующих метрик по классам. |
| `dF1`, `hR`, `hP` | Средние гармонические F1, recall и precision по классам со сглаживанием `1e-6`. [Формулы метрик](HarmonicMetrics.md). |
| `confusion_matrix` | Тензор счётчиков формы `[число классов, число классов]`. Строка — истинный класс, столбец — предсказанный. |

При расчёте метрик по классам нулевой знаменатель даёт значение 0. Каждая запись истории дополнительно содержит номер эпохи `epoch`. Метрики `train` собираются во время обновления весов, а метрики `val` и `test` рассчитываются с весами после соответствующей эпохи.

## MetricsPlotter

Конструктор `MetricsPlotter(metrics_by_model, *more_models)` принимает один или несколько словарей из `DataModel.get_metrics()`. Имена моделей должны быть уникальными. История обновляется по мере обучения, поэтому объект `MetricsPlotter` можно создать до первой эпохи.

| Метод | Результат |
| --- | --- |
| `plot(*model_names, show=True)` | Показывает выбранные модели на общих осях с именами в легенде и возвращает словарь `{split: Figure}`. Без имён отображаются все модели. Для каждой выборки с записями создаётся отдельная фигура. |
| `plot_confusion(model_name, split="val", class_names=None)` | Показывает матрицу ошибок последней записанной эпохи и возвращает `Figure`. Цвет ячейки отражает долю от всех примеров её истинного класса. Диагональ подсвечивается зелёным, ошибки — красным. В интерактивном окне Matplotlib строка координат показывает пару классов, число примеров и процент. |
| `confusion_dict(model_name, split="val", class_names=None, *, top_n=None)` | Возвращает словарь по последней записи. Классы отсортированы по убыванию абсолютного числа ошибок. Для каждого класса есть `support`, `recall`, `precision` и `confused_with` со счётчиками ошибочно предсказанных классов. `top_n` ограничивает число истинных классов в результате. |
| `display_confusion_dict(confusions, cached_dataset, class_names)` | Статический метод, который показывает результат `confusion_dict()` в Jupyter. Использует первое доступное изображение каждого класса из `cached_dataset.tensors` и требует IPython и torchvision. |

Передавайте `class_names` в порядке индексов модели. По умолчанию матрица и словарь используют числовые индексы. Для `confusion_dict()` нужно ровно одно уникальное имя на класс, а `top_n` должен быть неотрицательным. Методы анализа матрицы поднимают `KeyError` при неизвестном имени модели и `ValueError` при отсутствии записей выбранного сплита.

### Пример

В примере `model` и все три загрузчика, включая `test_loader`, уже подготовлены, а `class_names` содержит имена классов в порядке их индексов.

```python
import torch
from torch import nn, optim

from TrainingUtils import DataModel, MetricsPlotter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
optimizer = optim.AdamW(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

trainer = DataModel(
    model, train_loader, val_loader,
    optimizer=optimizer,
    loss_fn=loss_fn,
    test_loader=test_loader,
    device=device,
)
plotter = MetricsPlotter(trainer.get_metrics("baseline"))
trainer.train(epochs=5, plotter=plotter)

plotter.plot("baseline")
plotter.plot_confusion("baseline", class_names=class_names)
confusions = plotter.confusion_dict("baseline", class_names=class_names, top_n=5)

test_metrics = trainer.evaluate("test")
print(test_metrics["Accuracy"])
```

Чтобы показать карточки ошибок, передайте `confusions`, набор с тензорами изображений и меток и список имён классов в `MetricsPlotter.display_confusion_dict()`.

### Сравнение нескольких моделей

`grayscale_dm` и `rgb_dm` — два экземпляра `DataModel` с записанными метриками. Имена `Grayscale` и `RGB` из `get_metrics()` используются для выбора моделей и в легендах.

```python
plotter = MetricsPlotter(
    grayscale_dm.get_metrics("Grayscale"),
    rgb_dm.get_metrics("RGB"),
)

plotter.plot("Grayscale", "RGB")  # обе модели на общих осях
plotter.plot("RGB")               # только RGB
plotter.plot_confusion("RGB", split="val")
```

Для каждой выборки с записанными метриками создаётся отдельная фигура. Вызов `plotter.plot()` показывает все модели, а методы анализа ошибок принимают имя одной модели. Если этот же `plotter` передан в `DataModel.train(..., plotter=plotter)`, по ходу обучения обновляются графики всех зарегистрированных моделей.


### Изображения, на которых модель ошиблась

`evaluate(..., collect_errors=True)` за один проход сохраняет все ошибочно классифицированные входные изображения на CPU. Они группируются по паре индексов `(истинный класс, предсказанный класс)` в `result["errors_by_pair"]`. В `result["class_examples"]` сохраняются все входные изображения, сгруппированные по истинной метке.

```python
class_names = classes_data.sort_values("Target")["label_ru"].tolist()
result = resnet.evaluate("val", collect_errors=True)
MetricsPlotter.display_confusion_dict(class_names=class_names, evaluation=result)
```

Слева показаны превью истинного класса и его статистика. Справа — по одному превью каждого предсказанного класса с числом ошибок. Превью выбираются по истинным меткам из оцениваемой выборки. `top_n` ограничивает число показанных истинных классов. По умолчанию показываются все классы с ошибками. Для пикселей за пределами диапазона `[-1, 1]` значение `value_range` задаётся по способу подготовки входа.


`error_pair=(actual, predicted)` задаёт два числовых индекса классов. Во время оценки `DataModel` сохраняет до `max_examples` входных изображений, для которых совпали истинный и предсказанный классы из этой пары. В `result["error_examples"]["count"]` хранится общее число таких ошибок за проход, а в `["images"]` — выбранные изображения на CPU.

```python
class_names = classes_data.sort_values("Target")["label_ru"].tolist()
pair = (class_names.index("Подсолнух"), class_names.index("Нарцисс"))
result = resnet.evaluate("val", error_pair=pair)
MetricsPlotter.display_error_examples(result, class_names)
```

`display_error_examples()` показывает изображения в том виде, в котором они поступили в модель. По умолчанию диапазон пикселей — `[-1, 1]`. Для других диапазонов используется `value_range`, например `(0, 1)`. Флаг `use_best=True` в `evaluate()` вычисляет ошибки на весах лучшей эпохи.
