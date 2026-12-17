# Проверка семи гипотез

Основная метрика — Balanced Accuracy на последней эпохе. Исходные букеты целиком принадлежат одному разбиению. Пилот на фолде 0 использует 2 287 вырезок для обучения и 1 144 для проверки. Предыдущий ансамбль из пяти моделей служит ориентиром для проверки смешивания прогнозов.

| Режим | Изменение относительно контроля |
|---|---|
| `type` | Сеть дополнительно определяет тип объекта. Вероятности видов мягко корректируются по предсказанному типу и таблице частот из обучающих данных. |
| `catalog` | К обучению добавляются 17 вырезок, отобранных визуально из 84 предложений по описаниям букетов. |
| `parts` | Две обучаемые карты внимания выделяют области на последней пространственной карте признаков. |
| `ssl` | Контрастное предобучение в стиле SimCLR на обучающих вырезках и случайных фрагментах из обучающих букетов. |
| `teacher` | Учитель обучается на расширенной области вокруг цветка с отмеченной рамкой. Ученик обучается на обычной вырезке и прогнозах учителя. |
| `pairs` | В часть батча включаются пары разных видов из одного букета. Дополнительная функция потерь сравнивает оценки этих двух видов. |
| `rerank` | Дополнительная голова сравнивает три наиболее вероятных вида по признакам снимка. |
| `combined` | Одновременно обучаются карты внимания, тип объекта, сравнение пар и пересмотр ответов. Также используются прогнозы учителя. |

Основное сравнение запускается из корня проекта.

```powershell
.venv/Scripts/python baseline_experiments/morphology.py flower-atlas-train --output baseline_experiments/morphology_runs --modes control type parts ssl teacher pairs rerank combined --folds 0 --epochs 48 --resume
.venv/Scripts/python baseline_experiments/morphology.py flower-atlas-train --output baseline_experiments/morphology_runs --modes catalog --catalog baseline_experiments/morphology_runs/catalog_review.csv --folds 0 --epochs 48 --resume
.venv/Scripts/python baseline_experiments/morphology.py flower-atlas-train --output baseline_experiments/morphology_runs --modes control type parts --folds 1 2 --epochs 48 --resume
.venv/Scripts/python baseline_experiments/compare_morphology.py baseline_experiments/morphology_runs --epochs 48 --folds 0 1 2
```

Для контрольного дообучения использован компактный чекпойнт с фолда 0, ранее обученный на фолдах 1 и 2. Этот прогон использует 24 эпохи и скорость обучения до 0,0002. Учитель обучается 48 эпох до ученика. Контрастное предобучение в завершённом сравнении рассчитано на 12 эпох до 48 эпох классификации.

В отдельном опыте учитель получает обычную вырезку и полное фото букета с отмеченным цветком. На проверке ученик получает только обычную вырезку. Учитель и ученик инициализируются одним и тем же компактным чекпойнтом.

```powershell
.venv/Scripts/python baseline_experiments/morphology.py flower-atlas-train --output baseline_experiments/morphology_runs --modes control type parts rerank --folds 0 --epochs 24 --eval-every 6 --initialize-compact flower-atlas-train/bouquet_compact_rgb_112_fold0_300ep.pt --resume
.venv/Scripts/python baseline_experiments/morphology.py flower-atlas-train --output baseline_experiments/morphology_runs --modes teacher --folds 0 --epochs 24 --eval-every 6 --initialize-compact flower-atlas-train/bouquet_compact_rgb_112_fold0_300ep.pt --full-context --resume
.venv/Scripts/python baseline_experiments/compare_morphology.py baseline_experiments/morphology_runs --epochs 24
```
