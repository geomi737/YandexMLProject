# Проект по CV специализации ML

## Лучший результат на фиксированном fold 0

[Готовый CSV на 676 снимков](flower_rethink/pretrain/results/submission_Round5fixed90_Patch80_10_flat12288_bags6144_deep6144_24views_F0_BA83.13.csv) получен смесью 90% Round 5 fixed и 10% среднего трёх Patch80. На 1 144 проверочных кропах balanced accuracy составила **83,13%**, на 477 кропах standard — **71,73%**, на 667 new_bouquet — **88,92%**. Это локальная оценка. Публичный балл этого CSV неизвестен.

[Сравнение с Round 5](flower_rethink/pretrain/README.md) · [Прогнозы по ID](baseline_experiments/rethink_ssl_paired/Round5_fixed_f0/validation.csv) · [Проверки на standard](flower_85/README.md)

### Как повторить расчёт CSV

В ветке сохранены веса flat, bags и deep, их проверочные логиты и готовые вероятности Round 5 для исходных ID. Для новых изображений потребуется отдельно собрать Round 5. Для повтора на исходном наборе распакуйте данные в `flower-atlas-train/`. Нужны Python 3.11, PyTorch с CUDA, NumPy, pandas, SciPy и Pillow. Запускайте из корня проекта в PowerShell.

```powershell
$r = "baseline_experiments"
$models = @("$r/rethink_x2_f0/flat.pt", "$r/rethink_long_bags_f0/bags.pt", "$r/rethink_deep_f0/deep.pt")
python -B -m flower_rethink.predict @models --origins --round5 --verify --out "$r/replay_Round5fixed90_Patch80_10_24views.csv"
```

Для повторного запуска укажите новое имя файла. Флаг `--verify` проверяет порядок ID и сверяет логиты каждой модели с сохранёнными значениями. Итоговые столбцы `Id,Target` должны совпасть с готовым CSV.

## Структура проекта

```
├── TrainingUtils.py          # Цикл обучения, расчёт метрик и графики
├── baseline_resnet50/
│   ├── baseline_resnet50_colab.ipynb  # Базовая модель ResNet-50
│   ├── history.json                  # История обучения
│   ├── learning_curve.png            # График обучения
│   └── submission.csv                # Предсказания для Kaggle
├── channels_experiment/
│   └── channels.ipynb        # Эксперимент по влиянию цветовых каналов
├── template_experiment/
│   ├── example.ipynb         # Шаблон нового эксперимента
│   └── Example.md            # Описание шаблона
└── Documentation/
    ├── TrainingUtils.md      # Документация по обучению и графикам
    └── HarmonicMetrics.md    # Описание гармонических метрик
```
