# Проект по CV специализации ML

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