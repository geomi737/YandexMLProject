# live_display.py

Модуль [`training_utils/live_display.py`](../../training_utils/live_display.py) изолирует логику асинхронного обновления графиков `MetricsPlotter` в Jupyter, чтобы отрисовка Matplotlib не тормозила цикл обучения.

## Как это работает

### `live_plot_context(plotter)`
Контекстный менеджер, который возвращает callback `update(final: bool)`:

- Вне Jupyter (если `get_ipython()` не имеет активного ядра) или для подклассов `MetricsPlotter` используется синхронный фолбэк `plotter._update_display(displays)`.
- Внутри Jupyter запускается пул `ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))` и возвращается `_BackgroundPlotUpdater`.
- Если создать дочерний процесс не удаётся (`OSError`) или процесс аварийно завершается (`BrokenProcessPool`), обновление автоматически переключается на синхронный режим в основном процессе.

### `_BackgroundPlotUpdater`
Управляет очередью кадров:
- На промежуточных эпохах (`final=False`): если предыдущий рендер ещё не готов, кадр пропускается, чтобы не копить задержку; если готов — PNG-изображения выводятся в те же `display_id`, и запускается новый рендер.
- На финальном шаге (`final=True`): дожидается завершения рендера полной истории и гарантированно отображает итоговые графики перед выходом из `DataModel.train()`.

### `_render_metric_plots(history) -> dict[str, bytes]`
Функция верхнего уровня (совместимая с `pickle` для режима `spawn`), которая в воркере переключает Matplotlib на бэкенд `Agg`, строит фигуры и возвращает `{split: png_bytes}`, закрывая фигуры в блоке `finally`.
