"""Background matplotlib rendering for live metric updates in Jupyter."""

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from io import BytesIO
from multiprocessing import get_context

from matplotlib import pyplot as plt


def _render_metric_plots(history: dict) -> dict[str, bytes]:
    """Render metric figures to PNG bytes in a worker process."""
    from .plotter import MetricsPlotter

    plt.switch_backend("Agg")
    figures = MetricsPlotter(history).plot(show=False)
    images = {}
    try:
        for split, figure in figures.items():
            with BytesIO() as buffer:
                figure.savefig(buffer, format="png")
                images[split] = buffer.getvalue()
    finally:
        for figure in figures.values():
            plt.close(figure)
    return images


class _BackgroundPlotUpdater:
    """Submits plot renders to a spawned worker process with inline fallback."""

    def __init__(self, plotter, renderer: ProcessPoolExecutor, displays: dict) -> None:
        self.plotter = plotter
        self.renderer = renderer
        self.displays = displays
        self.pending = None
        self.background = True

    def _show_pngs(self, rendered: dict[str, bytes]) -> None:
        from IPython.display import Image

        figures = {split: Image(data=png) for split, png in rendered.items()}
        self.plotter._show_figures(figures, self.displays)

    def __call__(self, *, final: bool) -> None:
        if not self.background:
            self.plotter._update_display(self.displays)
            return

        try:
            if self.pending is not None:
                if not final and not self.pending.done():
                    return
                self._show_pngs(self.pending.result())
            self.pending = self.renderer.submit(_render_metric_plots, self.plotter._plot_history())
            if final:
                self._show_pngs(self.pending.result())
        except (BrokenProcessPool, OSError):
            self.background = False
            self.plotter._update_display(self.displays)


@contextmanager
def live_plot_context(plotter):
    """Yield an update(final=...) callback for live Jupyter plot updates."""
    from IPython import get_ipython

    from .plotter import MetricsPlotter

    displays: dict = {}

    def update_inline(*, final: bool) -> None:
        plotter._update_display(displays)

    if type(plotter) is not MetricsPlotter or getattr(get_ipython(), "kernel", None) is None:
        yield update_inline
        return

    try:
        renderer = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
    except OSError:
        yield update_inline
        return

    with renderer:
        yield _BackgroundPlotUpdater(plotter, renderer, displays)
