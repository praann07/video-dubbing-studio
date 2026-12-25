"""Progress reporting — Rich progress bars + tqdm for pipeline stages."""

import contextlib
import time
from collections.abc import Generator

from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from youtube_auto_dub.console_ui import console


@contextlib.contextmanager
def stage_progress(
    description: str,
    total: int = 1,
    transient: bool = True,
) -> Generator["_StageHandle", None, None]:
    """Context manager that yields a handle to update a Rich progress bar.

    Usage::

        with stage_progress("Transcribing", total=100) as p:
            for i in range(100):
                do_work(i)
                p.advance(1)
    """
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console._console,
        transient=transient,
    )
    task_id = progress.add_task(description, total=total)
    handle = _StageHandle(progress, task_id)
    with progress:
        yield handle


class _StageHandle:
    """Handle to update a progress bar from inside a ``stage_progress`` block."""

    def __init__(self, progress: Progress, task_id: int) -> None:
        self._progress = progress
        self._task_id = task_id

    def advance(self, n: int = 1) -> None:
        self._progress.update(self._task_id, advance=n)

    def update(self, *, completed: int | None = None, description: str | None = None) -> None:
        kwargs = {}
        if completed is not None:
            kwargs["completed"] = completed
        if description is not None:
            kwargs["description"] = description
        if kwargs:
            self._progress.update(self._task_id, **kwargs)

    @property
    def completed(self) -> int:
        return self._progress.tasks[self._task_id].completed


class Timer:
    """Simple context timer — records elapsed seconds.

    Usage::

        t = Timer()
        with t:
            do_something()
        print(f"Took {t.elapsed:.1f}s")
    """

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._start: float | None = None

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        if self._start is not None:
            self.elapsed = time.perf_counter() - self._start


def print_timing_table(stages: list[tuple[str, float]]) -> None:
    """Print a timing summary table to the console."""
    if not stages:
        return
    t = Table(show_header=False, box=None, padding=(0, 2))
    for name, dt in stages:
        t.add_row(name, f"[#e5e7eb]{dt:.1f}s[/#e5e7eb]")
    total = sum(d for _, d in stages)
    t.add_row("[bold]TOTAL[/bold]", f"[bold #38bdf8]{total:.1f}s[/bold #38bdf8]")
    console.print(t)
