"""Wall-clock stage timer used by the pipeline (reported in ``metrics.json``)."""

from __future__ import annotations

import time


class Timer:
    """Accumulates wall-clock seconds per named stage (perf_counter)."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    def stage(self, name: str) -> _Stage:
        """Context manager timing one stage."""
        return _Stage(self, name)


class _Stage:
    def __init__(self, timer: Timer, name: str) -> None:
        self.timer, self.name = timer, name

    def __enter__(self) -> None:
        self.t0 = time.perf_counter()

    def __exit__(self, *exc: object) -> None:
        dt = time.perf_counter() - self.t0
        self.timer.seconds[self.name] = self.timer.seconds.get(self.name, 0.0) + dt
