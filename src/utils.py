"""Shared utilities: timing, peak RSS tracking, config loading."""
from __future__ import annotations

import contextlib
import threading
import time
from typing import Any, Iterator

import psutil
import yaml

MB = 1024 * 1024


def now() -> float:
    return time.perf_counter()


@contextlib.contextmanager
def timed(label: str) -> Iterator[dict[str, float]]:
    """Time a block. Yields a dict that receives {'label': seconds} on exit.

    Usage:
        with timed("load") as t:
            ...
        print(t["seconds"])
    """
    record: dict[str, float] = {}
    start = now()
    try:
        yield record
    finally:
        record["seconds"] = now() - start
        record["label"] = label


def fmt_seconds(s: float) -> str:
    if s < 1:
        return f"{s * 1000:.1f} ms"
    return f"{s:.2f} s"


class RssSampler:
    """Background thread sampling this process's RSS; report peak in MB."""

    def __init__(self, interval: float = 0.05) -> None:
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                rss = 0.0
            if rss > self.peak:
                self.peak = float(rss)
            self._stop.wait(self.interval)

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval)
        self._thread = None

    @property
    def peak_mb(self) -> float:
        return self.peak / MB


@contextlib.contextmanager
def track_peak_rss() -> Iterator[RssSampler]:
    """Sample peak process RSS for the duration of the block."""
    sampler = RssSampler()
    sampler.start()
    try:
        yield sampler
    finally:
        sampler.stop()


def process_max_rss_mb() -> float:
    """Peak RSS recorded for the whole process so far (resource.getrusage)."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except (ImportError, AttributeError):  # ru_maxrss is KB on Linux, MB on macOS
        return psutil.Process().memory_info().rss / MB


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def result_path(results_dir: str, name: str) -> str:
    import os

    os.makedirs(results_dir, exist_ok=True)
    return os.path.join(results_dir, name)
