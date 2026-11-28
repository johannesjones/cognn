"""Small helper for timing epochs and tracking process memory."""

import functools
import time
from typing import Any, Dict

import psutil


class PerformanceTracker:
    """Track epoch times and resident memory of the current process.

    Either call :meth:`start_epoch` / :meth:`end_epoch` around an epoch, or
    decorate a method of an object that has a ``tracker`` attribute with
    :meth:`track_epoch`.
    """

    def __init__(self):
        self.epoch_times = []
        self.memory_usage = []
        self._start_time = None

    @staticmethod
    def get_memory_usage() -> float:
        """Resident memory of the current process in MB."""
        return psutil.Process().memory_info().rss / (1024 * 1024)

    def start_epoch(self):
        self._start_time = time.perf_counter()

    def end_epoch(self):
        if self._start_time is not None:
            self.epoch_times.append(time.perf_counter() - self._start_time)
            self.memory_usage.append(self.get_memory_usage())
            self._start_time = None

    @staticmethod
    def track_epoch(func):
        """Decorator for methods of objects exposing ``self.tracker``."""

        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            self.tracker.start_epoch()
            try:
                return func(self, *args, **kwargs)
            finally:
                self.tracker.end_epoch()

        return wrapper

    def get_summary(self) -> Dict[str, Any]:
        n = len(self.epoch_times)
        return {
            "avg_epoch_time": sum(self.epoch_times) / n if n else 0.0,
            "max_memory": max(self.memory_usage) if self.memory_usage else 0.0,
            "total_epochs": n,
        }
