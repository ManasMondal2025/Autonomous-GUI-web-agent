"""Cooperative cancellation and wall-clock control for long tasks."""

from __future__ import annotations

import time
from pathlib import Path
from threading import Event
from typing import Optional


class RuntimeControl:
    def __init__(self, time_budget_s: Optional[float] = None,
                 cancel_file: Optional[str] = None):
        self.deadline = (time.monotonic() + float(time_budget_s)
                         if time_budget_s and time_budget_s > 0 else None)
        self.cancel_file = Path(cancel_file).expanduser() if cancel_file else None
        self._event = Event()
        self.reason = ""

    def cancel(self, reason: str = "cancelled by caller") -> None:
        self.reason = reason
        self._event.set()

    def poll(self) -> Optional[str]:
        if self._event.is_set():
            return self.reason or "cancelled by caller"
        if self.cancel_file and self.cancel_file.exists():
            return "cancel file detected"
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "time budget exceeded"
        return None
