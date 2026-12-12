"""Experiment tracking interfaces and local/optional external loggers."""

from __future__ import annotations

import json
import math
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


def _sanitize_json_value(val: Any) -> Any:
    """Convert non-finite floats and nested containers into strict RFC 8259 JSON values."""
    if isinstance(val, float):
        return val if math.isfinite(val) else str(val)
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


class MetricsTracker(ABC):
    """Protocol for experiment metric logging backends."""

    @abstractmethod
    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        ...

    @abstractmethod
    def log_params(self, params: dict[str, Any]) -> None:
        ...


class InMemoryTracker(MetricsTracker):
    """Stores logged parameters and metric records in memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.params: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []

    def log_params(self, params: dict[str, Any]) -> None:
        with self._lock:
            self.params.update(params)

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        with self._lock:
            self.records.append(
                {"step": step, "timestamp": time.time(), "metrics": dict(metrics)}
            )

    def reset(self) -> None:
        """Clear all stored parameters and metric records."""
        with self._lock:
            self.params.clear()
            self.records.clear()


class JsonlTracker(MetricsTracker):
    """Appends structured parameter and metric records into a JSONL log file."""

    def __init__(self, log_path: str | Path):
        self._lock = threading.Lock()
        self.path = Path(log_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_params(self, params: dict[str, Any]) -> None:
        self._append({"type": "params", "timestamp": time.time(), "data": params})

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        self._append({"type": "metrics", "step": step, "timestamp": time.time(), "data": metrics})

    def _append(self, payload: dict[str, Any]) -> None:
        clean = _sanitize_json_value(payload)
        line = json.dumps(clean, allow_nan=False, default=str) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line)


def create_tracker(kind: str = "memory", path: str | Path | None = None) -> MetricsTracker:
    """Construct a metrics tracker ('memory' or 'jsonl')."""
    if kind == "memory":
        return InMemoryTracker()
    if kind == "jsonl":
        target = path or Path("jaxforge_runs") / "metrics.jsonl"
        return JsonlTracker(target)
    raise ValueError(f"Unknown tracker kind: '{kind}'. Expected 'memory' or 'jsonl'.")
