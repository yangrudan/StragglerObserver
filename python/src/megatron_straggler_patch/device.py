"""Runtime-selected accelerator Event provider."""

from __future__ import annotations

import sys
from typing import Any, Protocol


class EventProvider(Protocol):
    name: str

    def create_event(self) -> Any:
        ...

    def record(self, event: Any) -> None:
        ...

    def query(self, event: Any) -> bool:
        ...

    def elapsed_time(self, start: Any, stop: Any) -> float:
        ...


class TorchEventProvider:
    """Thin adapter over torch.musa or torch.cuda without importing pynvml."""

    def __init__(self, accelerator: Any, name: str):
        self._accelerator = accelerator
        self.name = name

    @property
    def accelerator(self) -> Any:
        """The resolved torch accelerator module (torch.musa or torch.cuda)."""
        return self._accelerator

    @classmethod
    def detect(cls, *, import_modules: bool = True) -> TorchEventProvider | None:
        if import_modules:
            try:
                import torch
            except ImportError:
                return None
        else:
            torch = sys.modules.get("torch")
            if torch is None:
                return None

        # torch_musa commonly registers torch.musa as an import side effect.
        if import_modules and not hasattr(torch, "musa"):
            try:
                import torch_musa  # noqa: F401
            except ImportError:
                pass

        for name in ("musa", "cuda"):
            accelerator = getattr(torch, name, None)
            if accelerator is None:
                continue
            try:
                if accelerator.is_available():
                    return cls(accelerator, name)
            except Exception:
                continue
        return None

    def create_event(self) -> Any:
        return self._accelerator.Event(enable_timing=True)

    def record(self, event: Any) -> None:
        event.record()

    def query(self, event: Any) -> bool:
        return bool(event.query())

    def elapsed_time(self, start: Any, stop: Any) -> float:
        return float(start.elapsed_time(stop))
