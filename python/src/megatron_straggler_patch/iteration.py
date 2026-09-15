"""Per-job iteration timing configuration."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

EXPECTED_ITERATION_MS_ENV = "MCORE_STRAGGLER_EXPECTED_ITERATION_MS"
ITERATION_OVERRUN_RATIO_ENV = "MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO"
ITERATION_WARMUP_ENV = "MCORE_STRAGGLER_ITERATION_WARMUP"


@dataclass(frozen=True)
class IterationTimingConfig:
    """Validated settings carried with every record for a training job."""

    expected_ms: float | None = None
    overrun_ratio: float = 0.80
    warmup_iterations: int = 5

    @property
    def automatic(self) -> bool:
        """Whether the expected duration must be learned from warmup samples."""
        return self.expected_ms is None

    def should_measure(self, iteration_id: int) -> bool:
        """Return whether rank zero should measure this successful iteration."""
        return iteration_id >= 0 and (self.automatic or iteration_id >= self.warmup_iterations)

    @classmethod
    def from_environment(cls) -> IterationTimingConfig | None:
        raw_expected = os.getenv(EXPECTED_ITERATION_MS_ENV, "").strip()
        raw_overrun_ratio = os.getenv(ITERATION_OVERRUN_RATIO_ENV, "").strip()
        raw_warmup_iterations = os.getenv(ITERATION_WARMUP_ENV, "").strip()
        if not raw_expected and not raw_overrun_ratio and not raw_warmup_iterations:
            return None

        expected_ms: float | None = None
        if raw_expected:
            try:
                expected_ms = float(raw_expected)
            except ValueError as exc:
                raise ValueError(f"{EXPECTED_ITERATION_MS_ENV} must be a number") from exc
        try:
            overrun_ratio = float(raw_overrun_ratio or "0.80")
        except ValueError as exc:
            raise ValueError(f"{ITERATION_OVERRUN_RATIO_ENV} must be a number") from exc
        try:
            warmup_iterations = int(raw_warmup_iterations or "5")
        except ValueError as exc:
            raise ValueError(f"{ITERATION_WARMUP_ENV} must be an integer") from exc
        if expected_ms is not None and (not math.isfinite(expected_ms) or expected_ms <= 0.0):
            raise ValueError(f"{EXPECTED_ITERATION_MS_ENV} must be finite and greater than zero")
        if not math.isfinite(overrun_ratio) or overrun_ratio < 0.0:
            raise ValueError(f"{ITERATION_OVERRUN_RATIO_ENV} must be finite and non-negative")
        if warmup_iterations < 0:
            raise ValueError(f"{ITERATION_WARMUP_ENV} must be non-negative")
        if expected_ms is None and warmup_iterations < 2:
            raise ValueError(f"{ITERATION_WARMUP_ENV} must be at least 2 in automatic mode")
        return cls(expected_ms, overrun_ratio, warmup_iterations)
