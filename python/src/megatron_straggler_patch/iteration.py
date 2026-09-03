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

    expected_ms: float
    overrun_ratio: float = 0.80
    warmup_iterations: int = 5

    @classmethod
    def from_environment(cls) -> "IterationTimingConfig | None":
        raw_expected = os.getenv(EXPECTED_ITERATION_MS_ENV, "").strip()
        if not raw_expected:
            return None
        try:
            expected_ms = float(raw_expected)
        except ValueError as exc:
            raise ValueError(f"{EXPECTED_ITERATION_MS_ENV} must be a number") from exc
        try:
            overrun_ratio = float(os.getenv(ITERATION_OVERRUN_RATIO_ENV, "0.80"))
        except ValueError as exc:
            raise ValueError(f"{ITERATION_OVERRUN_RATIO_ENV} must be a number") from exc
        try:
            warmup_iterations = int(os.getenv(ITERATION_WARMUP_ENV, "5"))
        except ValueError as exc:
            raise ValueError(f"{ITERATION_WARMUP_ENV} must be an integer") from exc
        if not math.isfinite(expected_ms) or expected_ms <= 0.0:
            raise ValueError(f"{EXPECTED_ITERATION_MS_ENV} must be finite and greater than zero")
        if not math.isfinite(overrun_ratio) or overrun_ratio < 0.0:
            raise ValueError(f"{ITERATION_OVERRUN_RATIO_ENV} must be finite and non-negative")
        if warmup_iterations < 0:
            raise ValueError(f"{ITERATION_WARMUP_ENV} must be non-negative")
        return cls(expected_ms, overrun_ratio, warmup_iterations)
