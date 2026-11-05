"""Drop-in StragglerDetector compatibility facade."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from typing import Any

from .device import TorchEventProvider
from .diagnostics import emit_rank_stats
from .execution import execution_scope
from .iteration import IterationTimingConfig
from .protocol import Topology
from .sampler import ActiveSample, AsyncEventSampler, SamplingTicket
from .sink import UnixDatagramSink
from .safety import ObservationGuard, observation_context, observer_method

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    """Parse an integer env var, falling back to ``default`` on a bad value."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("env %s=%r is not an integer; using %d", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    """Parse a float env var, falling back to ``default`` on a bad value."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("env %s=%r is not a number; using %g", name, raw, default)
        return default


class StragglerDetector:
    """Singleton facade preserving Megatron's public StragglerDetector shape."""

    _instance: StragglerDetector | None = None

    def __new__(cls) -> StragglerDetector:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._observation_guard = ObservationGuard("detector")
        self._configured = False
        self._enabled = False
        self.world = 0
        self.rank = 0
        self.bdata = False
        self._sampler: AsyncEventSampler | None = None
        self._local = threading.local()
        self._iteration_window_lock = threading.Lock()
        self._last_advanced_iteration = -1
        self._iteration_hook_active = False
        self._stats_every_windows = 100
        # Preserve attributes callers may invoke directly.
        self.start = self.start_method
        self.stop = self.stop_method
        self._initialized = True

    @observer_method()
    def configure(
        self,
        world: int,
        rank: int,
        mmcnt: int = 1,
        amp: float = 3.0,
        port: int = 65535,
        prefill: int = 1024,
        enabled: bool = False,
        **_: Any,
    ) -> None:
        del mmcnt, amp, port, prefill
        if self._configured:
            return
        self._configured = True
        self.world = int(world)
        self.rank = int(rank)
        provider = TorchEventProvider.detect()
        if provider is None:
            if self.rank == 0:
                logger.warning("Low-overhead StragglerDetector disabled: no MUSA/CUDA Event provider")
            return
        topology = Topology.resolve(self.rank)
        sink = UnixDatagramSink.from_environment()
        try:
            iteration_timing = IterationTimingConfig.from_environment()
        except ValueError as exc:
            iteration_timing = None
            if self.rank == 0:
                logger.warning("Iteration timing disabled: %s", exc)
        self._sampler = AsyncEventSampler(
            provider,
            sink,
            topology,
            queue_capacity=_env_int("MCORE_STRAGGLER_QUEUE_CAPACITY", 32),
            sample_every_windows=_env_int("MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS", 1),
            event_timeout_s=_env_float("MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS", 30.0),
            iteration_timing=iteration_timing,
        )
        self._enabled = bool(enabled)
        self._sampler.enabled = self._enabled
        self._stats_every_windows = max(0, _env_int("MCORE_STRAGGLER_STATS_EVERY_WINDOWS", 100))

    @observer_method()
    def maybe_auto_configure(self) -> None:
        """Configure on the first training hook after process groups are ready."""
        if self._configured:
            return
        auto_enable = os.getenv("MCORE_STRAGGLER_AUTO_ENABLE", "0").strip().lower()
        if auto_enable not in {"1", "true", "yes", "on"}:
            return
        # Never import Torch or initialize process groups on the observer's behalf.
        torch = sys.modules.get("torch")
        distributed = getattr(torch, "distributed", None)
        distributed_ready = getattr(distributed, "is_initialized", None)
        if distributed_ready is None or not distributed_ready():
            return
        parallel_state = sys.modules.get("megatron.core.parallel_state")
        initialized = getattr(parallel_state, "model_parallel_is_initialized", None)
        if initialized is None or not initialized():
            return
        self.configure(distributed.get_world_size(), distributed.get_rank(), enabled=True)

    @property
    def enabled(self) -> bool:
        return self._enabled and not self._observation_guard.disabled

    @property
    def configured(self) -> bool:
        return self._configured

    @property
    def my_rank(self) -> int:
        return self.rank

    @property
    def world_size(self) -> int:
        return self.world

    @property
    def iteration_hook_active(self) -> bool:
        """Whether the active training loop has a hook that advances windows."""
        return self._iteration_hook_active

    def set_iteration_hook_active(self, active: bool = True) -> None:
        """Record whether the active platform hook owns per-iteration advancement."""
        self._iteration_hook_active = bool(active)

    @property
    def accelerator(self) -> Any | None:
        """The resolved accelerator module (torch.musa / torch.cuda), if any.

        Stream-aware hooks use this instead of hardcoding ``torch.cuda`` so the
        X1W MUSA platform follows the same path as CUDA.
        """
        sampler = self._sampler
        if sampler is None:
            return None
        return getattr(sampler.provider, "accelerator", None)

    def enable(self) -> None:
        self._enabled = True
        if self._sampler is not None:
            self._sampler.enabled = True

    def disable(self) -> None:
        self._enabled = False
        if self._sampler is not None:
            self._sampler.enabled = False

    @observer_method()
    def claim_region(self, region: str, *, require_execution_context: bool = False) -> SamplingTicket | None:
        if not self._enabled or self._sampler is None:
            return None
        return self._sampler.claim(region, require_execution_context=require_execution_context)

    def measure_claimed(self, ticket: SamplingTicket, work_units: int = 0):
        if not self.enabled or self._sampler is None:
            return contextlib.nullcontext()
        return observation_context(self._observation_guard, lambda: self._sampler.measure(ticket, work_units))

    @observer_method()
    def start_claimed(self, ticket: SamplingTicket) -> ActiveSample | None:
        """Record a claimed sample's start Event on the caller's current stream."""
        if not self._enabled or self._sampler is None:
            return None
        return self._sampler.start(ticket)

    @observer_method(cleanup=True)
    def finish_claimed(self, active: ActiveSample, work_units: int = 0) -> None:
        """Record a split sample's stop Event on the caller's current stream."""
        if not self._enabled or self._sampler is None:
            return
        self._sampler.finish(active, work_units)

    @observer_method()
    def start_iteration_device_span(self, iteration_id: int) -> ActiveSample | None:
        """Start a full-iteration device Event span with explicit iteration metadata."""
        if not self._enabled or self._sampler is None or iteration_id < 0:
            return None
        with execution_scope(
            iteration_id=iteration_id,
            microbatch_id=0,
            num_microbatches=1,
            vp_stage=-1,
        ):
            ticket = self.claim_region("iteration_device_span", require_execution_context=True)
        return self.start_claimed(ticket) if ticket is not None else None

    @observer_method(cleanup=True)
    def finish_iteration_device_span(self, active: ActiveSample | None) -> None:
        """Finish a previously started full-iteration device Event span."""
        if active is not None:
            self.finish_claimed(active, 0)

    def measure_region(self, region: str, work_units: int = 0):
        ticket = self.claim_region(region)
        if ticket is None:
            return contextlib.nullcontext()
        return self.measure_claimed(ticket, work_units)

    def _emit_periodic_stats(self) -> None:
        if (
            self._sampler is not None
            and self._stats_every_windows > 0
            and self._sampler.window_id % self._stats_every_windows == 0
        ):
            emit_rank_stats(
                rank=self.rank,
                window_id=self._sampler.window_id,
                regions=self._sampler.stats_snapshot(),
            )

    @observer_method(default=False)
    def advance_iteration(self, iteration_id: int) -> bool:
        """Advance sampling exactly once after each successful train iteration."""
        if not self._enabled or self._sampler is None or iteration_id < 0:
            return False
        with self._iteration_window_lock:
            if iteration_id <= self._last_advanced_iteration:
                return False
            self._sampler.advance_window()
            self._last_advanced_iteration = iteration_id
        self._emit_periodic_stats()
        return True

    @observer_method(default=False)
    def report(self, total_flops: float = 0.0, log_interval: int = 0) -> bool:
        del total_flops, log_interval
        if self._sampler is not None:
            # A successfully installed train_step hook advances every iteration.
            # If installation failed, retain the timing configuration (including
            # automatic-baseline settings) but fall back to log-driven windows so
            # sampling and delayed Event queries do not freeze permanently.
            if not self._iteration_hook_active:
                self._sampler.advance_window()
                self._emit_periodic_stats()
        # No collective and no rank-0 aggregation.
        return False

    @observer_method(default=False)
    def report_iteration(self, iteration_id: int, elapsed_ms: float) -> bool:
        """Export one complete iteration duration from global rank zero."""
        if not self._enabled or self.rank != 0 or self._sampler is None:
            return False
        return self._sampler.report_iteration(int(iteration_id), float(elapsed_ms))

    def reset(self) -> None:
        return None

    def elapsed(self):
        return 0.0, 0.0, 0, 0, 0, 0

    def null_method(self) -> None:
        return None

    @observer_method()
    def start_method(self) -> None:
        # Existing context covers model(...), including communication, so it is
        # intentionally disabled unless explicitly opted in.
        region = os.getenv("MCORE_STRAGGLER_COMPAT_CONTEXT_REGION")
        if not region:
            return
        ctx = self.measure_region(region)
        self._local.compat_context = ctx
        ctx.__enter__()

    @observer_method(cleanup=True)
    def stop_method(self) -> None:
        ctx = getattr(self._local, "compat_context", None)
        if ctx is not None:
            self._local.compat_context = None
            ctx.__exit__(None, None, None)

    def __call__(self, bdata: bool = False) -> StragglerDetector:
        self.bdata = self._observation_guard.call(bool, bdata, default=False)
        return self

    def __enter__(self) -> StragglerDetector:
        self._observation_guard.call(self.start)
        return self

    def __exit__(self, ex_type, ex_val, ex_tb) -> bool:
        self._observation_guard.call(self.stop, force=True)
        return False

    @observer_method(cleanup=True)
    def close(self) -> None:
        if self._sampler is not None:
            self._sampler.close()


def get_detector() -> StragglerDetector:
    detector = StragglerDetector()
    detector.maybe_auto_configure()
    return detector
