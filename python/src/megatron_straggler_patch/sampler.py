"""Bounded rotating Event sampling without device-wide synchronization."""

from __future__ import annotations

import contextlib
import logging
import math
import queue
import statistics
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Iterator

from .diagnostics import emit_topology_report
from .device import EventProvider
from .execution import current_execution
from .iteration import IterationTimingConfig
from .protocol import ITERATION_WALL_TIME_REGION, MetricRecord, Topology
from .sink import MetricSink
from .safety import ObservationGuard

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SamplingTicket:
    """A claimed sampling location in a training window."""

    window_id: int
    region: str
    iteration_id: int = -1
    microbatch_id: int = -1
    num_microbatches: int = 0
    vp_stage: int = -1
    call_index: int = 0


@dataclass
class PendingSample:
    """Events waiting for a later-window nonblocking query."""

    ticket: SamplingTicket
    work_units: int
    start_event: Any
    stop_event: Any
    first_seen: float


@dataclass
class ActiveSample:
    """A claimed sample whose start Event has already been recorded."""

    ticket: SamplingTicket
    start_event: Any
    stop_event: Any


class AsyncEventSampler:
    """Rotate one sample per region across micro-batches and local call sites."""

    def __init__(
        self,
        provider: EventProvider,
        sink: MetricSink,
        topology: Topology,
        *,
        queue_capacity: int = 32,
        sample_every_windows: int = 1,
        event_timeout_s: float = 30.0,
        iteration_timing: IterationTimingConfig | None = None,
    ):
        self.provider = provider
        self.sink = sink
        self.topology = topology
        self._topology_retry_at = 0.0
        self._topology_warning_at = time.monotonic() + 60.0
        emit_topology_report(topology)
        self.queue_capacity = max(1, queue_capacity)
        self.sample_every_windows = max(1, sample_every_windows)
        self.event_timeout_s = max(0.1, event_timeout_s)
        self.iteration_timing = iteration_timing
        self._expected_iteration_ms = iteration_timing.expected_ms if iteration_timing is not None else None
        self._iteration_warmup_samples: list[float] = []
        self._iteration_warmup_observations = 0
        self.enabled = True
        self.window_id = 0
        self.dropped_queue_full = 0
        self.dropped_event_timeout = 0
        self.query_failures = 0
        self._region_stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._captured_regions: set[str] = set()
        self._observed_sites: dict[str, set[tuple[int, int]]] = {}
        self._target_sites: dict[str, tuple[int, int]] = {}
        self._pending: deque[PendingSample] = deque()
        self._lock = threading.Lock()
        self._wake: queue.Queue[None] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, name="straggler-event-exporter", daemon=True)
        self._worker.start()

    @property
    def expected_iteration_ms(self) -> float | None:
        """Return the configured or learned iteration duration baseline."""
        with self._lock:
            return self._expected_iteration_ms

    def _iteration_timing_metadata(self) -> tuple[float | None, float | None, int | None]:
        config = self.iteration_timing
        if config is None:
            return None, None, None
        expected_ms = self.expected_iteration_ms
        if expected_ms is None:
            return None, config.overrun_ratio, config.warmup_iterations
        return expected_ms, config.overrun_ratio, config.warmup_iterations

    def _refresh_topology(self) -> None:
        # Configuration can run before Megatron creates its process groups.
        if self.topology.runtime_topology is None and time.monotonic() >= self._topology_retry_at:
            self._topology_retry_at = time.monotonic() + 1.0
            resolved = Topology.resolve(self.topology.global_rank)
            if resolved.runtime_topology is not None:
                self.topology = resolved
                emit_topology_report(resolved)
            elif time.monotonic() >= self._topology_warning_at:
                self._topology_warning_at = time.monotonic() + 60.0
                emit_topology_report(resolved)

    def claim(self, region: str, *, require_execution_context: bool = False) -> SamplingTicket | None:
        """Claim the rotating target call for a region in the current window."""
        self._refresh_topology()
        execution = current_execution()
        if require_execution_context and execution is None:
            return None

        if execution is None:
            iteration_id = microbatch_id = vp_stage = -1
            num_microbatches = 0
            call_index = 0
            site = (-1, 0)
        else:
            iteration_id = execution.iteration_id
            microbatch_id = execution.microbatch_id
            num_microbatches = execution.num_microbatches
            vp_stage = execution.vp_stage
            call_index = execution.next_call(region)
            site = (vp_stage, call_index)

        with self._lock:
            stats = self._region_stats[region]
            stats["hook_calls"] += 1
            if not self.enabled or self.window_id % self.sample_every_windows != 0:
                return None
            sample_index = self.window_id // self.sample_every_windows

            sites = self._observed_sites.setdefault(region, set())
            sites.add(site)

            if execution is not None:
                if num_microbatches <= 0 or microbatch_id < 0:
                    return None
                target_microbatch = sample_index % num_microbatches
                if microbatch_id != target_microbatch:
                    return None
                target_site = self._target_sites.get(region)
                if target_site is None:
                    ordered_sites = sorted(sites)
                    site_rotation = sample_index // num_microbatches
                    target_site = ordered_sites[site_rotation % len(ordered_sites)]
                    self._target_sites[region] = target_site
                if site != target_site:
                    return None

            if region in self._captured_regions:
                return None
            self._captured_regions.add(region)
            stats["tickets_claimed"] += 1
            return SamplingTicket(
                window_id=self.window_id,
                region=region,
                iteration_id=iteration_id,
                microbatch_id=microbatch_id,
                num_microbatches=num_microbatches,
                vp_stage=vp_stage,
                call_index=call_index,
            )

    def _release(self, ticket: SamplingTicket) -> None:
        with self._lock:
            if ticket.window_id == self.window_id:
                self._captured_regions.discard(ticket.region)

    def start(self, ticket: SamplingTicket) -> ActiveSample | None:
        """Create both Events and record the start Event on the current stream."""
        try:
            active = ActiveSample(
                ticket=ticket,
                start_event=self.provider.create_event(),
                stop_event=self.provider.create_event(),
            )
            self.provider.record(active.start_event)
            with self._lock:
                self._region_stats[ticket.region]["events_started"] += 1
            return active
        except Exception:
            with self._lock:
                self._region_stats[ticket.region]["event_start_failures"] += 1
            self._release(ticket)
            return None

    def finish(self, active: ActiveSample, work_units: int = 0) -> None:
        """Record the stop Event on the current stream and enqueue the sample."""
        try:
            self.provider.record(active.stop_event)
            pending = PendingSample(
                ticket=active.ticket,
                work_units=max(0, int(work_units)),
                start_event=active.start_event,
                stop_event=active.stop_event,
                first_seen=time.monotonic(),
            )
            with self._lock:
                if len(self._pending) >= self.queue_capacity:
                    self.dropped_queue_full += 1
                    self._region_stats[active.ticket.region]["dropped_queue_full"] += 1
                else:
                    self._pending.append(pending)
                    self._region_stats[active.ticket.region]["samples_enqueued"] += 1
        except Exception:
            with self._lock:
                self.query_failures += 1
                self._region_stats[active.ticket.region]["event_finish_failures"] += 1

    @contextlib.contextmanager
    def measure(self, ticket: SamplingTicket, work_units: int = 0) -> Iterator[None]:
        """Record Events around a previously claimed call."""
        active = self.start(ticket)
        if active is None:
            yield
            return

        try:
            yield
        finally:
            self.finish(active, work_units)

    def advance_window(self) -> None:
        """Advance the sampling window and request one delayed query pass."""
        with self._lock:
            self.window_id += 1
            self._captured_regions.clear()
            self._target_sites.clear()
        self._signal_worker()

    def _signal_worker(self) -> None:
        try:
            self._wake.put_nowait(None)
        except queue.Full:
            pass

    def _query_previous_windows(self) -> None:
        with self._lock:
            current_window = self.window_id
            eligible = [pending for pending in self._pending if pending.ticket.window_id < current_window]
            self._pending = deque(pending for pending in self._pending if pending.ticket.window_id >= current_window)

        retry: list[PendingSample] = []
        for pending in eligible:
            try:
                if not self.provider.query(pending.stop_event):
                    if time.monotonic() - pending.first_seen >= self.event_timeout_s:
                        with self._lock:
                            self.dropped_event_timeout += 1
                            self._region_stats[pending.ticket.region]["dropped_event_timeout"] += 1
                    else:
                        retry.append(pending)
                    continue
                elapsed_ms = self.provider.elapsed_time(pending.start_event, pending.stop_event)
                ticket = pending.ticket
                expected_ms, overrun_ratio, warmup_iterations = self._iteration_timing_metadata()
                record = MetricRecord.create(
                    self.topology,
                    ticket.window_id,
                    ticket.region,
                    elapsed_ms,
                    pending.work_units,
                    self.provider.name,
                    iteration_id=ticket.iteration_id,
                    microbatch_id=ticket.microbatch_id,
                    num_microbatches=ticket.num_microbatches,
                    vp_stage=ticket.vp_stage,
                    call_index=ticket.call_index,
                    expected_iteration_ms=expected_ms,
                    iteration_overrun_ratio=overrun_ratio,
                    iteration_warmup=warmup_iterations,
                )
                sent = self.sink.send(record.to_bytes())
                with self._lock:
                    counter = "samples_exported" if sent else "dropped_sink"
                    self._region_stats[ticket.region][counter] += 1
            except Exception:
                with self._lock:
                    self.query_failures += 1
                    self._region_stats[pending.ticket.region]["query_failures"] += 1

        if retry:
            with self._lock:
                available = self.queue_capacity - len(self._pending)
                if available < len(retry):
                    self.dropped_queue_full += len(retry) - max(0, available)
                    for pending in retry[max(0, available) :]:
                        self._region_stats[pending.ticket.region]["dropped_queue_full"] += 1
                self._pending.extend(retry[: max(0, available)])

    def report_iteration(self, iteration_id: int, elapsed_ms: float) -> bool:
        """Send one rank-zero host wall-time record without touching device Events."""
        config = self.iteration_timing
        if config is None:
            return False
        self._refresh_topology()
        learned_expected_ms: float | None = None
        with self._lock:
            expected_ms = self._expected_iteration_ms
            if expected_ms is None:
                if not math.isfinite(elapsed_ms) or elapsed_ms <= 0.0:
                    return False
                self._iteration_warmup_observations += 1
                if self._iteration_warmup_observations == 1:
                    self._region_stats[ITERATION_WALL_TIME_REGION]["baseline_samples_skipped"] += 1
                else:
                    self._iteration_warmup_samples.append(elapsed_ms)
                    self._region_stats[ITERATION_WALL_TIME_REGION]["baseline_samples"] += 1
                    if self._iteration_warmup_observations >= config.warmup_iterations:
                        learned_expected_ms = float(statistics.median(self._iteration_warmup_samples))
                        self._expected_iteration_ms = learned_expected_ms
                        self._iteration_warmup_samples.clear()
                        self._region_stats[ITERATION_WALL_TIME_REGION]["baseline_learned"] += 1
            elif iteration_id < config.warmup_iterations and not config.automatic:
                return False
        if learned_expected_ms is not None:
            logger.info(
                "Learned expected iteration time %.3f ms from %d samples after discarding the first warmup iteration",
                learned_expected_ms,
                config.warmup_iterations - 1,
            )
        if expected_ms is None:
            # The iteration that completes calibration is still a warmup sample.
            return False
        record = MetricRecord.create(
            self.topology,
            iteration_id,
            ITERATION_WALL_TIME_REGION,
            elapsed_ms,
            0,
            "host_wall_clock",
            iteration_id=iteration_id,
            expected_iteration_ms=expected_ms,
            iteration_overrun_ratio=config.overrun_ratio,
            iteration_warmup=config.warmup_iterations,
        )
        sent = self.sink.send(record.to_bytes())
        with self._lock:
            counter = "samples_exported" if sent else "dropped_sink"
            self._region_stats[ITERATION_WALL_TIME_REGION][counter] += 1
        return sent

    def stats_snapshot(self) -> dict[str, dict[str, int]]:
        """Return a consistent copy of per-region sampling counters."""
        with self._lock:
            return {region: dict(sorted(counters.items())) for region, counters in sorted(self._region_stats.items())}

    def _run(self) -> None:
        guard = ObservationGuard("event_exporter")
        try:
            while True:
                self._wake.get()
                if self._stop.is_set():
                    return
                self._query_previous_windows()
        except Exception as error:
            self.enabled = False
            self.query_failures += 1
            guard.fail(error)

    def close(self, timeout_s: float = 0.2) -> None:
        """Stop the exporter without synchronizing pending device work."""
        self.enabled = False
        self._stop.set()
        self._signal_worker()
        self._worker.join(timeout=max(0.0, timeout_s))
        self.sink.close()
