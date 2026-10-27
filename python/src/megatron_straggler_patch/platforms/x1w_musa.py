"""Iteration and transfer adapters for the X1W MUSA platform."""

from __future__ import annotations

import functools
import importlib
import sys
import threading
import time
from contextlib import nullcontext
from typing import Any, Iterable

from ..compat import StragglerDetector, get_detector
from ..iteration import IterationTimingConfig
from ..patch import install as install_generic
from ..safety import ObservationGuard, observation_context
from ..transfer_hooks import HYBRID_OPTIMIZER_CLASS as X1W_HYBRID_OPTIMIZER_CLASS
from ..transfer_hooks import optimizer_bytes as _optimizer_bytes
from ..transfer_hooks import wrap_optimizer_h2d_registration as _wrap_optimizer_h2d_registration

_lock = threading.Lock()
_installed = False

MEGATRON_CHECKPOINT_CLASS = "megatron.core.dist_checkpointing.strategies.filesystem_async:FileSystemWriterAsync"
LEGACY_X1W_CHECKPOINT_CLASS = "musa_patch.ckpt_torch_dist.filesystem_async:FileSystemWriterAsync_patch"
X1W_CHECKPOINT_CLASSES = (MEGATRON_CHECKPOINT_CLASS, LEGACY_X1W_CHECKPOINT_CLASS)
# Kept for import compatibility with earlier integrations.
X1W_CHECKPOINT_CLASS = LEGACY_X1W_CHECKPOINT_CLASS
MUSA_ITERATION_HOOK_PATH = "musa_patch.training:train_step"

_iteration_timing_local = threading.local()


def _checkpoint_bytes(write_buckets: Iterable[Any]) -> int:
    """Best-effort total tensor bytes staged by X1W async checkpointing."""
    total = 0
    if type(write_buckets) not in (list, tuple):
        return 0
    for bucket in write_buckets:
        if type(bucket) not in (list, tuple) or len(bucket) != 3:
            continue
        payload = bucket[2]
        if type(payload) not in (list, tuple) or len(payload) != 2:
            continue
        tensor_data = payload[1]
        if type(tensor_data) not in (list, tuple):
            continue
        for item in tensor_data:
            if type(item) not in (list, tuple) or len(item) != 2:
                continue
            try:
                _write_item, tensor = item
                total += int(tensor.numel()) * int(tensor.element_size())
            except (AttributeError, TypeError, ValueError):
                continue
    return total


def _wrap_checkpoint_preload(owner: type[Any]) -> bool:
    """Wrap X1W's static preload method while preserving its descriptor."""
    descriptor = vars(owner).get("preload_tensors")
    if not isinstance(descriptor, staticmethod):
        raise TypeError(f"{owner.__name__}.preload_tensors is not a staticmethod")
    original = descriptor.__func__
    if getattr(original, "__low_overhead_straggler_hook__", False):
        return False

    guard = ObservationGuard("checkpoint_d2h")

    def measurement(write_buckets):
        detector = get_detector()
        ticket = detector.claim_region("checkpoint_d2h", require_execution_context=False)
        if ticket is None:
            return nullcontext()
        work_units = _checkpoint_bytes(write_buckets)
        return detector.measure_claimed(ticket, work_units)

    @functools.wraps(original)
    def wrapped(write_buckets: Iterable[Any], *args: Any, **kwargs: Any):
        with observation_context(guard, lambda: measurement(write_buckets)):
            return original(write_buckets, *args, **kwargs)

    wrapped.__low_overhead_straggler_hook__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, "preload_tensors", staticmethod(wrapped))
    return True


def _resolve_class(path: str) -> type[Any]:
    module_name, class_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    owner = getattr(module, class_name)
    if not isinstance(owner, type):
        raise TypeError(f"{path} does not resolve to a class")
    return owner


def install_checkpoint_d2h_hook(path: str = X1W_CHECKPOINT_CLASS) -> bool:
    """Install the platform-specific async-checkpoint D2H hook."""
    return _wrap_checkpoint_preload(_resolve_class(path))


def install_optimizer_h2d_hook() -> bool:
    """Install the platform-specific CPU-optimizer H2D timing hook."""
    return _wrap_optimizer_h2d_registration(_resolve_class(X1W_HYBRID_OPTIMIZER_CLASS))


def _current_iteration() -> int:
    try:
        from megatron.training.global_vars import get_args

        return int(getattr(get_args(), "curr_iteration", -1))
    except Exception:
        return -1


def _wrap_musa_iteration_timing(owner: Any, synchronize_owner: Any, config: IterationTimingConfig) -> bool:
    """Finish rank-zero iteration timing at X1W's existing post-step synchronization."""
    original = getattr(owner, "train_step")
    if getattr(original, "__low_overhead_straggler_musa_iteration_hook__", False):
        get_detector().set_iteration_hook_active(True)
        return False

    original_synchronize = getattr(synchronize_owner, "synchronize")
    if getattr(original_synchronize, "__low_overhead_straggler_musa_iteration_sync__", False):
        raise RuntimeError("MUSA iteration synchronize hook exists without train_step hook")
    guard = ObservationGuard("musa_iteration_timing")

    def clear_pending():
        _iteration_timing_local.pending = None

    def finish_pending():
        pending = getattr(_iteration_timing_local, "pending", None)
        clear_pending()
        if pending is not None:
            detector, iteration_id, started_ns = pending
            if started_ns is not None:
                elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
                detector.report_iteration(iteration_id, elapsed_ms)
            detector.advance_iteration(iteration_id)

    @functools.wraps(original_synchronize)
    def synchronize_wrapped(*args: Any, **kwargs: Any):
        try:
            result = original_synchronize(*args, **kwargs)
        except BaseException:
            guard.call(clear_pending, force=True)
            raise
        guard.call(finish_pending)
        return result

    def prepare():
        clear_pending()
        detector = get_detector()
        iteration_id = _current_iteration()
        should_measure = detector.enabled and detector.my_rank == 0 and config.should_measure(iteration_id)
        should_advance = detector.enabled and iteration_id >= 0
        if not should_measure and not should_advance:
            return None
        started_ns = time.perf_counter_ns() if should_measure else None
        device_span = detector.start_iteration_device_span(iteration_id) if should_advance else None
        return detector, iteration_id, started_ns, device_span

    def finish_step(state):
        detector, iteration_id, started_ns, device_span = state
        detector.finish_iteration_device_span(device_span)
        _iteration_timing_local.pending = (detector, iteration_id, started_ns)

    @functools.wraps(original)
    def train_step_wrapped(*args: Any, **kwargs: Any):
        state = guard.call(prepare)
        try:
            result = original(*args, **kwargs)
        except BaseException:
            guard.call(clear_pending, force=True)
            raise
        # musa_patch.training.train() immediately calls torch.musa.synchronize()
        # after train_step. Defer the finish timestamp to that existing sync so
        # device work is included without adding another synchronization.
        if state is not None:
            guard.call(finish_step, state)
        return result

    synchronize_wrapped.__low_overhead_straggler_musa_iteration_sync__ = True
    synchronize_wrapped.__low_overhead_straggler_original__ = original_synchronize
    train_step_wrapped.__low_overhead_straggler_musa_iteration_hook__ = True
    train_step_wrapped.__low_overhead_straggler_original__ = original
    try:
        setattr(synchronize_owner, "synchronize", synchronize_wrapped)
        setattr(owner, "train_step", train_step_wrapped)
        get_detector().set_iteration_hook_active(True)
    except Exception:
        guard.call(lambda: setattr(synchronize_owner, "synchronize", original_synchronize), force=True)
        guard.call(lambda: setattr(owner, "train_step", original), force=True)
        raise
    return True


def install_musa_iteration_timing_hook(config: IterationTimingConfig) -> bool:
    """Install timing on the module-local train_step called by X1W's train loop."""
    owner = importlib.import_module("musa_patch.training")
    torch = importlib.import_module("torch")
    return _wrap_musa_iteration_timing(owner, torch.musa, config)


def _repair_stimer_globals(detector: StragglerDetector) -> dict[str, str]:
    results: dict[str, str] = {}
    for module_name in ("megatron.training.training", "musa_patch.training"):
        module = sys.modules.get(module_name)
        if module is None:
            try:
                module = importlib.import_module(module_name)
            except Exception as exc:
                results[f"{module_name}:stimer"] = f"skipped:{type(exc).__name__}"
                continue
        module.stimer = detector
        results[f"{module_name}:stimer"] = "installed"
    return results


def install() -> dict[str, str]:
    """Load MUSA first, then install and repair the standalone detector."""
    global _installed
    with _lock:
        if _installed:
            return {}

        # X1W requires torch/Megatron monkey patches before downstream imports.
        importlib.import_module("musa_patch")

        results = install_generic()
        detector = get_detector()
        # The generic Megatron train_step may not drive X1W's training loop.
        # Require the platform-specific wrapper below before suppressing the
        # report()-driven fallback.
        detector.set_iteration_hook_active(False)
        results.update(_repair_stimer_globals(detector))
        try:
            iteration_timing = IterationTimingConfig.from_environment()
            if iteration_timing is None:
                results[MUSA_ITERATION_HOOK_PATH] = "disabled:expected-iteration-ms-unset"
            else:
                results[MUSA_ITERATION_HOOK_PATH] = (
                    "installed" if install_musa_iteration_timing_hook(iteration_timing) else "already-installed"
                )
        except Exception as exc:
            results[MUSA_ITERATION_HOOK_PATH] = f"skipped:{type(exc).__name__}"
        for checkpoint_class in X1W_CHECKPOINT_CLASSES:
            capability = checkpoint_class + ".preload_tensors"
            try:
                results[capability] = (
                    "installed" if install_checkpoint_d2h_hook(checkpoint_class) else "already-installed"
                )
            except Exception as exc:
                results[capability] = f"skipped:{type(exc).__name__}"
        _installed = True
        return results
