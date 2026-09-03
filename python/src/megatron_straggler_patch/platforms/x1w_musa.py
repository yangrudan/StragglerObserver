"""Thin checkpoint and optimizer-transfer adapter for the X1W MUSA platform."""

from __future__ import annotations

import functools
import importlib
import sys
import threading
from typing import Any, Iterable

from ..compat import StragglerDetector, get_detector
from ..patch import install as install_generic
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


def _checkpoint_bytes(write_buckets: Iterable[Any]) -> int:
    """Best-effort total tensor bytes staged by X1W async checkpointing."""
    total = 0
    for bucket in write_buckets:
        try:
            _file_name, _storage_key, (_bytes_data, tensor_data) = bucket
        except (TypeError, ValueError):
            continue
        for item in tensor_data:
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

    @functools.wraps(original)
    def wrapped(write_buckets: Iterable[Any], *args: Any, **kwargs: Any):
        detector = get_detector()
        ticket = detector.claim_region("checkpoint_d2h", require_execution_context=False)
        if ticket is None:
            return original(write_buckets, *args, **kwargs)
        work_units = _checkpoint_bytes(write_buckets)
        with detector.measure_claimed(ticket, work_units):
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
        results.update(_repair_stimer_globals(detector))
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
