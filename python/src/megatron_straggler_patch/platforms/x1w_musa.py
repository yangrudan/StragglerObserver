"""Thin checkpoint and optimizer-transfer adapter for the X1W MUSA platform."""

from __future__ import annotations

import functools
import importlib
import sys
import threading
from typing import Any, Iterable

from ..compat import StragglerDetector, get_detector
from ..patch import install as install_generic

_lock = threading.Lock()
_installed = False

X1W_CHECKPOINT_CLASS = "musa_patch.ckpt_torch_dist.filesystem_async:FileSystemWriterAsync_patch"
X1W_HYBRID_OPTIMIZER_CLASS = (
    "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:HybridDeviceOptimizer"
)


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


def _optimizer_bytes(optimizer: Any) -> int:
    """Best-effort byte count for parameters copied from CPU to accelerator."""
    total = 0
    for group in getattr(optimizer, "param_groups", ()):
        for param in group.get("params", ()):
            try:
                total += int(param.numel()) * int(param.element_size())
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


def install_checkpoint_d2h_hook() -> bool:
    """Install the platform-specific async-checkpoint D2H hook."""
    return _wrap_checkpoint_preload(_resolve_class(X1W_CHECKPOINT_CLASS))


def _wrap_optimizer_h2d_registration(owner: type[Any]) -> bool:
    """Bracket X1W's existing CPU-optimizer H2D post-hook with stream Events."""
    original = vars(owner).get("_register_param_copy_back_gpu_hook")
    if not callable(original):
        raise TypeError(f"{owner.__name__}._register_param_copy_back_gpu_hook is not a method")
    if getattr(original, "__low_overhead_straggler_hook__", False):
        return False

    @functools.wraps(original)
    def wrapped(instance: Any, *args: Any, **kwargs: Any):
        active_samples: dict[int, Any] = {}

        def start_h2d_sample(optimizer: Any, _args: Any, _kwargs: Any) -> None:
            detector = get_detector()
            ticket = detector.claim_region("optimizer_h2d", require_execution_context=False)
            if ticket is None:
                return
            try:
                import torch

                stream = instance._h2d_stream
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    active = detector.start_claimed(ticket)
                if active is not None:
                    active_samples[id(optimizer)] = active
            except Exception:
                return

        def stop_h2d_sample(optimizer: Any, _args: Any, _kwargs: Any) -> None:
            active = active_samples.pop(id(optimizer), None)
            if active is None:
                return
            try:
                import torch

                with torch.cuda.stream(instance._h2d_stream):
                    detector = get_detector()
                    detector.finish_claimed(active, _optimizer_bytes(optimizer))
            except Exception:
                return

        cpu_optimizers = tuple(instance.cpu_optimizers)
        for optimizer in cpu_optimizers:
            optimizer.register_step_post_hook(start_h2d_sample)
        result = original(instance, *args, **kwargs)
        for optimizer in cpu_optimizers:
            optimizer.register_step_post_hook(stop_h2d_sample)
        return result

    wrapped.__low_overhead_straggler_hook__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, "_register_param_copy_back_gpu_hook", wrapped)
    return True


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
        try:
            results[X1W_CHECKPOINT_CLASS + ".preload_tensors"] = (
                "installed" if install_checkpoint_d2h_hook() else "already-installed"
            )
        except Exception as exc:
            results[X1W_CHECKPOINT_CLASS + ".preload_tensors"] = f"skipped:{type(exc).__name__}"
        try:
            results[X1W_HYBRID_OPTIMIZER_CLASS + "._register_param_copy_back_gpu_hook"] = (
                "installed" if install_optimizer_h2d_hook() else "already-installed"
            )
        except Exception as exc:
            results[X1W_HYBRID_OPTIMIZER_CLASS + "._register_param_copy_back_gpu_hook"] = (
                f"skipped:{type(exc).__name__}"
            )
        _installed = True
        return results
