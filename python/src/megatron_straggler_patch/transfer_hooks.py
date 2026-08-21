"""Stream-aware transfer hooks shared by CUDA and patched MUSA runtimes."""

from __future__ import annotations

import functools
from typing import Any

from .compat import get_detector


HYBRID_OPTIMIZER_CLASS = "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:HybridDeviceOptimizer"
HYBRID_OPTIMIZER_H2D_HOOK = HYBRID_OPTIMIZER_CLASS + "._register_param_copy_back_gpu_hook"


def optimizer_bytes(optimizer: Any) -> int:
    """Best-effort byte count for parameters copied from CPU to accelerator."""
    total = 0
    for group in getattr(optimizer, "param_groups", ()):
        for param in group.get("params", ()):
            try:
                total += int(param.numel()) * int(param.element_size())
            except (AttributeError, TypeError, ValueError):
                continue
    return total


def wrap_optimizer_h2d_registration(owner: type[Any]) -> bool:
    """Bracket the existing CPU-optimizer copy hook on its H2D stream."""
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
                    get_detector().finish_claimed(active, optimizer_bytes(optimizer))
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
    """Install the generic HybridDeviceOptimizer H2D hook."""
    import importlib

    module_name, class_name = HYBRID_OPTIMIZER_CLASS.split(":", 1)
    owner = getattr(importlib.import_module(module_name), class_name)
    if not isinstance(owner, type):
        raise TypeError(f"{HYBRID_OPTIMIZER_CLASS} does not resolve to a class")
    return wrap_optimizer_h2d_registration(owner)
