"""Stream-aware transfer hooks shared by CUDA and patched MUSA runtimes."""

from __future__ import annotations

import contextlib
import functools
import importlib
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .compat import get_detector
from .safety import ObservationGuard, observation_context

HYBRID_OPTIMIZER_CLASS = "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:HybridDeviceOptimizer"
HYBRID_OPTIMIZER_H2D_HOOK = HYBRID_OPTIMIZER_CLASS + "._register_param_copy_back_gpu_hook"


@dataclass(frozen=True)
class ScopedTransferHook:
    """Measure selected Tensor transfer primitives only inside one target method."""

    path: str
    region: str
    operations: tuple[str, ...]
    require_execution_context: bool = True

    @property
    def capability_key(self) -> str:
        operations = ",".join(self.operations)
        return f"{self.path}[{operations}->{self.region}]"


SCOPED_TRANSFER_HOOKS = (
    ScopedTransferHook(
        "megatron.core.pipeline_parallel.schedules:forward_step",
        "batch_h2d",
        ("cuda", "musa"),
        True,
    ),
    ScopedTransferHook(
        "megatron.core.utils:get_batch_on_this_tp_rank",
        "batch_h2d",
        ("cuda", "musa"),
        False,
    ),
    ScopedTransferHook(
        "megatron.training.utils:get_batch_on_this_tp_rank",
        "batch_h2d",
        ("cuda", "musa"),
        False,
    ),
    ScopedTransferHook(
        "megatron.core.transformer.moe.token_dispatcher:" "_DeepepManager.get_permuted_hidden_states_by_experts",
        "deepep_metadata_d2h",
        ("item",),
    ),
    ScopedTransferHook(
        "megatron.core.transformer.moe.experts:TEGroupedMLP.forward",
        "expert_metadata_d2h",
        ("tolist",),
    ),
    ScopedTransferHook(
        "megatron.core.transformer.moe.experts:SequentialMLP.forward",
        "expert_metadata_d2h",
        ("tolist",),
    ),
)


_ACTIVE_TRANSFER_SCOPE: ContextVar[ScopedTransferHook | None] = ContextVar(
    "straggler_active_transfer_scope", default=None
)


def optimizer_bytes(optimizer: Any) -> int:
    """Best-effort byte count for parameters copied from CPU to accelerator."""
    total = 0
    groups = getattr(optimizer, "param_groups", ())
    if type(groups) not in (list, tuple):
        return 0
    for group in groups:
        if type(group) is not dict:
            continue
        parameters = group.get("params", ())
        if type(parameters) not in (list, tuple):
            continue
        for param in parameters:
            try:
                total += int(param.numel()) * int(param.element_size())
            except (AttributeError, TypeError, ValueError):
                continue
    return total


def _tensor_bytes(tensor: Any) -> int:
    try:
        return max(0, int(tensor.numel()) * int(tensor.element_size()))
    except (AttributeError, TypeError, ValueError):
        return 0


def _is_accelerator_tensor(tensor: Any) -> bool:
    # X1W's Transformer Engine compatibility layer rewrites Tensor.is_cuda to
    # return True even for CPU tensors. Prefer the real device type so batch
    # inputs are not mistaken for already-resident accelerator tensors.
    try:
        device = getattr(tensor, "device", None)
        device_type = device if isinstance(device, str) else getattr(device, "type", None)
        if isinstance(device_type, str):
            device_type = device_type.split(":", 1)[0].lower()
            if device_type == "cpu":
                return False
            if device_type in {"cuda", "musa", "xpu", "npu", "privateuseone"}:
                return True
    except Exception:
        pass

    # Older/fake tensor implementations may not expose ``device.type``.
    for attribute in ("is_musa", "is_cuda"):
        try:
            if bool(getattr(tensor, attribute, False)):
                return True
        except Exception:
            continue
    return False


def _should_measure_primitive(operation: str, tensor: Any) -> bool:
    if operation in {"cuda", "musa"}:
        return not _is_accelerator_tensor(tensor)
    if operation in {"item", "tolist"}:
        return _is_accelerator_tensor(tensor)
    return False


def _resolve_owner(path: str) -> tuple[Any, str]:
    module_name, qualname = path.split(":", 1)
    owner: Any = importlib.import_module(module_name)
    parts = qualname.split(".")
    for part in parts[:-1]:
        owner = getattr(owner, part)
    return owner, parts[-1]


def wrap_scoped_transfer_target(spec: ScopedTransferHook) -> bool:
    """Activate a transfer scope only while the selected target is executing."""
    owner, attribute = _resolve_owner(spec.path)
    original = getattr(owner, attribute)
    if getattr(original, "__low_overhead_straggler_transfer_scope__", False):
        return False

    guard = ObservationGuard(spec.capability_key)

    @contextlib.contextmanager
    def scope():
        token = _ACTIVE_TRANSFER_SCOPE.set(spec)
        try:
            yield
        finally:
            _ACTIVE_TRANSFER_SCOPE.reset(token)

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        if guard.disabled:
            return original(*args, **kwargs)
        with observation_context(guard, scope):
            return original(*args, **kwargs)

    wrapped.__low_overhead_straggler_transfer_scope__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, attribute, wrapped)
    return True


def wrap_tensor_transfer_primitive(tensor_type: type[Any], operation: str) -> bool:
    """Wrap one Tensor primitive with a fast inactive-scope pass-through."""
    original = getattr(tensor_type, operation, None)
    if not callable(original):
        raise AttributeError(f"{tensor_type.__name__}.{operation} is unavailable")
    if getattr(original, "__low_overhead_straggler_transfer_primitive__", False):
        return False

    guard = ObservationGuard(f"Tensor.{operation}")

    def measurement(tensor):
        scope = _ACTIVE_TRANSFER_SCOPE.get()
        if scope is None or operation not in scope.operations or not _should_measure_primitive(operation, tensor):
            return None
        detector = get_detector()
        ticket = detector.claim_region(scope.region, require_execution_context=scope.require_execution_context)
        if ticket is None:
            return None
        return detector.measure_claimed(ticket, _tensor_bytes(tensor))

    @functools.wraps(original)
    def wrapped(tensor: Any, *args: Any, **kwargs: Any):
        # Keep the inactive Tensor primitive path as a single ContextVar check.
        if guard.disabled:
            return original(tensor, *args, **kwargs)
        try:
            inactive = _ACTIVE_TRANSFER_SCOPE.get() is None
        except Exception as error:
            guard.fail(error)
            inactive = True
        if inactive:
            return original(tensor, *args, **kwargs)
        context = guard.call(measurement, tensor)
        if context is None:
            return original(tensor, *args, **kwargs)
        with observation_context(guard, lambda: context):
            return original(tensor, *args, **kwargs)

    wrapped.__low_overhead_straggler_transfer_primitive__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(tensor_type, operation, wrapped)
    return True


def install_scoped_transfer_hooks() -> dict[str, str]:
    """Install production-path H2D/D2H scopes and their Tensor primitives."""
    results: dict[str, str] = {}
    required_operations: set[str] = set()

    for spec in SCOPED_TRANSFER_HOOKS:
        try:
            installed = wrap_scoped_transfer_target(spec)
            results[spec.capability_key] = "installed" if installed else "already-installed"
            required_operations.update(spec.operations)
        except Exception as exc:
            results[spec.capability_key] = f"skipped:{type(exc).__name__}"

    if not required_operations:
        return results

    try:
        import torch
    except Exception as exc:
        results["torch.Tensor[scoped-transfer]"] = f"skipped:{type(exc).__name__}"
        return results

    for operation in sorted(required_operations):
        key = f"torch.Tensor.{operation}[scoped-transfer]"
        try:
            installed = wrap_tensor_transfer_primitive(torch.Tensor, operation)
            results[key] = "installed" if installed else "already-installed"
        except Exception as exc:
            results[key] = f"skipped:{type(exc).__name__}"
    return results


def wrap_optimizer_h2d_registration(owner: type[Any]) -> bool:
    """Bracket the existing CPU-optimizer copy hook on its H2D stream."""
    original = vars(owner).get("_register_param_copy_back_gpu_hook")
    if not callable(original):
        raise TypeError(f"{owner.__name__}._register_param_copy_back_gpu_hook is not a method")
    if getattr(original, "__low_overhead_straggler_hook__", False):
        return False

    @functools.wraps(original)
    def wrapped(instance: Any, *args: Any, **kwargs: Any):
        guard = ObservationGuard("optimizer_h2d")
        active_samples: dict[int, Any] = {}
        handles: list[Any] = []

        def start_h2d_sample(optimizer: Any, _args: Any, _kwargs: Any) -> None:
            guard.call(start, optimizer)

        def start(optimizer: Any) -> None:
            detector = get_detector()
            accelerator = detector.accelerator
            if accelerator is None:
                return
            ticket = detector.claim_region("optimizer_h2d", require_execution_context=False)
            if ticket is None:
                return
            # Observe the existing copy stream; never add a stream dependency.
            with accelerator.stream(instance._h2d_stream):
                active = detector.start_claimed(ticket)
            if active is not None:
                active_samples[id(optimizer)] = active

        def stop_h2d_sample(optimizer: Any, _args: Any, _kwargs: Any) -> None:
            guard.call(stop, optimizer)

        def stop(optimizer: Any) -> None:
            active = active_samples.pop(id(optimizer), None)
            if active is None:
                return
            detector = get_detector()
            accelerator = detector.accelerator
            if accelerator is None:
                return
            with accelerator.stream(instance._h2d_stream):
                detector.finish_claimed(active, optimizer_bytes(optimizer))

        def cpu_optimizers():
            optimizers = instance.cpu_optimizers
            # Observing a generator would consume inputs needed by the original.
            return tuple(optimizers) if type(optimizers) in (list, tuple) else ()

        def register(optimizer, callback):
            handle = optimizer.register_step_post_hook(callback)
            if handle is not None:
                handles.append(handle)

        def rollback():
            # Handles may be unavailable in third-party optimizers; disabled
            # callbacks remain inert even when removal is unsupported/fails.
            guard.disabled = True
            active_samples.clear()
            for handle in handles:
                guard.call(lambda handle=handle: handle.remove(), force=True)
            handles.clear()

        optimizers = guard.call(cpu_optimizers, default=())
        for optimizer in optimizers:
            guard.call(register, optimizer, start_h2d_sample)
        if guard.disabled:
            rollback()
        try:
            result = original(instance, *args, **kwargs)
        except BaseException:
            rollback()
            raise
        for optimizer in optimizers:
            guard.call(register, optimizer, stop_h2d_sample)
        if guard.disabled:
            rollback()
        return result

    wrapped.__low_overhead_straggler_hook__ = True
    wrapped.__low_overhead_straggler_original__ = original
    owner._register_param_copy_back_gpu_hook = wrapped
    return True


def install_optimizer_h2d_hook() -> bool:
    """Install the generic HybridDeviceOptimizer H2D hook."""
    import importlib

    module_name, class_name = HYBRID_OPTIMIZER_CLASS.split(":", 1)
    owner = getattr(importlib.import_module(module_name), class_name)
    if not isinstance(owner, type):
        raise TypeError(f"{HYBRID_OPTIMIZER_CLASS} does not resolve to a class")
    return wrap_optimizer_h2d_registration(owner)
