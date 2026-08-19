"""Hooks for execution metadata and communication-free timed regions."""

from __future__ import annotations

import functools
import importlib
import json
import os
from dataclasses import dataclass
from typing import Any

from .compat import get_detector
from .execution import execution_scope


@dataclass(frozen=True)
class HookSpec:
    """A method timing hook installed without changing its owning package."""

    path: str
    region: str
    work_units: str = "numel"
    require_execution_context: bool = True


EXECUTION_HOOK_PATH = "megatron.core.pipeline_parallel.schedules:forward_step"

DEFAULT_HOOKS = (
    HookSpec("megatron.core.transformer.mlp:MLP.forward", "mlp_compute", "numel"),
    HookSpec(
        "megatron.core.transformer.moe.experts:TEGroupedMLP.forward",
        "local_expert_compute",
        "numel",
    ),
    HookSpec(
        "megatron.core.pipeline_parallel.fine_grained_activation_offload:" "ChunkOffloadHandler.offload",
        "activation_d2h",
        "nbytes",
    ),
    HookSpec(
        "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:" "HybridDeviceOptimizer._set_sub_optimizer_grads",
        "optimizer_d2h",
        "zero",
        False,
    ),
)


def _first_tensor(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    for value in (*args[1:], *kwargs.values()):
        if hasattr(value, "numel") and hasattr(value, "element_size"):
            return value
    return None


def _work_units(kind: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
    tensor = _first_tensor(args, kwargs)
    if tensor is None or kind == "zero":
        return 0
    try:
        units = int(tensor.numel())
        return units * int(tensor.element_size()) if kind == "nbytes" else units
    except Exception:
        return 0


def _resolve_owner(path: str) -> tuple[Any, str]:
    module_name, qualname = path.split(":", 1)
    owner: Any = importlib.import_module(module_name)
    parts = qualname.split(".")
    for part in parts[:-1]:
        owner = getattr(owner, part)
    return owner, parts[-1]


def _current_iteration() -> int:
    try:
        from megatron.training.global_vars import get_args

        return int(getattr(get_args(), "curr_iteration", -1))
    except Exception:
        return -1


def install_execution_context_hook() -> bool:
    """Wrap pipeline forward_step only to propagate metadata to nested hooks."""
    owner, attribute = _resolve_owner(EXECUTION_HOOK_PATH)
    original = getattr(owner, attribute)
    if getattr(original, "__low_overhead_straggler_execution_hook__", False):
        return False

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        num_microbatches = int(kwargs.get("num_microbatches", args[3] if len(args) > 3 else 0))
        microbatch_id = kwargs.get("current_microbatch", args[11] if len(args) > 11 else -1)
        vp_stage = kwargs.get("vp_stage", args[12] if len(args) > 12 else -1)
        with execution_scope(
            iteration_id=_current_iteration(),
            microbatch_id=int(microbatch_id if microbatch_id is not None else -1),
            num_microbatches=num_microbatches,
            vp_stage=int(vp_stage if vp_stage is not None else -1),
        ):
            return original(*args, **kwargs)

    wrapped.__low_overhead_straggler_execution_hook__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, attribute, wrapped)
    return True


def install_hook(spec: HookSpec) -> bool:
    """Install one idempotent timing hook."""
    owner, attribute = _resolve_owner(spec.path)
    original = getattr(owner, attribute)
    if getattr(original, "__low_overhead_straggler_hook__", False):
        return False

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        detector = get_detector()
        ticket = detector.claim_region(
            spec.region,
            require_execution_context=spec.require_execution_context,
        )
        if ticket is None:
            return original(*args, **kwargs)
        units = _work_units(spec.work_units, args, kwargs)
        with detector.measure_claimed(ticket, units):
            return original(*args, **kwargs)

    wrapped.__low_overhead_straggler_hook__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, attribute, wrapped)
    return True


def _extra_hooks() -> list[HookSpec]:
    raw = os.getenv("MCORE_STRAGGLER_EXTRA_HOOKS", "")
    if not raw:
        return []
    values = json.loads(raw)
    return [
        HookSpec(
            path=item["path"],
            region=item["region"],
            work_units=item.get("work_units", "numel"),
            require_execution_context=item.get("require_execution_context", True),
        )
        for item in values
    ]


def install_default_hooks() -> dict[str, str]:
    """Install execution metadata and default timing hooks fail-open."""
    results: dict[str, str] = {}
    try:
        results[EXECUTION_HOOK_PATH] = "installed" if install_execution_context_hook() else "already-installed"
    except Exception as exc:
        results[EXECUTION_HOOK_PATH] = f"skipped:{type(exc).__name__}"

    for spec in (*DEFAULT_HOOKS, *_extra_hooks()):
        try:
            results[spec.path] = "installed" if install_hook(spec) else "already-installed"
        except Exception as exc:
            # Optional implementations differ by Megatron version. One missing
            # hook must not disable training or other hooks.
            results[spec.path] = f"skipped:{type(exc).__name__}"
    return results
