"""Hooks for execution metadata and low-overhead timed regions."""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import logging
import os
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .compat import get_detector
from .execution import current_execution, execution_scope
from .iteration import IterationTimingConfig
from .safety import ObservationGuard, observation_context


@dataclass(frozen=True)
class HookSpec:
    """A method timing hook installed without changing its owning package."""

    path: str
    region: str
    work_units: str = "numel"
    require_execution_context: bool = True
    # Regions invoked once per iteration outside the forward_step execution
    # scope (e.g. the optimizer step) never see a current_execution() context,
    # so sampler.claim() stamps their records with iteration_id=-1. The
    # analyzer's iteration-level candidate gate discards any record with a
    # negative iteration_id, which silently excludes these regions from
    # cross-region straggler attribution no matter how severe their slowdown
    # is. Set this to publish a synthetic single-microbatch execution scope
    # (from the training loop's current iteration counter) around the call.
    wrap_iteration_context: bool = False


EXECUTION_HOOK_PATH = "megatron.core.pipeline_parallel.schedules:forward_step"
ITERATION_HOOK_PATH = "megatron.training.training:train_step"

ATTENTION_CORE_HOOKS = (
    "megatron.core.transformer.attention:Attention._run_core_attention",
    "megatron.core.transformer.multi_latent_attention:MultiLatentAttention._run_core_attention",
    "megatron.core.transformer.dot_product_attention:DotProductAttention.forward",
    "megatron.core.extensions.transformer_engine:TEDotProductAttention.forward",
    "megatron.core.transformer.experimental_attention_variant.dsa:DSAttention.forward",
)

_ACTIVE_ATTENTION_CORE: ContextVar[bool] = ContextVar("straggler_active_attention_core", default=False)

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
        "megatron.core.pipeline_parallel.fine_grained_activation_offload:" "ChunkOffloadHandler.reload",
        "activation_h2d",
        "state_nbytes",
    ),
    HookSpec(
        "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:" "HybridDeviceOptimizer._set_sub_optimizer_grads",
        "optimizer_d2h",
        "zero",
        require_execution_context=False,
        wrap_iteration_context=True,
    ),
    HookSpec(
        "megatron.core.optimizer.optimizer:MixedPrecisionOptimizer.step_with_ready_grads",
        "optimizer_update_compute",
        "zero",
        require_execution_context=False,
        wrap_iteration_context=True,
    ),
    HookSpec(
        "megatron.core.optimizer.optimizer:FP32Optimizer.step_with_ready_grads",
        "optimizer_update_compute",
        "zero",
        require_execution_context=False,
        wrap_iteration_context=True,
    ),
)


def _first_tensor(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    for value in (*args[1:], *kwargs.values()):
        if hasattr(value, "numel") and hasattr(value, "element_size"):
            return value
    return None


def _work_units(kind: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
    tensor = _first_tensor(args, kwargs)
    if kind == "state_nbytes" and len(args) > 1:
        state = args[1]
        if isinstance(state, tuple) and len(state) > 1:
            tensor = state[1]
    if tensor is None or kind == "zero":
        return 0
    try:
        units = int(tensor.numel())
        return units * int(tensor.element_size()) if kind.endswith("nbytes") else units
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
    """Propagate forward metadata and sample a microbatch-level device span."""
    owner, attribute = _resolve_owner(EXECUTION_HOOK_PATH)
    original = getattr(owner, attribute)
    if getattr(original, "__low_overhead_straggler_execution_hook__", False):
        return False

    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        signature = None

    positional_names = (
        [
            name
            for name, parameter in signature.parameters.items()
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
        if signature is not None
        else []
    )
    callback_index = positional_names.index("forward_step_func") if "forward_step_func" in positional_names else None
    callback_binding_mode = "named_parameter"
    if signature is None or (
        not positional_names
        and any(parameter.kind == parameter.VAR_POSITIONAL for parameter in signature.parameters.values())
    ):
        # X1W/platform decorators can erase the scheduler signature without
        # changing its argument contract. The standard first argument is the
        # forward callback. Do not guess when a known fixed prefix exists.
        callback_index = 0
        callback_binding_mode = "positional_fallback"
    elif "forward_step_func" not in signature.parameters:
        callback_binding_mode = "keyword_only_fallback"
    warned_unsupported_result = False
    guard = ObservationGuard("forward_step")

    def measure_callback(region: str):
        detector = get_detector()
        ticket = detector.claim_region(region, require_execution_context=True)
        return nullcontext() if ticket is None else detector.measure_claimed(ticket, 0)

    def wrap_forward_callback(callback: Any, collect_non_loss_data: bool):
        @functools.wraps(callback)
        def measured_forward(*args: Any, **kwargs: Any):
            with observation_context(guard, lambda: measure_callback("forward_callback_span")):
                result = callback(*args, **kwargs)

            return guard.call(wrap_loss_result, result, collect_non_loss_data, default=result)

        return measured_forward

    def wrap_loss_result(result: Any, collect_non_loss_data: bool):
        nonlocal warned_unsupported_result

        # Do not consume arbitrary iterators or reconstruct custom result types.
        if type(result) not in (tuple, list) or len(result) != 2:
            if not warned_unsupported_result:
                logging.getLogger(__name__).warning(
                    "Skipping loss callback instrumentation: unsupported forward callback result; "
                    "expected a plain tuple/list pair"
                )
                warned_unsupported_result = True
            return result
        output, loss = result
        if not callable(loss) or collect_non_loss_data:
            return result

        @functools.wraps(loss)
        def measured_loss(*loss_args: Any, **loss_kwargs: Any):
            non_loss_data = guard.call(lambda: bool(loss_kwargs.get("non_loss_data", False)), default=True)
            if non_loss_data:
                return loss(*loss_args, **loss_kwargs)
            with observation_context(guard, lambda: measure_callback("loss_callback_span")):
                return loss(*loss_args, **loss_kwargs)

        return (output, measured_loss) if type(result) is tuple else [output, measured_loss]

    def prepare(args: tuple[Any, ...], kwargs: dict[str, Any]):
        values: dict[str, Any] = {}
        if signature is not None:
            try:
                bound = signature.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                values = dict(bound.arguments)
            except TypeError:
                pass

        def value(name: str, fallback_index: int, default: Any) -> Any:
            if name in values:
                return values[name]
            if name in kwargs:
                return kwargs[name]
            return args[fallback_index] if len(args) > fallback_index else default

        num_microbatches = int(value("num_microbatches", 3, 0))
        microbatch_id = value("current_microbatch", 11, -1)
        vp_stage = value("vp_stage", 12, -1)
        metadata = dict(
            iteration_id=_current_iteration(),
            microbatch_id=int(microbatch_id if microbatch_id is not None else -1),
            num_microbatches=num_microbatches,
            vp_stage=int(vp_stage if vp_stage is not None else -1),
        )
        # Replace only this invocation's callback. Each region claims its own
        # sample, even when the outer forward span was not selected.
        if "forward_step_func" in kwargs:
            callback = kwargs["forward_step_func"]
            if callable(callback):
                kwargs = dict(kwargs)
                kwargs["forward_step_func"] = wrap_forward_callback(
                    callback, bool(value("collect_non_loss_data", 8, False))
                )
        elif callback_index is not None and len(args) > callback_index:
            callback = args[callback_index]
            if callable(callback):
                replaced = list(args)
                replaced[callback_index] = wrap_forward_callback(
                    callback, bool(value("collect_non_loss_data", 8, False))
                )
                args = tuple(replaced)
        return args, kwargs, metadata

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        if guard.disabled:
            return original(*args, **kwargs)
        prepared = guard.call(prepare, args, kwargs)
        if prepared is None:
            return original(*args, **kwargs)
        call_args, call_kwargs, metadata = prepared
        with observation_context(guard, lambda: execution_scope(**metadata)):
            with observation_context(guard, lambda: measure_callback("forward_device_span")):
                return original(*call_args, **call_kwargs)

    wrapped.__low_overhead_straggler_execution_hook__ = True
    wrapped.__low_overhead_straggler_callback_binding__ = {
        "parameter": "forward_step_func",
        "positional_index": callback_index,
        "mode": callback_binding_mode,
    }
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, attribute, wrapped)
    return True


def install_iteration_timing_hook(config: IterationTimingConfig) -> bool:
    """Measure complete train_step wall time on rank zero without synchronizing the device."""
    owner, attribute = _resolve_owner(ITERATION_HOOK_PATH)
    original = getattr(owner, attribute)
    if getattr(original, "__low_overhead_straggler_iteration_hook__", False):
        get_detector().set_iteration_hook_active(True)
        return False

    guard = ObservationGuard("iteration_timing")

    def prepare():
        detector = get_detector()
        iteration_id = _current_iteration()
        should_measure = detector.enabled and detector.my_rank == 0 and config.should_measure(iteration_id)
        should_advance = detector.enabled and iteration_id >= 0
        if not should_measure and not should_advance:
            return None
        started_ns = time.perf_counter_ns() if should_measure else None
        device_span = detector.start_iteration_device_span(iteration_id) if should_advance else None
        return detector, iteration_id, started_ns, device_span

    def finish(state):
        detector, iteration_id, started_ns, device_span = state
        detector.finish_iteration_device_span(device_span)
        if started_ns is not None:
            elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
            detector.report_iteration(iteration_id, elapsed_ms)
        detector.advance_iteration(iteration_id)

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        if guard.disabled:
            return original(*args, **kwargs)
        state = guard.call(prepare)
        result = original(*args, **kwargs)
        if state is not None:
            guard.call(finish, state)
        return result

    wrapped.__low_overhead_straggler_iteration_hook__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, attribute, wrapped)
    try:
        get_detector().set_iteration_hook_active(True)
    except Exception:
        guard.call(lambda: setattr(owner, attribute, original), force=True)
        raise
    return True


def install_hook(spec: HookSpec) -> bool:
    """Install one idempotent timing hook."""
    owner, attribute = _resolve_owner(spec.path)
    original = getattr(owner, attribute)
    if getattr(original, "__low_overhead_straggler_hook__", False):
        return False

    guard = ObservationGuard(spec.path)

    def measurement(args, kwargs):
        detector = get_detector()
        ticket = detector.claim_region(
            spec.region,
            require_execution_context=spec.require_execution_context,
        )
        if ticket is None:
            return None
        units = _work_units(spec.work_units, args, kwargs)
        return detector.measure_claimed(ticket, units)

    def call(*args: Any, **kwargs: Any):
        context = guard.call(measurement, args, kwargs)
        if context is None:
            return original(*args, **kwargs)
        with observation_context(guard, lambda: context):
            return original(*args, **kwargs)

    def scope():
        if spec.wrap_iteration_context and current_execution() is None:
            return execution_scope(iteration_id=_current_iteration(), microbatch_id=0, num_microbatches=1, vp_stage=-1)
        return nullcontext()

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        if guard.disabled:
            return original(*args, **kwargs)
        if not spec.wrap_iteration_context:
            return call(*args, **kwargs)
        with observation_context(guard, scope):
            return call(*args, **kwargs)

    wrapped.__low_overhead_straggler_hook__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, attribute, wrapped)
    return True


def _attention_topology_supported(args: tuple[Any, ...]) -> bool:
    if not args:
        return False
    config = getattr(args[0], "config", None)
    if config is None:
        return False
    return (
        int(getattr(config, "tensor_model_parallel_size", 1)) == 1
        and int(getattr(config, "context_parallel_size", 1)) == 1
    )


def install_attention_core_hook(path: str) -> bool:
    """Install a nested-safe attention compute hook for the TP1/CP1 contract."""
    owner, attribute = _resolve_owner(path)
    original = getattr(owner, attribute)
    if getattr(original, "__low_overhead_straggler_attention_hook__", False):
        return False

    guard = ObservationGuard(path)

    @contextmanager
    def active_scope():
        token = _ACTIVE_ATTENTION_CORE.set(True)
        try:
            yield
        finally:
            _ACTIVE_ATTENTION_CORE.reset(token)

    def measurement(args, kwargs):
        detector = get_detector()
        ticket = detector.claim_region("attention_core_compute", require_execution_context=True)
        return None if ticket is None else detector.measure_claimed(ticket, _work_units("numel", args, kwargs))

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        eligible = guard.call(
            lambda: not _ACTIVE_ATTENTION_CORE.get() and _attention_topology_supported(args), default=False
        )
        if not eligible:
            return original(*args, **kwargs)
        with observation_context(guard, active_scope):
            context = guard.call(measurement, args, kwargs)
            if context is None:
                return original(*args, **kwargs)
            with observation_context(guard, lambda: context):
                return original(*args, **kwargs)

    wrapped.__low_overhead_straggler_attention_hook__ = True
    wrapped.__low_overhead_straggler_original__ = original
    setattr(owner, attribute, wrapped)
    return True


def _extra_hooks() -> list[HookSpec]:
    raw = os.getenv("MCORE_STRAGGLER_EXTRA_HOOKS", "")
    if not raw:
        return []
    values = json.loads(raw)
    if not isinstance(values, list):
        raise TypeError("MCORE_STRAGGLER_EXTRA_HOOKS must be a JSON list")

    hooks: list[HookSpec] = []
    for item in values:
        if not isinstance(item, dict):
            raise TypeError("each extra hook must be a JSON object")
        path = item["path"]
        region = item["region"]
        work_units = item.get("work_units", "numel")
        require_execution_context = item.get("require_execution_context", True)
        wrap_iteration_context = item.get("wrap_iteration_context", False)
        if not isinstance(path, str) or not path:
            raise ValueError("extra hook path must be a non-empty string")
        if not isinstance(region, str) or not region:
            raise ValueError("extra hook region must be a non-empty string")
        if work_units not in {"numel", "nbytes", "zero"}:
            raise ValueError("extra hook work_units must be numel, nbytes, or zero")
        if not isinstance(require_execution_context, bool):
            raise TypeError("extra hook require_execution_context must be a boolean")
        if not isinstance(wrap_iteration_context, bool):
            raise TypeError("extra hook wrap_iteration_context must be a boolean")
        hooks.append(
            HookSpec(
                path,
                region,
                work_units,
                require_execution_context=require_execution_context,
                wrap_iteration_context=wrap_iteration_context,
            )
        )
    return hooks


def install_default_hooks() -> dict[str, str]:
    """Install execution metadata and default timing hooks fail-open."""
    results: dict[str, str] = {}
    try:
        results[EXECUTION_HOOK_PATH] = "installed" if install_execution_context_hook() else "already-installed"
    except Exception as exc:
        results[EXECUTION_HOOK_PATH] = f"skipped:{type(exc).__name__}"

    try:
        iteration_timing = IterationTimingConfig.from_environment()
        if iteration_timing is None:
            results[ITERATION_HOOK_PATH] = "disabled:expected-iteration-ms-unset"
        else:
            results[ITERATION_HOOK_PATH] = (
                "installed" if install_iteration_timing_hook(iteration_timing) else "already-installed"
            )
    except Exception as exc:
        results[ITERATION_HOOK_PATH] = f"skipped:{type(exc).__name__}"

    try:
        extra_hooks = _extra_hooks()
    except Exception as exc:
        results["MCORE_STRAGGLER_EXTRA_HOOKS"] = f"skipped:{type(exc).__name__}"
        extra_hooks = []

    for spec in (*DEFAULT_HOOKS, *extra_hooks):
        try:
            results[spec.path] = "installed" if install_hook(spec) else "already-installed"
        except Exception as exc:
            # Optional implementations differ by Megatron version. One missing
            # hook must not disable training or other hooks.
            results[spec.path] = f"skipped:{type(exc).__name__}"

    for path in ATTENTION_CORE_HOOKS:
        try:
            results[path] = "installed" if install_attention_core_hook(path) else "already-installed"
        except Exception as exc:
            results[path] = f"skipped:{type(exc).__name__}"

    from .transfer_hooks import HYBRID_OPTIMIZER_H2D_HOOK, install_optimizer_h2d_hook, install_scoped_transfer_hooks

    results.update(install_scoped_transfer_hooks())

    try:
        results[HYBRID_OPTIMIZER_H2D_HOOK] = "installed" if install_optimizer_h2d_hook() else "already-installed"
    except Exception as exc:
        results[HYBRID_OPTIMIZER_H2D_HOOK] = f"skipped:{type(exc).__name__}"
    return results
