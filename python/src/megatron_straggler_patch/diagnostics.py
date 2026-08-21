"""Structured startup diagnostics for hook and accelerator capabilities."""

from __future__ import annotations

import inspect
import json
import socket
import sys
from typing import Any, Mapping

from .device import TorchEventProvider


def _resolve_target(path: str) -> Any:
    """Resolve a ``module:qualified.name`` target without assuming it is a hook."""
    import importlib

    module_name, qualname = path.split(":", 1)
    target: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    return target


def capability_report(
    hook_results: Mapping[str, str] | None,
    *,
    adapter: str,
) -> dict[str, Any]:
    """Build a machine-readable report for the exact runtime being launched."""
    provider = TorchEventProvider.detect()
    hooks: list[dict[str, Any]] = []
    for path, status in sorted((hook_results or {}).items()):
        signature = None
        if ":" in path:
            try:
                signature = str(inspect.signature(_resolve_target(path)))
            except Exception:
                pass
        hooks.append({"path": path, "status": status, "signature": signature})
    return {
        "schema_version": 1,
        "event": "straggler_capabilities",
        "adapter": adapter,
        "provider": provider.name if provider is not None else None,
        "hooks": hooks,
    }


def emit_capability_report(
    hook_results: Mapping[str, str] | None,
    *,
    adapter: str,
) -> dict[str, Any]:
    """Emit one compact JSON line to stderr and return it for callers/tests."""
    report = capability_report(hook_results, adapter=adapter)
    print(json.dumps(report, separators=(",", ":"), sort_keys=True), file=sys.stderr, flush=True)
    return report


def emit_rank_stats(*, rank: int, window_id: int, regions: Mapping[str, Any]) -> dict[str, Any]:
    """Emit a periodic rank-side sampling summary."""
    report = {
        "schema_version": 1,
        "event": "straggler_rank_stats",
        "hostname": socket.gethostname(),
        "global_rank": rank,
        "window_id": window_id,
        "regions": regions,
    }
    print(json.dumps(report, separators=(",", ":"), sort_keys=True), file=sys.stderr, flush=True)
    return report
