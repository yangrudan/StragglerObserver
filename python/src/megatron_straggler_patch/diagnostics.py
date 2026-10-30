"""Structured startup diagnostics for hook and accelerator capabilities."""

from __future__ import annotations

import functools
import inspect
import json
import os
import socket
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .device import TorchEventProvider


def _git_probe_enabled() -> bool:
    """Return whether this process should spawn git to resolve the revision.

    Every training rank shares one Megatron checkout, so the revision is
    identical across the job. Only the coordinator rank runs the subprocess;
    the rest skip it to avoid a thundering herd of git invocations against
    shared storage at job start. ``MCORE_STRAGGLER_SKIP_GIT_PROBE=1`` disables
    the probe everywhere.
    """
    if os.getenv("MCORE_STRAGGLER_SKIP_GIT_PROBE", "").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    for var in ("RANK", "SLURM_PROCID", "PMI_RANK"):
        value = os.getenv(var, "").strip()
        if value:
            try:
                return int(value) == 0
            except ValueError:
                pass
    return True


def megatron_revision() -> dict[str, str | None]:
    """Resolve the imported Megatron checkout and exact Git revision when available."""
    module = sys.modules.get("megatron")
    location = getattr(module, "__file__", None)
    return _megatron_revision(location)


@functools.lru_cache(maxsize=2)
def _megatron_revision(location: str | None) -> dict[str, str | None]:
    # Cache by location so the pre-import report cannot hide the later revision.
    try:
        location = Path(location).resolve()
    except Exception:
        return {"root": None, "revision": None}
    root = next((parent for parent in location.parents if (parent / ".git").exists()), None)
    if root is None:
        return {"root": str(location.parent), "revision": None}
    if not _git_probe_enabled():
        return {"root": str(root), "revision": None}
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        revision = result.stdout.strip() or None
    except Exception:
        revision = None
    return {"root": str(root), "revision": revision}


def _resolve_target(path: str) -> Any:
    """Inspect a loaded target without importing optional training modules."""
    module_name, qualname = path.split(":", 1)
    target: Any = sys.modules[module_name]
    for part in qualname.split("."):
        target = getattr(target, part)
    return target


def capability_report(
    hook_results: Mapping[str, str] | None,
    *,
    adapter: str,
) -> dict[str, Any]:
    """Build a machine-readable report for the exact runtime being launched."""
    provider = TorchEventProvider.detect(import_modules=False)
    hooks: list[dict[str, Any]] = []
    for path, status in sorted((hook_results or {}).items()):
        signature = None
        callback_binding = None
        if ":" in path and status in {"installed", "already-installed"}:
            try:
                target = _resolve_target(path)
                callback_binding = getattr(target, "__low_overhead_straggler_callback_binding__", None)
                signature = str(inspect.signature(target))
            except Exception:
                pass
        entry: dict[str, Any] = {"path": path, "status": status, "signature": signature}
        if callback_binding is not None:
            entry["callback_binding"] = callback_binding
        hooks.append(entry)
    return {
        "schema_version": 1,
        "event": "straggler_capabilities",
        "adapter": adapter,
        "provider": provider.name if provider is not None else None,
        "megatron": megatron_revision(),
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
