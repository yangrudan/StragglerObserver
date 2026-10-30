#!/usr/bin/env python3
"""Probe hook compatibility and verify hardware logs against the test matrix."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

OBSERVER_ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = OBSERVER_ROOT / "tests" / "integration" / "compatibility_matrix.json"


def load_cases() -> dict[str, dict[str, Any]]:
    payload = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    return {case["id"]: case for case in payload["cases"]}


def revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def _json_lines(path: Path) -> Iterable[dict[str, Any]]:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            value = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value


def verify_logs(case: dict[str, Any], training_log: Path, analyzer_log: Path) -> dict[str, Any]:
    training = list(_json_lines(training_log))
    analyzer = list(_json_lines(analyzer_log))
    capabilities = [row for row in training if row.get("event") == "straggler_capabilities"]
    rank_stats = [row for row in training if row.get("event") == "straggler_rank_stats"]
    analyzer_stats = [row for row in analyzer if row.get("event") == "straggler_analyzer_stats"]
    failures: list[str] = []

    matching_capabilities = [
        row
        for row in capabilities
        if row.get("provider") == case["accelerator"] and row.get("adapter") == case["adapter"]
    ]
    if not matching_capabilities:
        failures.append("missing matching capability report")

    for region in case["required_regions"]:
        exported = max(
            (row.get("regions", {}).get(region, {}).get("samples_exported", 0) for row in rank_stats),
            default=0,
        )
        received = max(
            (row.get("regions", {}).get(region, {}).get("records_received", 0) for row in analyzer_stats),
            default=0,
        )
        complete = max(
            (row.get("regions", {}).get(region, {}).get("cohorts_complete", 0) for row in analyzer_stats),
            default=0,
        )
        if exported <= 0:
            failures.append(f"{region}: no exported rank samples")
        if received <= 0:
            failures.append(f"{region}: analyzer received no samples")
        if complete <= 0:
            failures.append(f"{region}: no complete cohort")

    revisions = sorted(
        {
            row.get("megatron", {}).get("revision")
            for row in matching_capabilities
            if row.get("megatron", {}).get("revision")
        }
    )
    return {
        "schema_version": 1,
        "event": "straggler_compat_result",
        "evidence": "hardware_training_logs",
        "case": case["id"],
        "passed": not failures,
        "megatron_revisions": revisions,
        "failures": failures,
    }


def static_probe(case: dict[str, Any], megatron_root: Path, require_provider: bool) -> dict[str, Any]:
    sys.path.insert(0, str(OBSERVER_ROOT / "python" / "src"))
    sys.path.insert(0, str(megatron_root))
    if case["adapter"] == "x1w_musa":
        from megatron_straggler_patch.platforms.x1w_musa import install
    else:
        from megatron_straggler_patch.patch import install
    from megatron_straggler_patch.device import TorchEventProvider
    from megatron_straggler_patch.hooks import (
        ATTENTION_CORE_HOOKS,
        DEFAULT_HOOKS,
        EXECUTION_HOOK_PATH,
        ITERATION_HOOK_PATH,
    )
    from megatron_straggler_patch.platforms.x1w_musa import X1W_CHECKPOINT_CLASSES
    from megatron_straggler_patch.transfer_hooks import HYBRID_OPTIMIZER_H2D_HOOK, SCOPED_TRANSFER_HOOKS

    results = install()
    region_paths: dict[str, list[str]] = {}
    for spec in DEFAULT_HOOKS:
        region_paths.setdefault(spec.region, []).append(spec.path)
    region_paths["attention_core_compute"] = list(ATTENTION_CORE_HOOKS)
    for spec in SCOPED_TRANSFER_HOOKS:
        region_paths.setdefault(spec.region, []).append(spec.capability_key)
    region_paths["optimizer_h2d"] = [HYBRID_OPTIMIZER_H2D_HOOK]
    region_paths["checkpoint_d2h"] = [path + ".preload_tensors" for path in X1W_CHECKPOINT_CLASSES]
    # This explicit compatibility probe intentionally loads candidate modules.
    # Normal training leaves them pending until the entrypoint imports them.
    probe_paths = {path for paths in region_paths.values() for path in paths}
    probe_paths.update((EXECUTION_HOOK_PATH, ITERATION_HOOK_PATH))
    for path in sorted(probe_paths):
        if not results.get(path, "").startswith("pending:"):
            continue
        try:
            importlib.import_module(path.split(":", 1)[0])
        except Exception as error:
            results[path] = f"skipped:{type(error).__name__}"
    provider = TorchEventProvider.detect()
    failures = []
    statuses = {}
    for region in case["required_regions"]:
        paths = region_paths.get(region, [])
        candidate_statuses = {path: results.get(path, "missing") for path in paths}
        status = next(
            (
                candidate
                for candidate in candidate_statuses.values()
                if candidate in {"installed", "already-installed"}
            ),
            " | ".join(f"{path}={candidate}" for path, candidate in candidate_statuses.items()) or "missing",
        )
        statuses[region] = status
        if status not in {"installed", "already-installed"}:
            failures.append(f"{region}: {status}")
    provider_name = provider.name if provider is not None else None
    if require_provider and provider_name != case["accelerator"]:
        failures.append(f"provider: expected {case['accelerator']}, got {provider_name}")
    return {
        "schema_version": 1,
        "event": "straggler_compat_result",
        "evidence": "static_hook_contract",
        "case": case["id"],
        "passed": not failures,
        "megatron_revision": revision(megatron_root),
        "provider": provider_name,
        "world_size": case["tp"] * case["pp"] * case["dp"],
        "expert_dp": case["dp"] // case["ep"],
        "region_status": statuses,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list")
    probe = subparsers.add_parser("probe")
    probe.add_argument("--case", required=True)
    probe.add_argument("--megatron-root", type=Path, required=True)
    probe.add_argument("--require-provider", action="store_true")
    verify = subparsers.add_parser("verify-logs")
    verify.add_argument("--case", required=True)
    verify.add_argument("--training-log", type=Path, required=True)
    verify.add_argument("--analyzer-log", type=Path, required=True)
    args = parser.parse_args()
    cases = load_cases()
    if args.command == "list":
        print(json.dumps(list(cases.values()), indent=2, sort_keys=True))
        return
    if args.case not in cases:
        parser.error(f"unknown case: {args.case}")
    case = cases[args.case]
    if args.command == "probe":
        result = static_probe(case, args.megatron_root.resolve(), args.require_provider)
    else:
        result = verify_logs(case, args.training_log, args.analyzer_log)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
