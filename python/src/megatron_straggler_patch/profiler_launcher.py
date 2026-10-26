"""Launcher that enables the straggler patch and exports PyTorch profiler traces.

Use with torch.distributed.run --module megatron_straggler_patch.profiler_launcher SCRIPT ...
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

from .diagnostics import emit_capability_report
from .patch import install
from .safety import install_observer


def _trace_dir() -> Path:
    configured = os.environ.get("TORCH_PROFILER_TRACE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    job_id = os.environ.get("JOB_ID", "unknown-job")
    return Path.cwd().resolve() / "logs" / f"torch-profiler-{job_id}"


def _rank_label() -> str:
    rank = os.environ.get("RANK", "unknown")
    local_rank = os.environ.get("LOCAL_RANK", "unknown")
    return f"rank{rank}-local{local_rank}"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m megatron_straggler_patch.profiler_launcher SCRIPT [ARGS ...]")

    script = str(Path(sys.argv[1]).resolve())
    sys.argv = sys.argv[1:]
    sys.argv[0] = script
    sys.path.insert(0, str(Path(script).parent))

    install_observer(install, emit_capability_report, adapter="generic-profiler")

    import torch
    from torch.profiler import ProfilerActivity, profile

    trace_dir = _trace_dir()
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"{_rank_label()}.pt.trace.json"

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    exc: BaseException | None = None
    with profile(
        activities=activities,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        with_modules=False,
    ) as prof:
        try:
            runpy.run_path(script, run_name="__main__")
        except BaseException as caught:
            exc = caught

    prof.export_chrome_trace(str(trace_path))
    print(f"[torch-profiler] trace: {trace_path}", flush=True)
    if exc is not None:
        raise exc


if __name__ == "__main__":
    main()
