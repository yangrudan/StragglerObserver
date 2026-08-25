"""Run Megatron on MetaX after installing runtime compatibility and observer patches."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from .diagnostics import emit_capability_report
from .patch import install


def _install_metax_megatron_compatibility() -> dict[str, str]:
    """Disable the NVIDIA-only legacy fused-kernel loader on MetaX."""
    try:
        from megatron.legacy import fused_kernels
    except ModuleNotFoundError:
        return {"megatron.legacy.fused_kernels:load": "skipped:ModuleNotFoundError"}

    fused_kernels.load = lambda _args: None
    return {"megatron.legacy.fused_kernels:load": "disabled:metax-compatibility"}


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m megatron_straggler_patch.metax_launcher SCRIPT [ARGS ...]")

    script = str(Path(sys.argv[1]).resolve())
    sys.argv = sys.argv[1:]
    sys.argv[0] = script
    sys.path.insert(0, str(Path(script).parent))

    compatibility_results = _install_metax_megatron_compatibility()
    hook_results = install()
    hook_results.update(compatibility_results)
    emit_capability_report(hook_results, adapter="metax")
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
