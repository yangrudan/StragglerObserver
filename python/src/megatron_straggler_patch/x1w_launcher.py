"""Run an unchanged X1W entrypoint after MUSA-first patch installation."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from .diagnostics import emit_capability_report
from .platforms.x1w_musa import install
from .safety import install_observer


def main() -> None:
    """Install X1W MUSA compatibility and execute a Python training script."""
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m megatron_straggler_patch.x1w_launcher " "SCRIPT [ARGS ...]")
    script = str(Path(sys.argv[1]).resolve())
    sys.argv = sys.argv[1:]
    sys.argv[0] = script
    sys.path.insert(0, str(Path(script).parent))
    install_observer(install, emit_capability_report, adapter="x1w_musa")
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
