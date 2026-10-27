"""Run an unchanged Python entrypoint after installing the patch."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from .diagnostics import emit_capability_report
from .patch import install
from .safety import install_observer


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m megatron_straggler_patch.launcher SCRIPT [ARGS ...]")
    script = str(Path(sys.argv[1]).resolve())
    sys.argv = sys.argv[1:]
    sys.argv[0] = script
    sys.path.insert(0, str(Path(script).parent))
    install_observer(install, emit_capability_report, adapter="generic")
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
