"""Run an unchanged X1W entrypoint after MUSA-first patch installation."""

from __future__ import annotations

import runpy
import sys

from .platforms.x1w_musa import install


def main() -> None:
    """Install X1W MUSA compatibility and execute a Python training script."""
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m megatron_straggler_patch.x1w_launcher " "SCRIPT [ARGS ...]")
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    install()
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
