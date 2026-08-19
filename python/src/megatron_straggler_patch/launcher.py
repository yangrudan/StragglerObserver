"""Run an unchanged Python entrypoint after installing the patch."""

from __future__ import annotations

import runpy
import sys

from .patch import install


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m megatron_straggler_patch.launcher SCRIPT [ARGS ...]")
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    install()
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
