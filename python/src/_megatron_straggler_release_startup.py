"""Select a sourced release at interpreter startup, without wrapping its command."""

import os
import sys


def install():
    root = os.environ.get("STRAGGLER_OBSERVER_ROOT")
    if not root or os.getenv("MCORE_STRAGGLER_AUTO_INSTALL", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    source = os.path.join(root, "python", "src")
    try:
        if not os.path.isfile(os.path.join(source, "_megatron_straggler_bootstrap.py")):
            raise ImportError("release bootstrap not found under " + source)
        if source in sys.path:
            sys.path.remove(source)
        sys.path.insert(0, source)
        os.environ["MCORE_STRAGGLER_INJECTION_MODE"] = "pth"
        import _megatron_straggler_bootstrap

        _megatron_straggler_bootstrap.install()
    except Exception as error:
        try:
            print("[straggler] pth startup unavailable: " + str(error), file=sys.stderr, flush=True)
        except Exception:
            pass
