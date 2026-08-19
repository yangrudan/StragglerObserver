"""Install the compatibility class without editing Megatron-LM."""

from __future__ import annotations

import sys
import threading

from .compat import StragglerDetector, get_detector
from .hooks import install_default_hooks

_lock = threading.Lock()
_installed = False


def install() -> dict[str, str]:
    global _installed
    with _lock:
        if _installed:
            return {}
        from megatron.core import utils

        utils.StragglerDetector = StragglerDetector
        utils.__straggler__ = get_detector()

        # Best-effort late-import repair. The launcher installs before these
        # modules load, which remains the supported path.
        for name in (
            "megatron.training.training",
            "pretrain_gpt",
            "pretrain_hybrid",
            "train_rl",
        ):
            module = sys.modules.get(name)
            if module is not None and hasattr(module, "stimer"):
                module.stimer = get_detector()

        hook_results = install_default_hooks()
        _installed = True
        return hook_results
