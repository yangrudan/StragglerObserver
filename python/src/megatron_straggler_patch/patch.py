"""Install the compatibility class without editing Megatron-LM."""

from __future__ import annotations

import sys
import threading

from .compat import StragglerDetector, get_detector
from .hooks import install_default_hooks
from .safety import ObservationGuard

_lock = threading.Lock()
_installed = False


def install() -> dict[str, str]:
    global _installed
    with _lock:
        if _installed:
            return {}
        guard = ObservationGuard("patch_install")
        missing = object()
        changes = []

        def replace(owner, attribute, value):
            previous = vars(owner).get(attribute, missing)
            changes.append((owner, attribute, previous))
            setattr(owner, attribute, value)

        # Best-effort late-import repair. The launcher installs before these
        # modules load, which remains the supported path.
        try:
            from megatron.core import utils

            detector = get_detector()
            replace(utils, "StragglerDetector", StragglerDetector)
            replace(utils, "__straggler__", detector)
            for name in (
                "megatron.training.training",
                "pretrain_gpt",
                "pretrain_hybrid",
                "train_rl",
            ):
                module = sys.modules.get(name)
                if module is not None and hasattr(module, "stimer"):
                    replace(module, "stimer", detector)
            hook_results = install_default_hooks()
        except Exception as error:
            guard.fail(error)
            for owner, attribute, previous in reversed(changes):
                if previous is missing:
                    guard.call(lambda owner=owner, attribute=attribute: delattr(owner, attribute), force=True)
                else:
                    guard.call(
                        lambda owner=owner, attribute=attribute, previous=previous: setattr(
                            owner, attribute, previous
                        ),
                        force=True,
                    )
            return {"observer": f"disabled:{type(error).__name__}"}
        _installed = True
        return hook_results
