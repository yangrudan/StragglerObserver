"""Install Megatron observation automatically as its modules are imported."""

from __future__ import annotations

import threading

from .compat import StragglerDetector, get_detector
from .hooks import install_default_hooks
from .import_hook import ImportHooks
from .safety import ObservationGuard

_lock = threading.Lock()
_installed = False
_import_hooks: ImportHooks | None = None


def _patch_utils(module) -> bool:
    detector = get_detector()
    changed = module.__dict__.get("StragglerDetector") is not StragglerDetector
    module.StragglerDetector = StragglerDetector
    module.__straggler__ = detector
    return changed


def _repair_stimer(module) -> bool:
    if not hasattr(module, "stimer"):
        return False
    detector = get_detector()
    changed = module.stimer is not detector
    module.stimer = detector
    return changed


def install() -> dict[str, str]:
    """Enable import callbacks and return their live capability statuses."""
    global _installed, _import_hooks
    with _lock:
        if _installed:
            return _import_hooks.results if _import_hooks is not None else {}
        import_hooks = ImportHooks()
        try:
            install_default_hooks(import_hooks)
            # In a fresh process the utils callback runs before a caller's
            # `from ...utils import StragglerDetector` can capture the old class.
            # Already-loaded training globals are repaired as well.
            import_hooks.register("megatron.core.utils", "megatron.core.utils:StragglerDetector", _patch_utils)
            for name in ("megatron.training.training", "pretrain_gpt", "pretrain_hybrid", "train_rl"):
                import_hooks.register(name, f"{name}:stimer", _repair_stimer)
        except Exception as error:
            import_hooks.uninstall()
            ObservationGuard("patch_install").fail(error)
            return {"observer": f"disabled:{type(error).__name__}"}
        _import_hooks = import_hooks
        _installed = True
        return import_hooks.results
