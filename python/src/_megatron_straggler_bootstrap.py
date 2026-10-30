"""Lightweight site startup: wait for training imports before loading the observer."""

import os
import sys

_finder = None
_LAUNCHERS = (
    "megatron_straggler_patch.launcher",
    "megatron_straggler_patch.metax_launcher",
    "megatron_straggler_patch.x1w_launcher",
    "megatron_straggler_patch.x1w_native_launcher",
    "megatron_straggler_patch.profiler_launcher",
)


def _activate(adapter):
    try:
        from megatron_straggler_patch.diagnostics import emit_capability_report
        from megatron_straggler_patch.safety import install_observer

        if adapter == "x1w_musa":
            from megatron_straggler_patch.platforms.x1w_musa import install
        else:
            from megatron_straggler_patch.patch import install
        install_observer(install, emit_capability_report, adapter=adapter)
    except Exception:
        # Auto observation must not prevent the application's original import.
        pass


class _PlatformLoader:
    def __init__(self, original, finder):
        self.original = original
        self.finder = finder

    def __getattr__(self, name):
        return getattr(self.original, name)

    def create_module(self, spec):
        create = getattr(self.original, "create_module", None)
        try:
            return create(spec) if create is not None else None
        except BaseException:
            self.finder.busy = False
            raise

    def exec_module(self, module):
        try:
            # Let musa_patch finish replacing Torch/Megatron implementations
            # before the observer wraps them. Its import errors remain intact.
            self.original.exec_module(module)
        finally:
            self.finder.busy = False
        self.finder.remove()
        _activate("x1w_musa")


class _BootstrapFinder:
    def __init__(self):
        self.busy = False

    def remove(self):
        if self in sys.meta_path:
            sys.meta_path.remove(self)

    def _explicit_installation(self):
        if any(name in sys.modules for name in _LAUNCHERS):
            return True
        main_spec = getattr(sys.modules.get("__main__"), "__spec__", None)
        if getattr(main_spec, "name", None) in _LAUNCHERS:
            return True
        generic = sys.modules.get("megatron_straggler_patch.patch")
        if getattr(generic, "_installed", False):
            return True
        platform = sys.modules.get("megatron_straggler_patch.platforms.x1w_musa")
        lock = getattr(platform, "_lock", None)
        return lock is not None and lock.locked()

    def find_spec(self, fullname, path=None, target=None):
        if self.busy or (fullname != "musa_patch" and fullname != "megatron" and not fullname.startswith("megatron.")):
            return None
        if self._explicit_installation():
            # Existing launchers and manual installs retain their platform
            # setup order; in particular, do not re-enter X1W's install lock.
            self.remove()
            return None
        if fullname != "musa_patch":
            self.remove()
            _activate("generic")
            return None

        self.busy = True
        try:
            for finder in tuple(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                spec = find_spec(fullname, path, target) if find_spec is not None else None
                if spec is None:
                    continue
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _PlatformLoader(spec.loader, self)
                else:
                    self.busy = False
                return spec
        except BaseException:
            self.busy = False
            raise
        self.busy = False
        return None


def install():
    """Enable once per interpreter; set MCORE_STRAGGLER_AUTO_INSTALL=0 to opt out."""
    global _finder
    if os.getenv("MCORE_STRAGGLER_AUTO_INSTALL", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    if _finder is None:
        _finder = _BootstrapFinder()
        sys.meta_path.insert(0, _finder)
