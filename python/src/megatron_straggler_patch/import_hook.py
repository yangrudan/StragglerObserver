"""Install observation callbacks after imports, without importing their targets."""

from __future__ import annotations

import importlib.abc
import sys
import threading
from collections.abc import Callable
from types import ModuleType

from .safety import ObservationGuard


class HookResults(dict):
    """Live installation statuses, including modules that have not loaded yet."""

    def __init__(self):
        super().__init__()
        self._listeners: list[Callable[[], None]] = []

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._listeners.append(callback)

    def publish(self) -> None:
        for callback in tuple(self._listeners):
            ObservationGuard("import_hook_report").call(callback)


class _Loader(importlib.abc.Loader):
    def __init__(self, original, hooks):
        self.original = original
        self.hooks = hooks

    def __getattr__(self, name):
        # Preserve get_code/get_source/resource-reader support (e.g. runpy).
        return getattr(self.original, name)

    def create_module(self, spec):
        create = getattr(self.original, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module):
        # A real module's import failure must propagate unchanged.
        self.original.exec_module(module)
        ObservationGuard(f"import_hook:{module.__name__}").call(self.hooks.notify, module)


class ImportHooks(importlib.abc.MetaPathFinder):
    """A registry of idempotent installers, keyed by module and capability.

    Callbacks receive the fully executed module and return whether they changed
    it. They also run on reload, when Python may replace previously wrapped
    functions. No global import-chain replacement or eager target imports occur.
    """

    def __init__(self, results: HookResults | None = None):
        self.results = results if results is not None else HookResults()
        self._callbacks: dict[str, dict[str, Callable[[ModuleType], bool]]] = {}
        self._local = threading.local()
        self._lock = threading.RLock()

    def register(self, module_name: str, key: str, callback: Callable[[ModuleType], bool]) -> None:
        with self._lock:
            callbacks = self._callbacks.setdefault(module_name, {})
            if key in callbacks:
                return
            callbacks[key] = callback
            self.results[key] = "pending:module-not-imported"
            if self not in sys.meta_path:
                sys.meta_path.insert(0, self)
        module = sys.modules.get(module_name)
        if module is not None and not getattr(getattr(module, "__spec__", None), "_initializing", False):
            self._invoke(key, callback, module)

    def uninstall(self) -> None:
        """Stop watching imports; installed wrappers retain their own guards."""
        if self in sys.meta_path:
            sys.meta_path.remove(self)

    def _invoke(self, key, callback, module):
        try:
            self.results[key] = "installed" if callback(module) else "already-installed"
        except Exception as error:
            self.results[key] = f"skipped:{type(error).__name__}"

    def notify(self, module: ModuleType) -> None:
        with self._lock:
            callbacks = tuple(self._callbacks.get(module.__name__, {}).items())
        for key, callback in callbacks:
            self._invoke(key, callback, module)
        self.results.publish()

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self._callbacks:
            return None
        active = getattr(self._local, "finding", None)
        if active is None:
            active = self._local.finding = set()
        if fullname in active:
            return None
        active.add(fullname)
        try:
            # Delegate to the current chain. Keeping sys.meta_path intact also
            # preserves finders added after installation and other threads.
            for finder in tuple(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                        spec.loader = _Loader(spec.loader, self)
                    return spec
            return None
        finally:
            active.remove(fullname)
