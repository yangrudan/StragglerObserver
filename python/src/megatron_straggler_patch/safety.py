"""Isolate observer failures without catching or retrying training operations."""

from __future__ import annotations

import contextlib
import functools
import logging
import sys
from typing import Any, Callable, Iterator


class ObservationGuard:
    """Disable a failing observer and emit at most one best-effort warning."""

    def __init__(self, component: str):
        self.component = component
        self.disabled = False

    def fail(self, error: Exception) -> None:
        already_disabled = self.disabled
        self.disabled = True
        if not already_disabled:
            try:
                logging.getLogger(__name__).warning(
                    "Straggler observation disabled: component=%s error=%s",
                    self.component,
                    type(error).__name__,
                )
            except Exception:
                # Logging is observation too; it must not replace a training result.
                pass

    def call(
        self, operation: Callable[..., Any], *args: Any, default: Any = None, force: bool = False, **kwargs: Any
    ) -> Any:
        """Run observer-only code. Never pass a training operation here."""
        if self.disabled and not force:
            return default
        try:
            return operation(*args, **kwargs)
        except Exception as error:
            self.fail(error)
            return default


@contextlib.contextmanager
def observation_context(guard: ObservationGuard, factory: Callable[[], Any]) -> Iterator[None]:
    """Protect context entry/exit, leaving the training body outside the handler.

    An observer's __exit__ return value may never suppress a training exception.
    A failing __exit__ may never replace the training exception either.
    """
    context = None
    entered = False
    if not guard.disabled:
        try:
            context = factory()
            context.__enter__()
            entered = True
        except Exception as error:
            guard.fail(error)
    try:
        yield
    except BaseException:
        if entered:
            exception = sys.exc_info()
            guard.call(lambda: context.__exit__(*exception), force=True)
        raise
    else:
        if entered:
            guard.call(lambda: context.__exit__(None, None, None), force=True)


def observer_method(*, default: Any = None, cleanup: bool = False):
    """Protect observer facade methods using their instance's failure guard."""

    def decorate(operation):
        @functools.wraps(operation)
        def wrapped(self, *args, **kwargs):
            return self._observation_guard.call(
                lambda: operation(self, *args, **kwargs),
                default=default,
                force=cleanup,
            )

        return wrapped

    return decorate


def install_observer(installer, reporter, *, adapter: str, extra_results=None):
    """Best-effort observer startup; executing the training entrypoint stays outside."""
    guard = ObservationGuard(f"startup:{adapter}")
    results = guard.call(installer, default={})

    def report():
        merged = dict(results or {})
        if extra_results:
            merged.update(extra_results)
        reporter(merged, adapter=adapter)

    guard.call(report)
    # Import-driven installation returns live statuses. Report resolved hooks
    # after each watched module loads, without forcing those imports at startup.
    from .import_hook import HookResults

    if isinstance(results, HookResults):
        results.subscribe(lambda: guard.call(report))
