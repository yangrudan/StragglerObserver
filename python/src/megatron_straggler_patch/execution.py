"""Per-forward execution metadata propagated without timing communication."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class ExecutionContext:
    """Metadata for one Megatron pipeline forward step."""

    iteration_id: int
    microbatch_id: int
    num_microbatches: int
    vp_stage: int
    _region_calls: dict[str, int] = field(default_factory=dict)

    def next_call(self, region: str) -> int:
        """Return a zero-based call index for a region in this forward step."""
        call_index = self._region_calls.get(region, 0)
        self._region_calls[region] = call_index + 1
        return call_index


_CURRENT_EXECUTION: ContextVar[ExecutionContext | None] = ContextVar("straggler_execution_context", default=None)


def current_execution() -> ExecutionContext | None:
    """Return metadata for the current pipeline forward step, if any."""
    return _CURRENT_EXECUTION.get()


@contextlib.contextmanager
def execution_scope(
    iteration_id: int,
    microbatch_id: int,
    num_microbatches: int,
    vp_stage: int,
) -> Iterator[ExecutionContext]:
    """Publish forward metadata to nested compute hooks."""
    context = ExecutionContext(
        iteration_id=iteration_id,
        microbatch_id=microbatch_id,
        num_microbatches=num_microbatches,
        vp_stage=vp_stage,
    )
    token = _CURRENT_EXECUTION.set(context)
    try:
        yield context
    finally:
        _CURRENT_EXECUTION.reset(token)
