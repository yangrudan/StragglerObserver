"""Fail-open metric sinks."""

from __future__ import annotations

import os
import socket
from typing import Protocol


class MetricSink(Protocol):
    def send(self, payload: bytes) -> bool:
        ...

    def close(self) -> None:
        ...


class NullSink:
    def send(self, payload: bytes) -> bool:
        return False

    def close(self) -> None:
        return None


class UnixDatagramSink:
    """Non-blocking UDS sender. Every error degrades to a dropped sample."""

    def __init__(self, path: str):
        self.path = path
        self.sent = 0
        self.dropped = 0
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._socket.setblocking(False)

    @classmethod
    def from_environment(cls) -> "UnixDatagramSink | NullSink":
        explicit = os.getenv("MCORE_STRAGGLER_AGENT_SOCKET") or os.getenv("MCORE_STRAGGLER_SOCKET")
        job_id = os.getenv("SLURM_JOB_ID", os.getenv("JOB_ID", "unknown"))
        path = explicit or f"/dev/shm/megatron-straggler/{job_id}.sock"
        try:
            return cls(path)
        except OSError:
            return NullSink()

    def send(self, payload: bytes) -> bool:
        try:
            self._socket.sendto(payload, self.path)
            self.sent += 1
            return True
        except (BlockingIOError, FileNotFoundError, OSError):
            self.dropped += 1
            return False

    def close(self) -> None:
        try:
            self._socket.close()
        except OSError:
            pass
