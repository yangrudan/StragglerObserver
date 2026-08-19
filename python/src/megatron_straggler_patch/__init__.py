"""Standalone low-overhead StragglerDetector compatibility patch."""

from .compat import StragglerDetector, get_detector
from .patch import install

__all__ = ["StragglerDetector", "get_detector", "install"]
