"""Import before Megatron entrypoints to enable automatic import-time hooks."""

from .patch import install
from .safety import ObservationGuard

ObservationGuard("auto_install").call(install)
