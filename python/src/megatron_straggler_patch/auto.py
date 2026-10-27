"""Import this module before Megatron entrypoints to install the patch."""

from .patch import install
from .safety import ObservationGuard

ObservationGuard("auto_install").call(install)
