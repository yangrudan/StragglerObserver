"""Run native Megatron on X1W after MUSA compatibility and observer patches."""

from __future__ import annotations

import importlib
import runpy
import sys
from pathlib import Path

from .diagnostics import emit_capability_report


def _install_native_megatron_compatibility() -> None:
    """Mirror the compatibility fixes used by the validated X1W runner."""
    import musa_patch  # noqa: F401  # Must be the first Megatron-related import.
    import megatron.training.training as megatron_training

    # musa_patch targets a different training protocol. Restore this checkout's
    # native module while retaining the torch/MUSA API patches.
    megatron_training = importlib.reload(megatron_training)
    megatron_training.set_jit_fusion_options = lambda: None

    # This Megatron revision added model_comm_pgs to the attention constructor.
    from musa_patch.dot_product_attention import DotProductAttention

    original_dpa_init = DotProductAttention.__init__
    if not getattr(original_dpa_init, "__x1w_native_compatible__", False):

        def compatible_dpa_init(self, *args, model_comm_pgs=None, **kwargs):
            return original_dpa_init(self, *args, **kwargs)

        compatible_dpa_init.__x1w_native_compatible__ = True
        DotProductAttention.__init__ = compatible_dpa_init

    # A local transformer spec must use the MUSA layer norm implementation.
    import megatron.core.transformer.transformer_block as transformer_block
    from musa_patch.fused_layer_norm import FusedLayerNorm

    transformer_block.LayerNormImpl = FusedLayerNorm


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: python -m megatron_straggler_patch.x1w_native_launcher "
            "SCRIPT [ARGS ...]"
        )

    script = str(Path(sys.argv[1]).resolve())
    sys.argv = sys.argv[1:]
    sys.argv[0] = script
    sys.path.insert(0, str(Path(script).parent))

    _install_native_megatron_compatibility()

    # Install after reloading megatron.training.training so its stimer global is
    # repaired to the observer detector rather than being overwritten again.
    from .platforms.x1w_musa import install

    hook_results = install()
    emit_capability_report(hook_results, adapter="x1w_musa_native")
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
