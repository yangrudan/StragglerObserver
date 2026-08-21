import sys
import types
import unittest
from unittest.mock import patch

from megatron_straggler_patch.hooks import (
    DEFAULT_HOOKS,
    HookSpec,
    _work_units,
    install_default_hooks,
    install_hook,
)


class TestHooks(unittest.TestCase):
    def test_method_is_wrapped_once(self):
        module = types.ModuleType("_straggler_hook_fixture")

        class Target:
            def forward(self, value):
                return value + 1

        module.Target = Target
        sys.modules[module.__name__] = module
        try:
            spec = HookSpec(f"{module.__name__}:Target.forward", "compute", "zero")
            self.assertTrue(install_hook(spec))
            self.assertFalse(install_hook(spec))
            self.assertEqual(Target().forward(2), 3)
        finally:
            sys.modules.pop(module.__name__, None)

    def test_invalid_extra_hooks_fail_open(self):
        with patch.dict("os.environ", {"MCORE_STRAGGLER_EXTRA_HOOKS": "not-json"}):
            results = install_default_hooks()

        self.assertEqual(results["MCORE_STRAGGLER_EXTRA_HOOKS"], "skipped:JSONDecodeError")

    def test_default_hooks_cover_activation_h2d_reload(self):
        matches = [spec for spec in DEFAULT_HOOKS if spec.region == "activation_h2d"]
        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0].path.endswith("ChunkOffloadHandler.reload"))
        self.assertEqual(matches[0].work_units, "state_nbytes")

    def test_activation_h2d_uses_cpu_tensor_bytes_from_reload_state(self):
        class Tensor:
            def numel(self):
                return 8

            def element_size(self):
                return 4

        state = ("cuda:0", Tensor(), True)
        self.assertEqual(_work_units("state_nbytes", (object(), state), {}), 32)


if __name__ == "__main__":
    unittest.main()
