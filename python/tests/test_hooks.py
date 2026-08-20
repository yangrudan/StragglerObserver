import sys
import types
import unittest
from unittest.mock import patch

from megatron_straggler_patch.hooks import HookSpec, install_default_hooks, install_hook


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


if __name__ == "__main__":
    unittest.main()
