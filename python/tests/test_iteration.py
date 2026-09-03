import os
import unittest
from unittest.mock import patch

from megatron_straggler_patch.iteration import IterationTimingConfig


class TestIterationTimingConfig(unittest.TestCase):
    def test_unset_is_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(IterationTimingConfig.from_environment())

    def test_parses_expected_overrun_and_warmup(self):
        with patch.dict(
            os.environ,
            {
                "MCORE_STRAGGLER_EXPECTED_ITERATION_MS": "26000",
                "MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO": "0.80",
                "MCORE_STRAGGLER_ITERATION_WARMUP": "7",
            },
            clear=True,
        ):
            config = IterationTimingConfig.from_environment()

        self.assertEqual(config, IterationTimingConfig(26000.0, 0.8, 7))

    def test_invalid_values_fail_configuration_only(self):
        for name, value in (
            ("MCORE_STRAGGLER_EXPECTED_ITERATION_MS", "0"),
            ("MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO", "-0.1"),
            ("MCORE_STRAGGLER_ITERATION_WARMUP", "-1"),
        ):
            environment = {"MCORE_STRAGGLER_EXPECTED_ITERATION_MS": "26000", name: value}
            with self.subTest(name=name), patch.dict(os.environ, environment, clear=True):
                with self.assertRaises(ValueError):
                    IterationTimingConfig.from_environment()


if __name__ == "__main__":
    unittest.main()
