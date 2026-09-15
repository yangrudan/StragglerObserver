import os
import unittest
from unittest.mock import patch

from megatron_straggler_patch.iteration import IterationTimingConfig


class TestIterationTimingConfig(unittest.TestCase):
    def test_unset_is_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(IterationTimingConfig.from_environment())

    def test_overrun_ratio_without_expected_time_enables_automatic_baseline(self):
        with patch.dict(
            os.environ,
            {"MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO": "0.30"},
            clear=True,
        ):
            config = IterationTimingConfig.from_environment()

        assert config is not None
        self.assertEqual(config, IterationTimingConfig(None, 0.3, 5))
        self.assertTrue(config.automatic)
        self.assertTrue(config.should_measure(0))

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
        self.assertFalse(config.automatic)
        self.assertFalse(config.should_measure(6))
        self.assertTrue(config.should_measure(7))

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

    def test_automatic_mode_requires_at_least_two_warmup_iterations(self):
        for value in ("0", "1"):
            with self.subTest(value=value), patch.dict(
                os.environ,
                {"MCORE_STRAGGLER_ITERATION_WARMUP": value},
                clear=True,
            ), self.assertRaises(ValueError):
                IterationTimingConfig.from_environment()


if __name__ == "__main__":
    unittest.main()
