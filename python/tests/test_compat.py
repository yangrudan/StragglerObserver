import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from megatron_straggler_patch.compat import StragglerDetector, _env_float, _env_int, get_detector
from megatron_straggler_patch.iteration import IterationTimingConfig


class StragglerDetectorCompatibilityTest(unittest.TestCase):
    def setUp(self):
        StragglerDetector._instance = None

    def tearDown(self):
        detector = StragglerDetector()
        detector.close()
        StragglerDetector._instance = None

    def test_pth_auto_configuration_waits_for_distributed_and_model_parallel(self):
        detector = StragglerDetector()
        distributed = MagicMock()
        distributed.is_initialized.return_value = False
        distributed.get_world_size.return_value = 32
        distributed.get_rank.return_value = 7
        parallel = types.SimpleNamespace(model_parallel_is_initialized=MagicMock(return_value=False))
        with patch.dict(os.environ, {"MCORE_STRAGGLER_AUTO_ENABLE": "1"}), patch.dict(
            sys.modules, {"torch": types.SimpleNamespace(distributed=distributed), "megatron.core.parallel_state": parallel}
        ), patch.object(detector, "configure") as configure:
            self.assertIs(get_detector(), detector)
            configure.assert_not_called()
            distributed.is_initialized.return_value = True
            get_detector()
            configure.assert_not_called()
            parallel.model_parallel_is_initialized.return_value = True
            get_detector()
            configure.assert_called_once_with(32, 7, enabled=True)
            detector._configured = True
            get_detector()
            configure.assert_called_once()

    def test_auto_configuration_respects_opt_out_and_explicit_configuration(self):
        detector = StragglerDetector()
        for enabled, configured in (("0", False), ("1", True)):
            with self.subTest(enabled=enabled, configured=configured):
                detector._configured = configured
                with patch.dict(os.environ, {"MCORE_STRAGGLER_AUTO_ENABLE": enabled}), patch.object(detector, "configure") as configure:
                    get_detector()
                    configure.assert_not_called()

    def test_singleton_and_context_shape(self):
        first = StragglerDetector()
        second = StragglerDetector()

        self.assertIs(first, second)
        self.assertIs(first(bdata=True), first)
        self.assertTrue(first.bdata)
        with first as entered:
            self.assertIs(entered, first)

    def test_report_never_requests_collective_exit(self):
        detector = StragglerDetector()
        self.assertFalse(detector.report(123.0, 10))
        self.assertEqual(detector.elapsed(), (0.0, 0.0, 0, 0, 0, 0))

    def test_report_emits_periodic_rank_stats(self):
        detector = StragglerDetector()
        detector.rank = 3
        detector._stats_every_windows = 2
        detector._sampler = MagicMock()
        detector._sampler.iteration_timing = None
        detector._sampler.window_id = 1
        detector._sampler.advance_window.side_effect = lambda: setattr(
            detector._sampler, "window_id", detector._sampler.window_id + 1
        )
        detector._sampler.stats_snapshot.return_value = {"mlp_compute": {"hook_calls": 4}}

        with patch("megatron_straggler_patch.compat.emit_rank_stats") as emit:
            detector.report()

        emit.assert_called_once_with(
            rank=3,
            window_id=2,
            regions={"mlp_compute": {"hook_calls": 4}},
        )

    def test_active_iteration_hook_makes_report_skip_log_driven_advance(self):
        detector = StragglerDetector()
        detector._sampler = MagicMock()
        detector._sampler.iteration_timing = object()
        detector.set_iteration_hook_active(True)

        detector.report()

        detector._sampler.advance_window.assert_not_called()

    def test_timing_config_without_active_hook_falls_back_without_losing_automatic_baseline(self):
        detector = StragglerDetector()
        detector._sampler = MagicMock()
        config = IterationTimingConfig(None, 0.3, 5)
        detector._sampler.iteration_timing = config

        detector.report()

        detector._sampler.advance_window.assert_called_once_with()
        self.assertIs(detector._sampler.iteration_timing, config)
        self.assertTrue(detector._sampler.iteration_timing.automatic)

    def test_advance_iteration_is_enabled_and_idempotent(self):
        detector = StragglerDetector()
        detector._enabled = True
        detector._sampler = MagicMock()
        detector._sampler.window_id = 0
        detector._sampler.advance_window.side_effect = lambda: setattr(
            detector._sampler, "window_id", detector._sampler.window_id + 1
        )

        self.assertTrue(detector.advance_iteration(7))
        self.assertFalse(detector.advance_iteration(7))
        self.assertFalse(detector.advance_iteration(6))
        self.assertTrue(detector.advance_iteration(8))

        self.assertEqual(detector._sampler.advance_window.call_count, 2)

    def test_iteration_device_span_has_explicit_iteration_context(self):
        detector = StragglerDetector()
        detector._enabled = True
        detector._sampler = MagicMock()
        ticket = object()
        active = object()
        detector._sampler.claim.return_value = ticket
        detector._sampler.start.return_value = active

        with patch("megatron_straggler_patch.compat.execution_scope") as scope:
            self.assertIs(detector.start_iteration_device_span(11), active)

        scope.assert_called_once_with(iteration_id=11, microbatch_id=0, num_microbatches=1, vp_stage=-1)
        detector._sampler.claim.assert_called_once_with("iteration_device_span", require_execution_context=True)
        detector.finish_iteration_device_span(active)
        detector._sampler.finish.assert_called_once_with(active, 0)

    def test_iteration_report_is_rank_zero_only(self):
        detector = StragglerDetector()
        detector._enabled = True
        detector._sampler = MagicMock()
        detector.rank = 1
        self.assertFalse(detector.report_iteration(7, 48_000.0))
        detector._sampler.report_iteration.assert_not_called()

        detector.rank = 0
        detector._sampler.report_iteration.return_value = True
        self.assertTrue(detector.report_iteration(7, 48_000.0))
        detector._sampler.report_iteration.assert_called_once_with(7, 48_000.0)


class EnvParsingTest(unittest.TestCase):
    def test_env_int_falls_back_on_bad_value(self):
        with patch.dict(os.environ, {"MCORE_STRAGGLER_QUEUE_CAPACITY": "not-an-int"}):
            self.assertEqual(_env_int("MCORE_STRAGGLER_QUEUE_CAPACITY", 32), 32)

    def test_env_int_parses_valid_value(self):
        with patch.dict(os.environ, {"MCORE_STRAGGLER_QUEUE_CAPACITY": "64"}):
            self.assertEqual(_env_int("MCORE_STRAGGLER_QUEUE_CAPACITY", 32), 64)

    def test_env_float_falls_back_on_bad_value(self):
        with patch.dict(os.environ, {"MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS": "x"}):
            self.assertEqual(_env_float("MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS", 30.0), 30.0)


if __name__ == "__main__":
    unittest.main()
