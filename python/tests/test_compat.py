import unittest
from unittest.mock import MagicMock, patch

from megatron_straggler_patch.compat import StragglerDetector


class StragglerDetectorCompatibilityTest(unittest.TestCase):
    def setUp(self):
        StragglerDetector._instance = None

    def tearDown(self):
        detector = StragglerDetector()
        detector.close()
        StragglerDetector._instance = None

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


if __name__ == "__main__":
    unittest.main()
